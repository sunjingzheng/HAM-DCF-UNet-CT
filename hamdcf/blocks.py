"""Revised manuscript Eqs. 7–27 and 46. No imports from the old project."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def selective_scan_reference(u, delta, A, B, C, D):
    """Mamba selective recurrence, tensors [batch,length,inner], A[inner,state].

    CPU verification only. Uses the Mamba implementation's delta*B discretization.
    It is deliberately not a substitute for a CUDA kernel on full PET volumes.
    """
    state = u.new_zeros(u.shape[0], u.shape[2], A.shape[1])
    output = []
    for t in range(u.shape[1]):
        decay = torch.exp(delta[:, t, :, None] * A)
        state = decay * state + delta[:, t, :, None] * B[:, t, None, :] * u[:, t, :, None]
        output.append((state * C[:, t, None, :]).sum(-1) + D * u[:, t])
    return torch.stack(output, dim=1)


class ReferenceMamba(nn.Module):
    """Readable Mamba-1 CPU reference with official parameter naming.

    Specification: state-spaces/mamba v2.1.0, mamba_simple.py (Apache-2.0).
    CUDA production uses that upstream implementation, never this Python loop.
    """
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.inner, self.d_conv = dim * expand, d_conv
        rank = math.ceil(dim / 16)
        self.in_proj = nn.Linear(dim, 2 * self.inner, bias=False)
        self.conv1d = nn.Conv1d(self.inner, self.inner, d_conv, groups=self.inner,
                                padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(self.inner, rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(rank, self.inner, bias=True)
        nn.init.uniform_(self.dt_proj.weight, -rank ** -0.5, rank ** -0.5)
        dt = torch.exp(torch.rand(self.inner) * (math.log(.1) - math.log(.001)) + math.log(.001))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.arange(1, d_state + 1).float().log().repeat(self.inner, 1))
        self.D = nn.Parameter(torch.ones(self.inner))
        self.out_proj = nn.Linear(self.inner, dim, bias=False)
        self.rank, self.d_state = rank, d_state

    def forward(self, tokens):
        if tokens.shape[1] > 8192:
            raise RuntimeError('CPU reference limited to8192 tokens; use the official CUDA backend for full volumes.')
        u, z = self.in_proj(tokens).chunk(2, -1)
        u = F.silu(self.conv1d(u.transpose(1, 2))[..., :tokens.shape[1]].transpose(1, 2))
        dt, B, C = self.x_proj(u).split([self.rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        y = selective_scan_reference(u.float(), dt.float(), -self.A_log.float().exp(), B.float(), C.float(), self.D.float())
        return self.out_proj((y * F.silu(z.float())).to(tokens.dtype))


class MambaBranch(nn.Module):
    """Eq.9: explicit C→d embedding, Mamba, d→C projection; default d=C."""
    def __init__(self, dim, backend='cuda', d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.embed = nn.Linear(dim, dim)
        if backend == 'cuda':
            from mamba_ssm import Mamba
            self.core = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        elif backend == 'reference':
            self.core = ReferenceMamba(dim, d_state, d_conv, expand)
        else:
            raise ValueError(f'Unknown Mamba backend: {backend}')
        self.project = nn.Linear(dim, dim)
        self.backend = backend

    def forward(self, tokens):
        if self.backend == 'cuda' and not tokens.is_cuda:
            raise RuntimeError('Production Mamba requires CUDA; explicitly use reference only for CPU checks.')
        return self.project(self.core(self.embed(tokens)))


class ScalarFusion(nn.Module):
    """Eq.20: input-independent scalar per block, initialized to sigmoid(0)=0.5."""
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, attention, mamba):
        if attention.shape != mamba.shape:
            raise ValueError('HAM branches must have identical shape')
        g = self.alpha.sigmoid()
        return g * attention + (1 - g) * mamba


class ChannelNorm3d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-5)

    def forward(self, x):
        return self.norm(x.movedim(1, -1)).movedim(-1, 1)


class DCF(nn.Module):
    """Eqs.21–27: resolution transform→ReLU→GAP→FC→ReLU→FC→sigmoid."""
    def __init__(self, in_channels, out_channels, spatial_dims, mode, reduction=4):
        super().__init__()
        if spatial_dims not in (2, 3) or mode not in ('up', 'down'):
            raise ValueError('DCF requires2D/3D and up/down')
        Conv = nn.Conv2d if spatial_dims == 2 else nn.Conv3d
        self.conv = Conv(in_channels, out_channels, 3, stride=2 if mode == 'down' else 1,
                         padding=1, bias=False)
        self.fc = nn.Sequential(nn.Linear(out_channels, max(out_channels // reduction, 1), bias=False),
            nn.ReLU(), nn.Linear(max(out_channels // reduction, 1), out_channels, bias=False), nn.Sigmoid())
        self.mode, self.ndim = mode, spatial_dims

    def forward(self, x):
        if self.mode == 'up':
            x = F.interpolate(x, scale_factor=2, mode='bilinear' if self.ndim == 2 else 'trilinear', align_corners=False)
        x = F.relu(self.conv(x))
        weights = self.fc(x.mean(tuple(range(2, x.ndim))))
        return x * weights.reshape(x.shape[:2] + (1,) * self.ndim)


class MDTA(nn.Module):
    """Eqs.15–19: channel attention, q/k normalized across spatial positions."""
    def __init__(self, dim, heads):
        super().__init__()
        if dim % heads:
            raise ValueError('Channels must divide heads')
        self.heads = heads
        self.qkv = nn.Conv3d(dim, dim * 3, 1, bias=False)
        self.depthwise = nn.Conv3d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=False)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.project = nn.Conv3d(dim, dim, 1, bias=False)

    def forward(self, x):
        b, c = x.shape[:2]
        q, k, v = [part.reshape(b, self.heads, c // self.heads, -1)
                   for part in self.depthwise(self.qkv(x)).chunk(3, 1)]
        scores = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)) * self.temperature
        y = scores.softmax(-1) @ v
        return self.project(y.reshape_as(x))


class GatedFeedForward3d(nn.Module):
    """GDFN/GCFN in Eq.46: depthwise/dense spatial conv respectively."""
    def __init__(self, dim, expansion=1.0, depthwise=True):
        super().__init__()
        hidden = int(dim * expansion)
        self.project_in = nn.Conv3d(dim, hidden * 2, 1, bias=False)
        self.spatial = nn.Conv3d(hidden * 2, hidden * 2, 3, padding=1,
                                groups=hidden * 2 if depthwise else 1, bias=False)
        self.project_out = nn.Conv3d(hidden, dim, 1, bias=False)

    def forward(self, x):
        a, b = self.spatial(self.project_in(x)).chunk(2, 1)
        return self.project_out(F.gelu(a) * b)


class HAM3d(nn.Module):
    def __init__(self, dim, heads, backend='cuda', expansion=1.0):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = [ChannelNorm3d(dim) for _ in range(3)]
        self.attention = MDTA(dim, heads)
        self.mamba = MambaBranch(dim, backend)
        self.fusion = ScalarFusion()
        self.gdfn = GatedFeedForward3d(dim, expansion, True)
        self.gcfn = GatedFeedForward3d(dim, expansion, False)

    def forward(self, x):
        z = self.norm1(x)
        m = self.mamba(z.flatten(2).transpose(1, 2)).transpose(1, 2).reshape_as(x)
        x = x + self.fusion(self.attention(z), m)
        x = x + self.gdfn(self.norm2(x))
        return x + self.gcfn(self.norm3(x))
