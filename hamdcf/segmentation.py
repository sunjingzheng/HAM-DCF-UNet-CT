"""R50–ViT-B/16 HAM-DCF UNet, revised manuscript Eqs.28–40."""
import hashlib
import math
import numpy as np
import torch
from scipy.ndimage import zoom
from torch import nn
from .blocks import DCF, MambaBranch, ScalarFusion
from .vendor.resnet import ResNetV2


class SpatialAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.query, self.key, self.value, self.out = [nn.Linear(dim, dim) for _ in range(4)]
        self.heads, self.scale = heads, (dim // heads) ** -0.5

    def forward(self, x):
        b, l, c = x.shape
        q, k, v = [layer(x).reshape(b, l, self.heads, c // self.heads).transpose(1, 2)
                   for layer in (self.query, self.key, self.value)]
        y = ((q @ k.transpose(-2, -1)) * self.scale).softmax(-1) @ v
        return self.out(y.transpose(1, 2).reshape(b, l, c))


class HAMTokenBlock(nn.Module):
    def __init__(self, dim=768, heads=12, mlp_dim=3072, dropout=.1, backend='cuda'):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attention = SpatialAttention(dim, heads)
        self.mamba, self.fusion = MambaBranch(dim, backend), ScalarFusion()
        self.fc1, self.fc2 = nn.Linear(dim, mlp_dim), nn.Linear(mlp_dim, dim)
        self.dropout, self.activation = nn.Dropout(dropout), nn.GELU()

    def forward(self, x):
        z = self.norm1(x)
        x = x + self.fusion(self.attention(z), self.mamba(z))
        y = self.dropout(self.activation(self.fc1(self.norm2(x))))
        return x + self.dropout(self.fc2(y))


def conv_norm_relu(in_ch, out_ch):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                         nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


class DecoderStage(nn.Module):
    def __init__(self, incoming, skip, outgoing):
        super().__init__()
        self.up = DCF(incoming, outgoing, 2, 'up')
        self.refine = nn.Sequential(conv_norm_relu(outgoing + skip, outgoing), conv_norm_relu(outgoing, outgoing))

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                raise ValueError('CNN skip spatial size differs from decoder')
            x = torch.cat([x, skip], 1)
        return self.refine(x)


class HAMDCFSegmentation(nn.Module):
    def __init__(self, image_size=224, classes=9, dim=768, depth=12, heads=12,
                 mlp_dim=3072, backend='cuda', dropout=.1):
        super().__init__()
        if image_size % 16 or image_size < 32:
            raise ValueError('Square input size must be a multiple of16, at least32')
        self.image_size = image_size
        self.backbone = ResNetV2((3, 4, 9), 1)
        self.embedding = nn.Conv2d(1024, dim, 1)
        self.position = nn.Parameter(torch.zeros(1, (image_size // 16) ** 2, dim))
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([HAMTokenBlock(dim, heads, mlp_dim, dropout, backend) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.bottleneck = conv_norm_relu(dim, 512)
        self.decoder = nn.ModuleList([DecoderStage(i, s, o) for i, s, o in
                                      [(512, 512, 256), (256, 256, 128), (128, 64, 64), (64, 0, 16)]])
        self.head = nn.Conv2d(16, classes, 3, padding=1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[-2:] != (self.image_size, self.image_size) or x.shape[1] not in (1, 3):
            raise ValueError('Expected [batch,1 or3,image_size,image_size]')
        x, skips = self.backbone(x.repeat(1, 3, 1, 1) if x.shape[1] == 1 else x)
        h, w = x.shape[-2:]
        x = self.dropout(self.embedding(x).flatten(2).transpose(1, 2) + self.position)
        for block in self.blocks:
            x = block(x)
        x = self.bottleneck(self.norm(x).transpose(1, 2).reshape(x.shape[0], -1, h, w))
        for index, stage in enumerate(self.decoder):
            x = stage(x, skips[index] if index < 3 else None)
        return self.head(x)

    @torch.no_grad()
    def load_r50_vit_npz(self, path):
        """Strict pretrained backbone+12 attention/MLP mapping; no silent partial load."""
        if len(self.blocks) != 12 or self.position.shape[-1] != 768:
            raise ValueError('Official R50-ViT-B weights require12 blocks/768 dimensions')
        loaded = []
        with np.load(path) as weights:
            def copy(param, key, kind='direct'):
                arr = weights[key]
                if kind == 'conv':
                    arr = arr.transpose(3, 2, 0, 1)
                elif kind == 'linear':
                    arr = arr.reshape(param.shape[1], param.shape[0]).T
                else:
                    arr = arr.reshape(param.shape)
                if arr.shape != tuple(param.shape) or not np.isfinite(arr).all():
                    raise ValueError(f'Invalid pretrained tensor {key}')
                param.copy_(torch.from_numpy(arr.copy()))
                loaded.append(key)

            copy(self.embedding.weight, 'embedding/kernel', 'conv')
            copy(self.embedding.bias, 'embedding/bias')
            copy(self.norm.weight, 'Transformer/encoder_norm/scale')
            copy(self.norm.bias, 'Transformer/encoder_norm/bias')
            pos = weights['Transformer/posembed_input/pos_embedding']
            if math.isqrt(pos.shape[1]) ** 2 != pos.shape[1]:
                pos = pos[:, 1:]
            old_side, new_side = math.isqrt(pos.shape[1]), self.image_size // 16
            if old_side ** 2 != pos.shape[1]:
                raise ValueError('Pretrained position grid is not square')
            pos = zoom(pos.reshape(old_side, old_side, -1), (new_side / old_side, new_side / old_side, 1), order=1)
            self.position.copy_(torch.from_numpy(pos.reshape(1, new_side * new_side, -1)))
            loaded.append('Transformer/posembed_input/pos_embedding')
            for idx, block in enumerate(self.blocks):
                prefix = f'Transformer/encoderblock_{idx}/'
                for name in ('query', 'key', 'value', 'out'):
                    layer = getattr(block.attention, name)
                    key = prefix + 'MultiHeadDotProductAttention_1/' + name
                    copy(layer.weight, key + '/kernel', 'linear')
                    copy(layer.bias, key + '/bias')
                for name, key in [('fc1', 'MlpBlock_3/Dense_0'), ('fc2', 'MlpBlock_3/Dense_1')]:
                    copy(getattr(block, name).weight, prefix + key + '/kernel', 'linear')
                    copy(getattr(block, name).bias, prefix + key + '/bias')
                for name, key in [('norm1', 'LayerNorm_0'), ('norm2', 'LayerNorm_2')]:
                    copy(getattr(block, name).weight, prefix + key + '/scale')
                    copy(getattr(block, name).bias, prefix + key + '/bias')
            copy(self.backbone.root.conv.weight, 'conv_root/kernel', 'conv')
            copy(self.backbone.root.gn.weight, 'gn_root/scale')
            copy(self.backbone.root.gn.bias, 'gn_root/bias')
            for bname, block in self.backbone.body.named_children():
                for uname, unit in block.named_children():
                    p = f'{bname}/{uname}/'
                    for n in (1, 2, 3):
                        copy(getattr(unit, f'conv{n}').weight, p + f'conv{n}/kernel', 'conv')
                        copy(getattr(unit, f'gn{n}').weight, p + f'gn{n}/scale')
                        copy(getattr(unit, f'gn{n}').bias, p + f'gn{n}/bias')
                    if hasattr(unit, 'downsample'):
                        copy(unit.downsample.weight, p + 'conv_proj/kernel', 'conv')
                        copy(unit.gn_proj.weight, p + 'gn_proj/scale')
                        copy(unit.gn_proj.bias, p + 'gn_proj/bias')
        return {'sha256': hashlib.sha256(open(path, 'rb').read()).hexdigest(),
                'loaded_tensor_count': len(loaded), 'loaded_keys': loaded,
                'new_parameters': 'Mamba branches, fusion gates, decoder and segmentation head'}
