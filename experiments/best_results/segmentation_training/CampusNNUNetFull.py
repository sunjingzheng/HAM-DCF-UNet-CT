"""Fresh 18-patient fine-tuning after a separately scored internal pilot."""
import torch

from nnunetv2.training.nnUNetTrainer.CampusNNUNetContinuation import CampusNNUNetContinuation


class CampusNNUNetFull(CampusNNUNetContinuation):
    def __init__(self, plans, configuration, fold, dataset_json, unpack_dataset=True,
                 device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset=unpack_dataset, device=device)
        self.num_epochs = 30
        self.initial_lr = .002


class CampusNNUNetFullWeighted(CampusNNUNetFull):
    def _build_loss(self):
        loss = super()._build_loss()
        base = loss.loss if self.enable_deep_supervision else loss
        assert isinstance(base.ce, torch.nn.CrossEntropyLoss) and base.ce.weight is None
        base.ce.weight = torch.tensor([1., 1., 2., 1., 1., 1.5, 1., 2., 1.], dtype=torch.float32, device=self.device)
        return loss
