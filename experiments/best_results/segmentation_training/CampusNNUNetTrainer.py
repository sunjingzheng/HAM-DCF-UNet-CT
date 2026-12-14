"""An nnU-Net pilot trainer with atomic checkpoints and resumable time slices."""
import json
import os
from pathlib import Path
import time

import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class CampusChunkComplete(Exception):
    pass


class CampusNNUNetTrainer(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, unpack_dataset=True,
                 device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset=unpack_dataset, device=device)
        self.num_epochs = 50
        self.save_every = 1
        self.pilot_epochs = int(os.environ['HAMDCF_NNUNET_PILOT_EPOCHS'])
        self.chunk_seconds = float(os.environ['HAMDCF_NNUNET_CHUNK_SECONDS'])
        self.chunk_started = time.monotonic()

    def save_checkpoint(self, filename):
        destination = Path(filename)
        temporary = destination.with_name(destination.name + '.part')
        super().save_checkpoint(str(temporary))
        if temporary.is_file():
            temporary.replace(destination)

    def on_epoch_end(self):
        super().on_epoch_end()
        status = Path(os.environ['HAMDCF_NNUNET_TRAIN_STATUS'])
        record = {'epoch': self.current_epoch, 'pilot_epochs': self.pilot_epochs, 'schedule_epochs': self.num_epochs,
                  'train_loss': float(self.logger.my_fantastic_logging['train_losses'][-1]),
                  'training_patch_pseudo_dice': float(self.logger.my_fantastic_logging['mean_fg_dice'][-1]),
                  'checkpoint_latest': str(Path(self.output_folder) / 'checkpoint_latest.pth'),
                  'seconds_in_invocation': time.monotonic() - self.chunk_started}
        temporary = status.with_name(status.name + '.part')
        temporary.write_text(json.dumps(record, indent=2), encoding='utf-8')
        temporary.replace(status)
        if self.current_epoch >= self.pilot_epochs or time.monotonic() - self.chunk_started >= self.chunk_seconds:
            raise CampusChunkComplete()
