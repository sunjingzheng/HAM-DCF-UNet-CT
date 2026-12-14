"""Continue the same nnU-Net optimizer schedule in a separate checkpoint directory."""
import json
import os
from pathlib import Path
import time

from nnunetv2.training.nnUNetTrainer.CampusNNUNetTrainer import CampusNNUNetTrainer, CampusChunkComplete
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class CampusNNUNetContinuation(CampusNNUNetTrainer):
    def on_epoch_end(self):
        nnUNetTrainer.on_epoch_end(self)
        status = Path(os.environ['HAMDCF_NNUNET_TRAIN_STATUS'])
        record = {'epoch': self.current_epoch, 'target_epochs': self.num_epochs,
                  'train_loss': float(self.logger.my_fantastic_logging['train_losses'][-1]),
                  'training_patch_pseudo_dice': float(self.logger.my_fantastic_logging['mean_fg_dice'][-1]),
                  'seconds_in_invocation': time.monotonic() - self.chunk_started}
        temporary = status.with_name(status.name + '.part')
        temporary.write_text(json.dumps(record, indent=2), encoding='utf-8')
        temporary.replace(status)
        if self.current_epoch < self.num_epochs and time.monotonic() - self.chunk_started >= self.chunk_seconds:
            raise CampusChunkComplete()
