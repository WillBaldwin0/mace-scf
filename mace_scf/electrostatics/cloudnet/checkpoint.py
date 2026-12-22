"""Exact Cloudnet continuation beside the trainer's best/EMA export checkpoints."""
from pathlib import Path
import json
import random
import numpy as np
import torch


class CloudCheckpoint:
    def __init__(self, path, metadata, restart):
        self.path = Path(path)
        self.metadata = metadata
        self.restart = restart
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.path.with_suffix('.json')
        if restart and self.path.exists():
            previous = json.loads(self.metadata_path.read_text())
            if previous != metadata:
                raise ValueError('Cloudnet restart settings differ from the saved stage; use a new stage or run directory')
        self.metadata_path.write_text(json.dumps(metadata, indent=2)+'\n')

    def restore(self, model, optimizer, scheduler, ema, device):
        if not self.restart or not self.path.exists():
            return None
        state = torch.load(self.path, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        if (ema is None) != (state['ema'] is None):
            raise ValueError('Cloudnet continuation requires the saved EMA setting')
        if ema is not None:
            ema.load_state_dict(state['ema'])
        torch.set_rng_state(state['torch_rng'].cpu())
        if state['cuda_rng'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
        return state['progress']

    def save(self, model, optimizer, scheduler, ema, progress):
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     ema=None if ema is None else ema.state_dict(), progress=progress,
                     torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                     numpy_rng=np.random.get_state(), python_rng=random.getstate())
        temporary = self.path.with_suffix('.tmp')
        torch.save(state, temporary)
        temporary.replace(self.path)
