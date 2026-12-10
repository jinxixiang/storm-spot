"""Cut one tile per spot from the slide and encode it with H0-mini."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .model import h0mini_norm_stats
from .readers import open_slide

TILE_PX = 224


class TileDataset(Dataset):
    """The `fov_px` square centred on each spot, resized to 224 and normalised."""

    def __init__(self, path, xy, fov_px):
        self.path, self.xy, self.fov_px = str(path), np.asarray(xy), float(fov_px)
        mean, std = h0mini_norm_stats()
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self._reader = None                         # opened per worker

    def __len__(self):
        return len(self.xy)

    def __getitem__(self, i):
        if self._reader is None:
            self._reader = open_slide(self.path)
        cx, cy = self.xy[i]
        half = self.fov_px / 2
        rgb = self._reader.read_region(cx - half, cy - half, self.fov_px, TILE_PX)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        return (t - self.mean) / self.std

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_reader"] = None
        return state


@torch.no_grad()
def encode_slide(model, path, xy, fov_px, device, batch_size=256, num_workers=8):
    """-> (N, 768) H0-mini features for the tiles at `xy`, on `device`."""
    loader = DataLoader(TileDataset(path, xy, fov_px), batch_size=batch_size,
                        num_workers=num_workers, shuffle=False)
    return torch.cat([model.encode_tiles(batch.to(device, non_blocking=True))
                      for batch in loader])
