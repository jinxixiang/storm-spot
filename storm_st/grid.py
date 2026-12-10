"""Virtual Visium spots on a tissue mask, and their 5x5 neighbourhoods."""
import cv2
import numpy as np
from sklearn.neighbors import BallTree

ROW_STEP = np.sqrt(3) / 2          # row spacing of a hexagonal lattice, in pitches


def hex_grid(mask, mask_mpp, mpp, pitch_um=100.0, min_tissue=0.5):
    """Hexagonal spot centres over `mask`, kept where the spot is on tissue.

    `mask` is a boolean tissue image at `mask_mpp` um/px; `mpp` is the slide's
    level-0 resolution. Rows are `pitch * sqrt(3)/2` apart and odd rows are
    shifted by half a pitch, as on a Visium slide. Returned `xy` is in level-0
    pixels.
    """
    h, w = mask.shape
    pitch = pitch_um / mask_mpp                              # in mask pixels
    k = max(1, int(round(pitch)))
    frac = cv2.boxFilter(mask.astype(np.float32), -1, (k, k), normalize=True,
                         borderType=cv2.BORDER_CONSTANT)     # tissue share of each spot square

    n_rows = max(0, int((h - pitch) / (pitch * ROW_STEP)) + 1)
    n_cols = max(0, int((w - pitch) / pitch) + 1)
    row, col = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
    row, col = row.ravel(), col.ravel()
    y = pitch / 2 + row * pitch * ROW_STEP
    x = pitch / 2 + col * pitch + (row % 2) * pitch / 2
    ok = x <= w - pitch / 2
    row, col, x, y = row[ok], col[ok], x[ok], y[ok]

    tf = frac[np.clip(y.astype(int), 0, h - 1), np.clip(x.astype(int), 0, w - 1)]
    keep = tf >= min_tissue
    scale = mask_mpp / mpp
    return {"xy": (np.stack([x, y], 1)[keep] * scale).astype(np.float32),
            "row": row[keep].astype(np.int32), "col": col[keep].astype(np.int32),
            "tissue_frac": tf[keep].astype(np.float32)}


def neighbourhoods(xy, spacing_px, grid_size=5):
    """For each spot, itself then its nearest neighbours, `grid_size**2` wide.

    The radius reaches the corner of a grid_size x grid_size block, the rule the
    model was trained with (finetune_spot/datasets.py). Short neighbourhoods are
    padded with -1.
    """
    n = grid_size * grid_size
    out = np.full((len(xy), n), -1, dtype=np.int64)
    if len(xy) == 0:
        return out
    xy = np.asarray(xy, dtype=np.float64)
    radius = spacing_px * (grid_size - 1) / 2.0 * np.sqrt(2) * 1.05
    ind, dist = BallTree(xy).query_radius(xy, r=radius, return_distance=True)
    for i, (a, d) in enumerate(zip(ind, dist)):
        a = a[np.argsort(d, kind="stable")][:n]
        out[i, :len(a)] = a
    return out
