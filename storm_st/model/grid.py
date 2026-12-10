"""Projection of irregularly-spaced spots onto a dense grid.

Kept separate from the transformer because this is where spot ORDER is decided,
and order is the thing that silently corrupts training when it goes wrong. The
grid is read out row-major while callers supply spots sorted by distance from a
centre, so `index_grid` carries the permutation back out.
"""
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt



def cluster_1d(coords: torch.Tensor, tolerance: float) -> torch.Tensor:
    """Bin 1-D coordinates into consecutive integer indices by GAP, not equality.

    Coordinates whose sorted neighbour is within `tolerance` share an index.
    This is what lets a hexagonal Visium lattice collapse onto a square grid:
    its rows are offset by half a spot spacing, so exact-value binning gives one
    column per distinct x and the grid explodes (measured: 12x7 for a 25-spot
    Visium neighbourhood, 37% occupied; 14x15 and 12% for legacy ST).
    """
    sorted_coords, sort_idx = coords.sort()
    gaps = sorted_coords[1:] - sorted_coords[:-1]
    jumps = (gaps > tolerance).long()
    cluster_ids = torch.cat(
        [torch.zeros(1, dtype=torch.long, device=coords.device), jumps]).cumsum(0)
    out = torch.zeros_like(cluster_ids)
    out[sort_idx] = cluster_ids
    return out


def estimate_patch_spacing(coords: torch.Tensor):
    """
    Estimates the average patch spacing dynamically based on pairwise distances.
    This provides a normalization factor without requiring a predefined patch_size_lv0.
    """
    if coords.shape[0] < 2:
        return 1.0  # Default to 1 if there are not enough patches

    # Compute pairwise distances between patches
    coord_diff = coords.unsqueeze(1) - coords.unsqueeze(0)  # Shape: (N, N, 2)
    pairwise_distances = torch.norm(coord_diff, dim=-1)  # Euclidean distance matrix (N, N)

    # Get the minimum non-zero distance (avoid self-zero distances)
    min_distances, _ = torch.topk(pairwise_distances, k=2, dim=-1, largest=False)  # Get two smallest values
    estimated_spacing = min_distances[:, 1].mean()  # Use second smallest value (first is always zero)

    return estimated_spacing

def grid_layout(coords: torch.Tensor):
    """Which grid cell each spot occupies, and how big the grid must be.

    GEOMETRY ONLY -- it reads `coords` and never touches features. That split is
    the point: the H&E and ST tokens of a multimodal batch describe the SAME
    spots at the SAME coordinates, so this runs once and both feature tensors
    are scattered onto the result. It used to run twice per step, identically.

    Returns (rows, cols, grid_H, grid_W) with `rows`/`cols` in the caller's spot
    order.
    """
    # Bin coordinates by GAP, halving the tolerance until no two spots want the
    # same cell. Binning on exact values instead (v5/v6) gives one column per
    # distinct float, which is fine on a square lattice (Xenium, Visium HD reach
    # ~98% occupancy) but wrong for the hexagonal Visium layout and for legacy
    # ST: the grid inflates, so the ALiBi bias -- computed in GRID units -- no
    # longer tracks physical distance, and it does so worst on the two platforms
    # that make up most of the corpus.
    n = coords.shape[0]
    if n == 0:
        # `cluster_1d` returns a length-1 result for an empty input (it seeds
        # the cumsum with a zero), which would fabricate one occupied cell out
        # of no spots. Unreachable while every sample keeps its centre spot,
        # but the caller asserts on the occupancy count and would fail 1 != 0.
        empty = torch.zeros(0, dtype=torch.long, device=coords.device)
        return empty, empty, 1, 1
    tolerance = float(estimate_patch_spacing(coords)) * 0.5
    for _ in range(20):
        cols = cluster_1d(coords[:, 0], tolerance)
        rows = cluster_1d(coords[:, 1], tolerance)
        if torch.unique(torch.stack([rows, cols], dim=1), dim=0).shape[0] == n:
            break
        tolerance *= 0.5
    # Falling out of the loop is survivable: two spots then share a cell, the
    # occupancy count below comes up short and the assert fires, rather than one
    # spot's features silently overwriting another's.
    return rows, cols, int(rows.max().item()) + 1, int(cols.max().item()) + 1


def preprocess_features_sparse(features, coords: torch.Tensor, save_path: str = None,
                               orig_idx: torch.Tensor = None):
    """
    Projects irregularly sampled features into an expanded square grid,
    ensuring that each feature has a unique position and no features are lost.

    `features` is one (N, C) tensor, or a sequence of them sharing `coords` --
    the multimodal case, where the geometry is identical by construction. The
    returned feature grid matches: one tensor in, one out; a list in, a list out.

    Also returns `index_grid`, giving for each occupied grid cell the index of
    the spot that landed there (-1 where empty). This projection REORDERS spots:
    the dataset emits them sorted by distance from the centre, while the grid is
    read out row-major, so token k is not spot k. Without this map the training
    loss silently compares a prediction against a different spot's label.
    """
    one = torch.is_tensor(features)
    feats = [features] if one else list(features)

    # Remove extra dimensions
    feats = [f.squeeze(0) if f.dim() == 3 else f for f in feats]
    coords = coords.squeeze(0) if coords.dim() == 3 else coords

    rows, cols, grid_H, grid_W = grid_layout(coords)

    # Scatter by flat cell index rather than a Python loop over spots. The loop
    # this replaces called int(grid_y[i]) per spot, which is a GPU->CPU sync per
    # spot per batch item per modality -- ~1600 of them per step at batch 16,
    # grid 5 -- and wrote into the grid in place, under autograd.
    device = coords.device
    flat = rows * grid_W + cols                                   # (N,)
    n_cells = grid_H * grid_W

    bg_mask = torch.zeros(n_cells, dtype=torch.bool, device=device)
    bg_mask[flat] = True
    # Ensure no tokens are lost. A short count means two spots claimed one cell
    # and one of them was overwritten -- see grid_layout.
    assert bg_mask.sum() == coords.shape[0], f"{bg_mask.sum()} != {coords.shape[0]}"

    if orig_idx is None:
        orig_idx = torch.arange(coords.shape[0], device=device)
    index_grid = torch.full((n_cells,), -1, dtype=torch.long, device=device)
    index_grid[flat] = orig_idx

    grids = []
    for f in feats:
        # new_zeros follows the input dtype. Today `patch_features` always
        # arrives fp32 (encoder.py casts H&E back with .to(dtype=dtype) and the
        # ST path promotes through st_embedding), so this matches the fp32 grid
        # the loop version hardcoded. If that ever changes, note that
        # `forward_features` does `attn_bias.…to(x_flat)` — the ALiBi bias would
        # follow the grid down to fp16 with it.
        g = f.new_zeros((n_cells, f.size(-1)))
        g[flat] = f
        # (1, C, H, W), the shape the transformer's flatten(2, 3) expects.
        grids.append(g.view(grid_H, grid_W, -1).permute(2, 0, 1).unsqueeze(0))

    # The stored "coordinates" are the cell's own (row, col), zero where empty.
    rr = torch.arange(grid_H, device=device)[:, None].expand(grid_H, grid_W)
    cc = torch.arange(grid_W, device=device)[None, :].expand(grid_H, grid_W)
    bg_mask = bg_mask.view(grid_H, grid_W)
    coords_grid = (torch.stack([rr, cc], dim=0) * bg_mask[None]).unsqueeze(0)

    # Save visualization
    if save_path is not None:
        save_grid_visualization(bg_mask.cpu().numpy(), save_path)

    return ((grids[0] if one else grids),
            coords_grid,                    # (1, 2, H, W)
            bg_mask.unsqueeze(0),           # (1, H, W)
            index_grid.view(1, grid_H, grid_W))


def save_grid_visualization(bg_mask, save_path):
    """
    Saves a visualization of the occupied grid positions.
    """
    plt.figure(figsize=(8, 8))
    plt.imshow(bg_mask, cmap="gray", interpolation="nearest")
    plt.title("Feature Grid Occupancy")
    plt.xlabel("Width (W)")
    plt.ylabel("Height (H)")
    plt.colorbar(label="Occupied (1) / Empty (0)")
    plt.savefig(save_path, dpi=300)
    plt.close()

def preprocess_features(features, coords: torch.Tensor):
    """(B, S, C) features -> one dense grid per batch item, padded to a common size.

    `features` may also be a SEQUENCE of (B, S, C) tensors sharing `coords` --
    H&E and ST tokens describe the same spots, so the grid geometry is identical
    by construction. Passing them together computes that geometry once and
    returns one grid per input, in the same order. The slide encoder used to
    call this twice with the same `patch_coords` and discard the second copy of
    the coords grid, mask and index map.
    """
    one = torch.is_tensor(features)
    feats = [features] if one else list(features)

    features_processed = []          # per batch item: list of per-modality grids
    coords_processed = []
    bg_processed = []
    idx_processed = []

    for b, coord in enumerate(coords):

        # Create a mask where coord is not [-1, -1]
        mask = ~(torch.all(coord == torch.tensor([-1.0, -1.0], device=coord.device), dim=1))

        # Apply mask to feature and coord tensors
        filtered_coord = coord[mask]
        # Index into the ORIGINAL (unfiltered) spot axis, so the map still
        # points at the right row of the label tensor after padding is dropped.
        filtered_idx = torch.nonzero(mask, as_tuple=True)[0]

        feat, coo, bg, gidx = preprocess_features_sparse(
            [f[b][mask] for f in feats], filtered_coord, orig_idx=filtered_idx)

        features_processed.append(feat)
        coords_processed.append(coo)
        bg_processed.append(bg)
        idx_processed.append(gidx)

    # Calculate maximum height and width across all features
    max_H = max([t.shape[2] for t in coords_processed])
    max_W = max([t.shape[3] for t in coords_processed])

    # Function to pad 4D tensors (features and coordinates)
    def pad_4d_tensors(tensor_list, max_H, max_W):
        padded_list = []
        for t in tensor_list:
            H = t.shape[2]
            W = t.shape[3]
            pad_H = max_H - H
            pad_W = max_W - W
            padded = F.pad(t, (0, pad_W, 0, pad_H), value=0)  # Pad W (right), then H (bottom)
            padded_list.append(padded)
        return padded_list

    # Function to pad 3D tensors (background masks)
    def pad_3d_tensors(tensor_list, max_H, max_W):
        padded_list = []
        for t in tensor_list:
            H = t.shape[1]
            W = t.shape[2]
            pad_H = max_H - H
            pad_W = max_W - W
            padded = F.pad(t, (0, pad_W, 0, pad_H), value=0)  # Pad W (right), then H (bottom)
            padded_list.append(padded)
        return padded_list

    # Pad all tensors to the maximum dimensions, then concatenate along the
    # batch dimension (dim=0). One feature grid per input modality.
    padded_features = [
        torch.cat(pad_4d_tensors([item[m] for item in features_processed],
                                 max_H, max_W))
        for m in range(len(feats))]
    padded_coords = pad_4d_tensors(coords_processed, max_H, max_W)
    padded_bg = pad_3d_tensors(bg_processed, max_H, max_W)
    # Pad the index map with -1, not 0 -- 0 is a real spot index, and padding
    # that reads as "spot 0" would silently alias onto the centre spot.
    padded_idx = [F.pad(t, (0, max_W - t.shape[2], 0, max_H - t.shape[1]), value=-1)
                  for t in idx_processed]

    return ((padded_features[0] if one else padded_features),
            torch.cat(padded_coords), torch.cat(padded_bg), torch.cat(padded_idx))

