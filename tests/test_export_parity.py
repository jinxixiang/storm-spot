"""storm_st on a held-out slide's packed tiles must reproduce the predictions
the finetune run wrote. Proves the export and the encode-once path."""
import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import BallTree

from _paths import PACK_HVG, RELEASE_TEST, RESULTS
from storm_st.model import h0mini_norm_stats, load_model

SLIDE = "NCBI829"          # liver eval slide


def _neighbours(coords, spacing_px, grid=5):
    r = spacing_px * (grid - 1) / 2.0 * np.sqrt(2) * 1.05
    ind, dist = BallTree(coords).query_radius(coords, r=r, return_distance=True)
    out = np.full((len(coords), grid * grid), -1, dtype=np.int64)
    for i, (a, d) in enumerate(zip(ind, dist)):
        a = a[np.argsort(d)][: grid * grid]
        out[i, : len(a)] = a
    return out


def test_liver_hvg500_matches_the_finetune_run():
    dev = "cuda"
    model, genes, cfg = load_model(str(RELEASE_TEST), "liver", "hvg500", dev)
    with h5py.File(PACK_HVG / "liver" / f"{SLIDE}.h5", "r") as f:
        tiles = f["tile"][:]
        coords = f["coords"][:].astype(np.float64)
        barcodes = [b.decode() for b in f["barcode"][:]]
        spacing = float(f.attrs["spacing_um"]) / float(f.attrs["native_mpp"])

    mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in h0mini_norm_stats())
    feats = []
    for i in range(0, len(tiles), 256):
        t = torch.from_numpy(tiles[i:i + 256]).to(dev).permute(0, 3, 1, 2).float() / 255
        feats.append(model.encode_tiles((t - mean) / std))
    feats = torch.cat(feats + [torch.zeros(1, 768, device=dev)])        # row -1 = padding
    xy = torch.cat([torch.tensor(coords, dtype=torch.float32, device=dev),
                    torch.full((1, 2), -1.0, device=dev)])

    nb = torch.from_numpy(_neighbours(coords, spacing)).to(dev)
    pred = torch.cat([model.predict_centre(feats[nb[i:i + 256]], xy[nb[i:i + 256]])
                      for i in range(0, len(nb), 256)]).cpu().numpy()
    got = pd.DataFrame(pred, index=barcodes, columns=genes)

    ref = pd.read_parquet(RESULTS / "unified_hvg500" / "liver" / "predictions" / f"{SLIDE}.parquet")
    got = got.loc[ref.index, ref.columns]
    diff = np.abs(got.values - ref.values).max()
    r = [np.corrcoef(got[g], ref[g])[0, 1] for g in ref.columns if ref[g].std() > 0]
    print(f"max abs diff {diff:.5f}, min per-gene r {min(r):.6f}")
    assert diff < 1e-2, diff
    assert min(r) > 0.999, min(r)
    assert cfg["organ"] == "liver" and cfg["n_genes"] == len(genes) == 500


def test_liver_hvg500_on_cpu_matches_the_finetune_run():
    """CPU only: ~30 neighbouring held-out spots (and their neighbours) in fp32."""
    dev = "cpu"
    model, genes, _ = load_model(str(RELEASE_TEST), "liver", "hvg500", dev)
    with h5py.File(PACK_HVG / "liver" / f"{SLIDE}.h5", "r") as f:
        coords = f["coords"][:].astype(np.float64)
        barcodes = [b.decode() for b in f["barcode"][:]]
        spacing = float(f.attrs["spacing_um"]) / float(f.attrs["native_mpp"])
        nb_all = _neighbours(coords, spacing)
        mid = coords[len(coords) // 2]
        centres = np.argsort(((coords - mid) ** 2).sum(1))[:30]
        need = np.unique(nb_all[centres][nb_all[centres] >= 0])
        tiles = f["tile"][need.tolist()]                    # sorted unique indices

    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in h0mini_norm_stats())
    feats = torch.zeros(len(coords) + 1, 768)               # row -1 = padding
    for i in range(0, len(need), 64):
        t = torch.from_numpy(tiles[i:i + 64]).permute(0, 3, 1, 2).float() / 255
        feats[torch.from_numpy(need[i:i + 64])] = model.encode_tiles((t - mean) / std)
    xy = torch.cat([torch.tensor(coords, dtype=torch.float32), torch.full((1, 2), -1.0)])
    nb = torch.from_numpy(nb_all[centres])
    pred = model.predict_centre(feats[nb], xy[nb]).numpy()
    got = pd.DataFrame(pred, index=[barcodes[i] for i in centres], columns=genes)

    ref = pd.read_parquet(RESULTS / "unified_hvg500" / "liver" / "predictions" / f"{SLIDE}.parquet")
    ref = ref.loc[got.index, got.columns]
    diff = np.abs(got.values - ref.values).max()
    print(f"cpu: {len(centres)} spots, {len(need)} tiles, max abs diff {diff:.5f}")
    assert diff < 1e-2, diff


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
