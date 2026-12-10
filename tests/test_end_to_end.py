"""From a raw whole-slide image to predictions, scored against measured
expression on a held-out Visium slide."""
import json
import os
from pathlib import Path

import h5py
import numpy as np

from _paths import HEST_LIVER_WSI, NLST_SVS, PACK_HVG, RELEASE_TEST, RESULTS
from storm_st import STORMPredictor


def test_raw_wsi_recovers_the_reported_score():
    with h5py.File(PACK_HVG / "liver" / "NCBI829.h5", "r") as f:
        coords = f["coords"][:].astype(np.float32)
        truth = f["hvg_smooth"][:].astype(np.float32)
        genes = [g.decode() if isinstance(g, bytes) else str(g) for g in f.attrs["genes"]]
    model = STORMPredictor.from_pretrained(str(RELEASE_TEST), organ="liver", panel="hvg500")
    adata = model.predict(HEST_LIVER_WSI, coords=coords)
    assert list(adata.var_names) == genes and adata.n_obs == len(coords)
    assert np.allclose(adata.obsm["spatial"], coords)
    assert all(n.startswith("spot") for n in adata.obs_names)
    assert adata.X.dtype == np.float32 and adata.X.flags["C_CONTIGUOUS"]

    pred = np.asarray(adata.X)
    r = [np.corrcoef(pred[:, j], truth[:, j])[0, 1] for j in range(truth.shape[1])
         if truth[:, j].std() > 0 and pred[:, j].std() > 0]
    got = float(np.mean(r))
    ref = json.loads((RESULTS / "unified_hvg500" / "liver" / "metrics.json").read_text()
                     )["per_slide"]["NCBI829"]["pcc_gene"]
    print(f"pcc_gene from the raw WSI {got:.4f}, finetune run {ref:.4f}")
    assert abs(got - ref) < 0.01, (got, ref)


def test_bad_coords_are_rejected_before_any_work():
    model = STORMPredictor.from_pretrained(str(RELEASE_TEST), organ="liver", panel="hvg500")
    good = np.random.rand(30, 2).astype(np.float32) * 1000
    nan = good.copy()
    nan[3, 1] = np.nan
    inf = good.copy()
    inf[0, 0] = np.inf
    for bad in (np.zeros((30, 3)), np.zeros((5, 5)).T[:2].copy(), good.T, nan, inf,
                good[:, 0]):
        try:
            model.predict("/nonexistent/slide.svs", coords=bad)
        except ValueError as e:
            assert "(N, 2)" in str(e) and "pixels" in str(e), str(e)
        else:
            raise AssertionError(f"expected ValueError for shape {bad.shape}")


def test_weights_recorded_from_the_environment():
    old = os.environ.get("STORM_ST_WEIGHTS")
    os.environ["STORM_ST_WEIGHTS"] = str(RELEASE_TEST)
    try:
        model = STORMPredictor.from_pretrained(None, organ="liver", panel="hvg500")
        xy = np.array([[20000 + 400 * i, 20000 + 400 * j]
                       for i in range(5) for j in range(5)], dtype=np.float32)
        adata = model.predict(HEST_LIVER_WSI, coords=xy)
    finally:
        if old is None:
            os.environ.pop("STORM_ST_WEIGHTS", None)
        else:
            os.environ["STORM_ST_WEIGHTS"] = old
    assert adata.uns["storm_st"]["weights"] == str(Path(RELEASE_TEST).resolve())


def test_virtual_grid_on_an_svs():
    model = STORMPredictor.from_pretrained(str(RELEASE_TEST), organ="lung", panel="hvg500")
    adata = model.predict(NLST_SVS)
    assert adata.n_obs > 200 and adata.n_vars == 500
    x = np.asarray(adata.X)
    assert x.dtype == np.float32 and np.isfinite(x).all() and (x >= 0).all()
    assert x.std(0).mean() > 0.01, "predictions do not vary across spots"
    assert {"row", "col", "tissue_frac"} <= set(adata.obs.columns)
    assert adata.obs_names[0].startswith("r") and adata.obs_names.is_unique
    meta = adata.uns["storm_st"]
    assert meta["organ"] == "lung" and meta["panel"] == "hvg500"
    assert 0.2 < meta["mpp"] < 0.3 and meta["spot_pitch_um"] == 100.0


def test_missing_resolution_is_an_error():
    model = STORMPredictor.from_pretrained(str(RELEASE_TEST), organ="lung", panel="hvg500")

    class NoMpp:
        dimensions, mpp = (10000, 10000), None
        def close(self): pass

    try:
        model._resolution(NoMpp(), None)
    except ValueError as e:
        assert "mpp=" in str(e)
    else:
        raise AssertionError("expected ValueError")
    assert model._resolution(NoMpp(), 0.5) == 0.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
