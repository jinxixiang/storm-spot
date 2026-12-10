import numpy as np

from storm_st.grid import hex_grid, neighbourhoods


def test_hex_grid_pitch_and_units():
    mask = np.ones((500, 600), dtype=bool)             # 8 um/px -> 4.0 x 4.8 mm
    g = hex_grid(mask, mask_mpp=8.0, mpp=0.25)
    xy = g["xy"]
    assert xy.dtype == np.float32 and xy.shape[1] == 2
    d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    assert np.allclose(d.min(1), 400.0, atol=1.0)      # 100 um at 0.25 um/px
    centre = np.argmin(((xy - xy.mean(0)) ** 2).sum(1))
    assert (np.abs(d[centre] - 400.0) < 1.0).sum() == 6
    assert xy[:, 0].max() < 600 * 32 and xy[:, 1].max() < 500 * 32
    assert len(set(zip(g["row"], g["col"]))) == len(xy)


def test_hex_grid_keeps_only_tissue():
    mask = np.zeros((500, 600), dtype=bool)
    mask[100:300, 200:400] = True
    g = hex_grid(mask, mask_mpp=8.0, mpp=0.5)
    x, y = g["xy"][:, 0] * 0.5 / 8.0, g["xy"][:, 1] * 0.5 / 8.0     # back to mask px
    assert len(x) > 100
    assert x.min() > 190 and x.max() < 410 and y.min() > 90 and y.max() < 310
    assert (g["tissue_frac"] >= 0.5).all()
    assert hex_grid(np.zeros((50, 50), bool), 8.0, 0.5)["xy"].shape == (0, 2)


def test_neighbourhoods_centre_first_and_padded():
    g = hex_grid(np.ones((300, 300), bool), mask_mpp=8.0, mpp=0.5)
    xy = g["xy"]
    nb = neighbourhoods(xy, spacing_px=200.0)
    assert nb.shape == (len(xy), 25) and nb.dtype == np.int64
    assert (nb[:, 0] == np.arange(len(xy))).all()
    centre = np.argmin(((xy - xy.mean(0)) ** 2).sum(1))
    row = nb[centre]
    assert (row >= 0).all()
    dist = np.sqrt(((xy[row] - xy[centre]) ** 2).sum(1))
    assert (np.diff(dist) >= -1e-3).all() and dist.max() < 200.0 * 3
    corner = np.argmin(xy.sum(1))
    assert (nb[corner] == -1).any()
    assert (nb[corner][nb[corner] >= 0][0]) == corner


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
