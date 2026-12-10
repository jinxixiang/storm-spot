import cv2
import numpy as np

from _paths import NLST_SVS, SURGEN_CZI
from storm_st.readers import open_slide


def _check(reader, mpp_range):
    w, h = reader.dimensions
    assert w > 5000 and h > 5000
    assert reader.mpp is not None and mpp_range[0] < reader.mpp < mpp_range[1], reader.mpp

    thumb = reader.thumbnail(1024)
    assert thumb.dtype == np.uint8 and thumb.ndim == 3 and thumb.shape[2] == 3
    assert max(thumb.shape[:2]) <= 1024
    assert abs(thumb.shape[1] / thumb.shape[0] - w / h) < 0.02

    # H&E: tissue is saturated, and red exceeds green on it. A BGR/RGB mix-up
    # or a black background would fail one of these.
    sat = thumb.max(2).astype(int) - thumb.min(2)
    tissue = sat > 40
    assert tissue.mean() > 0.01, "no tissue in the thumbnail"
    assert thumb[..., 0][tissue].mean() > thumb[..., 1][tissue].mean()
    assert thumb[~tissue].mean() > 180, "background is not light"

    ys, xs = np.nonzero(tissue)
    cx, cy = xs[len(xs) // 2] * w / thumb.shape[1], ys[len(ys) // 2] * h / thumb.shape[0]
    size = 100.0 / reader.mpp
    tile = reader.read_region(cx - size / 2, cy - size / 2, size, 224)
    assert tile.shape == (224, 224, 3) and tile.dtype == np.uint8
    assert tile.std() > 5, "tile over tissue is flat"

    outside = reader.read_region(-10 * size, -10 * size, size, 224)
    assert outside.shape == (224, 224, 3) and outside.mean() > 240

    # Enlarging path: size < out_size.
    small = reader.read_region(cx - 50, cy - 50, 100, 224)
    assert small.shape == (224, 224, 3) and small.dtype == np.uint8
    assert small.std() > 5, "enlarged tile over tissue is flat"

    # Edge straddle: left half outside the slide must be white.
    edge = reader.read_region(-size / 2, cy - size / 2, size, 224)
    assert edge.shape == (224, 224, 3) and edge.dtype == np.uint8
    assert edge[:, :100].mean() > 240, edge[:, :100].mean()

    # Tile position: a ~2 mm square, chosen as the thumbnail window with the
    # most grey-level contrast (tissue edge), must match the same rectangle
    # cropped from the thumbnail; a crop one region width away must not.
    th, tw = thumb.shape[:2]
    big = 2000.0 / reader.mpp
    sx, sy = tw / w, th / h
    bw, bh = max(8, int(round(big * sx))), max(8, int(round(big * sy)))
    grey = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    step = max(1, bw // 4)
    best, best_std = None, -1.0
    for ty in range(0, th - bh + 1, step):
        for tx in range(0, tw - bw + 1, step):
            sd = grey[ty:ty + bh, tx:tx + bw].std()
            if sd > best_std:
                best, best_std = (tx, ty), sd
    tx, ty = best
    out = 256
    got = cv2.cvtColor(reader.read_region(tx / sx, ty / sy, bw / sx, out), cv2.COLOR_RGB2GRAY)

    def crop_corr(cx0, cy0):
        c = cv2.resize(grey[cy0:cy0 + bh, cx0:cx0 + bw], (out, out), interpolation=cv2.INTER_AREA)
        return np.corrcoef(c.ravel(), got.ravel().astype(np.float64))[0, 1]

    aligned = crop_corr(tx, ty)
    dx = bw if tx + 2 * bw <= tw else -bw
    displaced = crop_corr(tx + dx, ty)
    print(f"  tile-position corr aligned={aligned:.3f} displaced={displaced:.3f}")
    assert aligned > 0.8, aligned
    assert aligned - displaced > 0.3, (aligned, displaced)


def test_svs():
    r = open_slide(NLST_SVS)
    _check(r, (0.2, 0.3))
    r.close()


def test_czi():
    r = open_slide(SURGEN_CZI)
    _check(r, (0.05, 0.6))
    r.close()


def test_czi_tile_follows_the_training_rule():
    """A tile that needs shrinking is read at full resolution and reduced with
    INTER_AREA, as in training; libCZI's own downscaling must not be used."""
    r = open_slide(SURGEN_CZI)
    w, h = r.dimensions
    thumb = r.thumbnail(1024)
    sat = thumb.max(2).astype(int) - thumb.min(2)
    ys, xs = np.nonzero(sat > 40)
    cx, cy = xs[len(xs) // 2] * w / thumb.shape[1], ys[len(ys) // 2] * h / thumb.shape[0]
    size = 100.0 / r.mpp
    assert size > 224
    x, y = cx - size / 2, cy - size / 2
    got = r.read_region(x, y, size, 224)
    full = r._read(x, y, size, size, 1.0)
    want = cv2.resize(full, (224, 224), interpolation=cv2.INTER_AREA)
    diff = np.abs(got.astype(int) - want.astype(int))
    print(f"  czi tile vs direct zoom-1 INTER_AREA: max {diff.max()}, mean {diff.mean():.3f}")
    assert diff.max() <= 2 and diff.mean() < 0.5, (diff.max(), diff.mean())
    r.close()


def test_unsupported_extension():
    try:
        open_slide("slide.png")
    except ValueError as e:
        assert ".svs" in str(e) and ".czi" in str(e)
    else:
        raise AssertionError("expected ValueError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
