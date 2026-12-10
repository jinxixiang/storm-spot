import numpy as np

from storm_st.tissue import tissue_mask


def _slide():
    rng = np.random.default_rng(0)
    img = np.full((400, 500, 3), 242, dtype=np.uint8)                  # glass
    img[100:300, 150:350] = (205, 120, 175)                            # H&E pink
    img[20:40, 20:120] = (15, 15, 15)                                  # black marker
    img[350:353, 400:403] = (205, 120, 175)                            # a speck
    noise = rng.integers(-6, 7, img.shape)
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


def test_finds_tissue_and_ignores_glass_marker_and_specks():
    m = tissue_mask(_slide())
    assert m.dtype == bool and m.shape == (400, 500)
    truth = np.zeros((400, 500), bool)
    truth[100:300, 150:350] = True
    iou = (m & truth).sum() / (m | truth).sum()
    assert iou > 0.95, iou
    assert not m[20:40, 20:120].any()
    assert not m[345:358, 395:408].any()


def test_blue_and_green_pen_ink_is_not_tissue():
    rng = np.random.default_rng(1)
    img = np.full((400, 500, 3), 242, dtype=np.uint8)                  # glass
    img[100:300, 100:250] = (205, 120, 175)                            # H&E pink
    img[100:300, 250:400] = (200, 170, 230)                            # pale lilac tissue (lung)
    img[180:220, 60:440] = (30, 70, 200)                               # blue pen across the tissue
    img[20:60, 300:460] = (40, 160, 70)                                # green pen on glass
    img = np.clip(img.astype(int) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
    m = tissue_mask(img)
    assert not m[185:215, 60:440].any(), "blue ink kept as tissue"
    assert not m[20:60, 300:460].any(), "green ink kept as tissue"
    for rows in (slice(110, 165), slice(235, 290)):                    # tissue either side of the stroke
        assert m[rows, 110:240].mean() > 0.98 and m[rows, 260:390].mean() > 0.98


def test_blank_slide_gives_empty_mask():
    blank = np.full((200, 200, 3), 240, dtype=np.uint8)
    assert not tissue_mask(blank).any()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
