"""One interface over whole-slide formats: OpenSlide (svs, tiff, ndpi, mrxs)
and Zeiss CZI. Coordinates are level-0 pixels measured from the top-left of the
image. CZI mosaics have their own origin (often non-zero or negative); the CZI
reader subtracts the bounding-box origin so the same convention holds."""
from pathlib import Path

import cv2
import numpy as np

OPENSLIDE_EXT = (".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".bif")
CZI_EXT = (".czi",)


def _resize(rgb, out_size):
    """To out_size x out_size: area-averaged when shrinking, cubic when enlarging."""
    if rgb.shape[0] == out_size and rgb.shape[1] == out_size:
        return np.ascontiguousarray(rgb)
    interp = cv2.INTER_AREA if rgb.shape[0] > out_size else cv2.INTER_CUBIC
    return cv2.resize(rgb, (out_size, out_size), interpolation=interp)


class OpenSlideReader:
    def __init__(self, path):
        import openslide
        self._s = openslide.OpenSlide(str(path))
        self.dimensions = tuple(self._s.dimensions)
        p = self._s.properties
        mpp = p.get("openslide.mpp-x") or p.get("aperio.MPP")
        self.mpp = float(mpp) if mpp else None

    @staticmethod
    def _rgb(im):
        from PIL import Image
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])                    # transparent -> white
        return np.asarray(bg)

    def thumbnail(self, max_side):
        return self._rgb(self._s.get_thumbnail((max_side, max_side)).convert("RGBA"))

    def read_region(self, x, y, size, out_size):
        # The finest level that is still at least as fine as the output.
        level = self._s.get_best_level_for_downsample(max(size / out_size, 1.0))
        ds = self._s.level_downsamples[level]
        n = max(1, int(round(size / ds)))
        im = self._s.read_region((int(round(x)), int(round(y))), level, (n, n))
        return _resize(self._rgb(im), out_size)

    def close(self):
        self._s.close()


class CziReader:
    def __init__(self, path):
        try:
            from pylibCZIrw import czi as pyczi
        except ImportError as e:
            raise ImportError("reading .czi needs pylibCZIrw: pip install pylibCZIrw") from e
        self._doc = pyczi.CziReader(str(path))
        box = self._doc.total_bounding_rectangle
        self._x0, self._y0 = int(box.x), int(box.y)
        self.dimensions = (int(box.w), int(box.h))
        self.mpp = None
        try:
            dist = self._doc.metadata["ImageDocument"]["Metadata"]["Scaling"]["Items"]["Distance"]
            for d in dist if isinstance(dist, list) else [dist]:
                if d.get("@Id") == "X":
                    self.mpp = float(d["Value"]) * 1e6          # metres -> um
        except (KeyError, TypeError, ValueError):
            pass

    def _read(self, x, y, w, h, zoom):
        arr = self._doc.read(roi=(self._x0 + int(round(x)), self._y0 + int(round(y)),
                                  int(round(w)), int(round(h))),
                             zoom=float(zoom), plane={"C": 0},
                             background_pixel=(255, 255, 255))
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected a 3-channel BGR array from the CZI, got shape {arr.shape}")
        return np.ascontiguousarray(arr[..., ::-1])             # BGR -> RGB

    def thumbnail(self, max_side):
        w, h = self.dimensions
        return self._read(0, 0, w, h, min(1.0, max_side / max(w, h)))[:max_side, :max_side]

    def read_region(self, x, y, size, out_size):
        # Same rule as training and the OpenSlide path: read at full resolution,
        # then area-average (shrinking) or cubic (enlarging). libCZI's own
        # downscaling gives blurrier tiles.
        return _resize(self._read(x, y, size, size, 1.0), out_size)

    def close(self):
        self._doc.close()


def open_slide(path):
    ext = Path(path).suffix.lower()
    if ext in OPENSLIDE_EXT:
        return OpenSlideReader(path)
    if ext in CZI_EXT:
        return CziReader(path)
    raise ValueError(f"unsupported slide format {ext!r}; supported: "
                     f"{', '.join(OPENSLIDE_EXT + CZI_EXT)}")
