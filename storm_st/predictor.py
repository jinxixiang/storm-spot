"""The public entry point: a slide in, an AnnData of predicted expression out."""
import os
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

from sklearn.neighbors import NearestNeighbors

from .grid import hex_grid, neighbourhoods
from .hub import resolve
from .model import load_model
from .readers import open_slide
from .tiles import encode_slide
from .tissue import tissue_mask

__version__ = "0.2.1"
MPP_MIN, MPP_MAX = 0.05, 2.0   # plausible slide resolution, um/px
MASK_MPP = 8.0             # resolution the tissue mask is computed at


class STORMPredictor:
    def __init__(self, model, genes, config, device, weights):
        self.model, self.genes, self.config = model, genes, config
        self.device, self.weights = device, str(weights)
        self.organ, self.panel = config["organ"], config["panel"]
        self.grid_size = int(config["grid_size"])
        self.pitch_um = float(config["spot_pitch_um"])
        self.fov_um = float(config["tile_fov_um"])

    @classmethod
    def from_pretrained(cls, weights=None, organ=None, panel="hvg500", device="cuda"):
        """`weights`: a release folder or a Hugging Face repo id (None reads
        $STORM_ST_WEIGHTS, then the published repo). `organ` is required; see storm_st.list_organs()."""
        if organ is None:
            raise ValueError("organ is required; see storm_st.list_organs()")
        if device == "cuda" and not torch.cuda.is_available():
            warnings.warn("CUDA is not available; running on the CPU, which is slow",
                          stacklevel=2)
            device = "cpu"
        model, genes, config = load_model(weights, organ, panel, device)
        weights = resolve(weights)
        if weights and Path(weights).expanduser().is_dir():
            weights = Path(weights).expanduser().resolve()
        return cls(model, genes, config, device, weights)

    @staticmethod
    def _resolution(reader, mpp):
        if mpp is not None:                      # given by the caller: trusted
            mpp = float(mpp)
            if not (np.isfinite(mpp) and mpp > 0):
                raise ValueError(f"mpp must be positive and finite, got {mpp}")
            return mpp
        if reader.mpp is None:
            raise ValueError("the slide carries no resolution metadata; pass mpp= "
                             "(microns per pixel at full resolution)")
        mpp = float(reader.mpp)
        if not (MPP_MIN <= mpp <= MPP_MAX):
            raise ValueError(f"the slide metadata gives an implausible resolution of {mpp:g} "
                             f"um/px (expected {MPP_MIN}-{MPP_MAX}); if you know the true "
                             f"value, pass mpp= (--mpp on the command line)")
        return mpp

    @staticmethod
    def _warn_coords(xy, dimensions, pitch_px):
        w, h = dimensions
        outside = (xy[:, 0] < 0) | (xy[:, 0] > w) | (xy[:, 1] < 0) | (xy[:, 1] > h)
        if outside.mean() > 0.5:
            warnings.warn(f"{outside.mean():.0%} of coords fall outside the slide "
                          f"({w} x {h} px); coords must be full-resolution pixels (x, y)",
                          stacklevel=3)
        if len(xy) >= 2:
            d = NearestNeighbors(n_neighbors=2).fit(xy).kneighbors(xy)[0][:, 1]
            med = float(np.median(d))
            if med > 2 * pitch_px or med < pitch_px / 2:
                warnings.warn(f"median nearest-neighbour distance of coords is {med:.0f} px "
                              f"but the {pitch_px:.0f} px spot pitch is expected; check "
                              f"that coords are full-resolution pixels", stacklevel=3)

    @staticmethod
    def _check_coords(coords):
        try:
            xy = np.asarray(coords, dtype=np.float32)
        except (TypeError, ValueError):
            xy = None
        if xy is None or xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            shape = None if xy is None else xy.shape
            raise ValueError(f"coords must be a finite numeric array of shape (N, 2): "
                             f"spot centres (x, y) in full-resolution pixels; got shape {shape}")
        return xy

    def _spots(self, reader, mpp):
        w, h = reader.dimensions
        thumb = reader.thumbnail(int(np.ceil(max(w, h) * mpp / MASK_MPP)))
        mask_mpp = mpp * w / thumb.shape[1]
        grid = hex_grid(tissue_mask(thumb, mask_mpp), mask_mpp, mpp, pitch_um=self.pitch_um)
        names = [f"r{r}_c{c}" for r, c in zip(grid["row"], grid["col"])]
        return grid["xy"], names, grid

    def predict(self, slide, mpp=None, coords=None, batch_size=256, num_workers=8):
        """Predict expression at virtual spots over the tissue of `slide`.

        mpp: microns per pixel at full resolution, when the file has none.
        coords: (N, 2) spot centres in full-resolution pixels (x, y). Given,
            they replace the virtual grid — use this to predict at measured
            spot positions.
        """
        if coords is not None:
            coords = self._check_coords(coords)
        reader = open_slide(slide)
        try:
            mpp = self._resolution(reader, mpp)
            if coords is None:
                xy, names, grid = self._spots(reader, mpp)
            else:
                xy = coords
                self._warn_coords(xy, reader.dimensions, self.pitch_um / mpp)
                names = [f"spot{i}" for i in range(len(xy))]
                grid = None
        finally:
            reader.close()
        n_min = self.grid_size ** 2
        if len(xy) < n_min:
            if coords is not None:
                raise ValueError(f"coords has {len(xy)} spots, need at least {n_min} "
                                 f"(the {self.grid_size}x{self.grid_size} neighbourhood).")
            raise ValueError(f"{slide}: {len(xy)} spots on tissue, need at least {n_min}. "
                             f"Check the tissue mask and the resolution (mpp={mpp:.4f}).")

        dev = self.device
        feats = encode_slide(self.model, slide, xy, self.fov_um / mpp, dev,
                             batch_size=batch_size, num_workers=num_workers)
        feats = torch.cat([feats, feats.new_zeros(1, feats.shape[1])])       # row -1: padding
        pos = torch.cat([torch.as_tensor(xy, device=dev),
                         torch.full((1, 2), -1.0, device=dev)])
        nb = torch.from_numpy(neighbourhoods(xy, self.pitch_um / mpp, self.grid_size)).to(dev)
        pred = None
        for i in range(0, len(nb), batch_size):
            out = self.model.predict_centre(feats[nb[i:i + batch_size]],
                                            pos[nb[i:i + batch_size]])
            if pred is None:
                pred = np.empty((len(nb), out.shape[1]), dtype=np.float32)
            pred[i:i + len(out)] = out.float().cpu().numpy()

        obs = pd.DataFrame(index=pd.Index(names, name="spot"))
        if grid is not None:
            obs["row"], obs["col"] = grid["row"], grid["col"]
            obs["tissue_frac"] = grid["tissue_frac"]
        adata = ad.AnnData(X=pred, obs=obs,
                           var=pd.DataFrame(index=pd.Index(self.genes, name="gene")))
        adata.obsm["spatial"] = np.asarray(xy, dtype=np.float32)
        adata.uns["storm_st"] = {
            "organ": self.organ, "panel": self.panel, "weights": self.weights,
            "slide": str(slide), "mpp": mpp, "spot_pitch_um": self.pitch_um,
            "version": __version__}
        return adata

    def predict_to_file(self, slide, out_path, **kw) -> Path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        adata = self.predict(slide, **kw)
        tmp = out_path.with_name(out_path.name + ".tmp")
        try:
            adata.write_h5ad(tmp)
            os.replace(tmp, out_path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return out_path
