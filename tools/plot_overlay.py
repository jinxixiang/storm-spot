"""Draw a prediction's spots on the slide thumbnail, to check the tissue mask
and grid by eye.

    python tools/plot_overlay.py out/slide.h5ad /path/slide.svs overlay.png [--gene EPCAM]
"""
import argparse

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from storm_st.readers import open_slide

ap = argparse.ArgumentParser()
ap.add_argument("h5ad")
ap.add_argument("slide")
ap.add_argument("out")
ap.add_argument("--gene", default=None, help="colour spots by this gene (default: mean expression)")
a = ap.parse_args()

adata = ad.read_h5ad(a.h5ad)
reader = open_slide(a.slide)
thumb = reader.thumbnail(2000)
scale = thumb.shape[1] / reader.dimensions[0]
xy = adata.obsm["spatial"] * scale
values = (np.asarray(adata[:, a.gene].X).ravel() if a.gene
          else np.asarray(adata.X).mean(1))

fig, axes = plt.subplots(1, 2, figsize=(16, 8))
axes[0].imshow(thumb)
axes[0].set_title("slide")
axes[1].imshow(thumb, alpha=0.4)
size = max(1.0, (adata.uns["storm_st"]["spot_pitch_um"] / adata.uns["storm_st"]["mpp"]
                 * scale * 72 / fig.dpi) ** 2 * 0.5)
sc = axes[1].scatter(xy[:, 0], xy[:, 1], c=values, s=size, cmap="viridis", linewidths=0)
axes[1].set_title(f"{adata.n_obs} spots, {a.gene or 'mean expression'}")
fig.colorbar(sc, ax=axes[1], fraction=0.03)
for ax in axes:
    ax.axis("off")
fig.savefig(a.out, dpi=120, bbox_inches="tight")
print("wrote", a.out)
