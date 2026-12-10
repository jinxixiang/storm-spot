# STORM-Spot: predicting spot-level spatial transcriptomics from H&E slides

Give it an H&E whole-slide image and an organ; it returns predicted gene
expression at Visium-style spots (100 µm pitch) over the tissue. Tissue
detection, tiling and inference all happen inside one call.

Preprocessing is built in: tissue is detected on a low-resolution thumbnail, and
glass, very dark regions, small specks and green or blue pen ink are excluded.
Spots are then placed on a hexagonal grid wherever at least half the spot is tissue.

![The inference pipeline: slide, tissue detection, virtual spots, model, predicted expression](assets/pipeline.png)

## Install

```bash
pip install git+https://github.com/jinxixiang/storm-spot
```

To read Zeiss `.czi` slides, install the extra instead:

```bash
pip install "storm-st[czi] @ git+https://github.com/jinxixiang/storm-spot"
```

## Quick start

Python:

```python
from storm_st import STORMPredictor

model = STORMPredictor.from_pretrained(organ="lung")
adata = model.predict("slide.svs")
adata.write_h5ad("slide.h5ad")
```

Command line (writes one `.h5ad` per slide into `out/`):

```bash
storm-st predict slides/*.svs --organ lung --out out/
```

Weights download from [xiangjx/storm_spot](https://huggingface.co/xiangjx/storm_spot)
on first use. While that repo is private, run `hf auth login` first.

## Options

| | Choices | Default |
|---|---|---|
| Organ (`organ=`, `--organ`) | bladder, bowel, breast, dlbcl, gbm, kidney, liver, lung, mesothelioma, ovarian, prostate | required |
| Gene panel (`panel=`, `--panel`) | `hvg500` (500 genes per organ), `full` | `hvg500` |
| Slide format | .svs, .tif, .tiff, .ndpi, .mrxs, .scn, .bif, .czi | |

- **No resolution in the slide file:** pass microns per pixel with `mpp=` / `--mpp`.
- **Own weights location:** pass a local release folder or another Hugging Face
  repo id as the first argument / `--weights`, or set `STORM_ST_WEIGHTS`.
- **Existing outputs** are skipped; add `--overwrite` to redo them.
- **Small `/dev/shm` (containers):** lower `--num-workers`; 0 disables workers.

## Output

An AnnData object with one row per spot:

| Field | Content |
|---|---|
| `X` | predicted expression, log1p CPM |
| `var_names` | gene names |
| `obsm["spatial"]` | spot centres in full-resolution pixels (x, y) |
| `obs` | `row`, `col`, `tissue_frac` |
| `uns["storm_st"]` | organ, panel, weights and resolution used |

Plot one gene over the slide:

```bash
python tools/plot_overlay.py out/slide.h5ad slide.svs overlay.png --gene EPCAM
```

## Example predictions

One TCGA diagnostic slide for each of the 11 organs: H&E, then three marker genes
predicted by the HVG500 model (log1p CPM; each panel is scaled to its own
1st–99th percentile). Predicted markers follow the tissue compartments visible on
H&E: KRT5 vs MYH11 splits tumour from muscle (BLCA), KRT19 vs COL3A1 tumour from
stroma (BRCA), KLK3 vs ACTG2 epithelium from stroma (PRAD), CYP3A4 vs COL1A1
liver parenchyma from fibrous tissue (LIHC) and SFTPC marks aerated lung but not
the tumour (LUAD), while MS4A1 covers the lymphoma (DLBC). The blue pen marks on
the MESO and PRAD slides are excluded and get no prediction.

![H&E and three predicted marker genes for eleven TCGA cancer types](assets/tcga_marker_grid.png)

## Licence

Code: Apache-2.0. Weights: CC-BY-NC-ND-4.0.
