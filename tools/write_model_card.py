"""Write release/README.md (the Hugging Face model card).

    python tools/write_model_card.py --release release [--license ID] [--code-url URL]

--license is a Hugging Face licence identifier; --code-url is where the
storm_st package can be installed from. While either is missing the card
carries a RELEASE-BLOCKER: line and tools/upload_to_hf.py refuses to upload it.
"""
import argparse
from pathlib import Path

from storm_st.registry import ORGANS

ap = argparse.ArgumentParser()
ap.add_argument("--release", required=True)
ap.add_argument("--license", default=None, help="Hugging Face licence identifier")
ap.add_argument("--repo", default="xiangjx/storm_spot", help="Hugging Face repo id of the release")
ap.add_argument("--code-url", default=None, help="where to get the storm_st package")
a = ap.parse_args()
root = Path(a.release)

lic_line = f"license: {a.license}\n" if a.license else ""
blockers = []
if not a.license:
    blockers.append("RELEASE-BLOCKER: no licence chosen; the model card has no `license:` entry")
if not a.code_url:
    blockers.append("RELEASE-BLOCKER: no code location given; users cannot install `storm_st`")
blocker_text = "".join(f"> **{b}**\n\n" for b in blockers)
code = a.code_url or "<code location>"

card = f"""---
{lic_line}library_name: storm-st
tags: [pathology, spatial-transcriptomics, histology]
---

# STORM-Spot: predicting spot-level spatial transcriptomics from H&E slides

{blocker_text}Give it an H&E whole-slide image and an organ; it returns predicted gene
expression at Visium-style spots (100 µm pitch) over the tissue.

Code, options and full documentation: [{code}]({code})

![The inference pipeline: slide, tissue detection, virtual spots, model, predicted expression](assets/pipeline.png)

## Quick start

```bash
pip install git+{code}
```

```python
from storm_st import STORMPredictor

model = STORMPredictor.from_pretrained(organ="lung")
adata = model.predict("slide.svs")      # AnnData: spots x genes, log1p CPM
```

- **Organs:** {", ".join(ORGANS)}.
- **Gene panels:** `hvg500` (500 genes per organ, the default) or `full`.

Weights download from this repo on first use.

## Example predictions

One TCGA slide per organ: H&E, then three marker genes predicted by the HVG500 model.

![H&E and three predicted marker genes for eleven TCGA cancer types](assets/tcga_marker_grid.png)

## Files

| Path | Content |
|---|---|
| `h0mini.safetensors` | frozen tile encoder, shared by both panels |
| `<panel>/model.safetensors` | one model for all organs |
| `<panel>/genes.json` | gene names per organ, in output order |
| `<panel>/config.json` | model settings |

## Licence

Weights: {(a.license or 'not chosen').upper()}. Code: Apache-2.0.
"""
(root / "README.md").write_text(card)
print("wrote", root / "README.md")
