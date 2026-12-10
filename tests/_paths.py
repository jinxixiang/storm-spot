"""Absolute paths to data the tests read. Nothing here is written to."""
from pathlib import Path

REPRO = Path("/mnt/radonc-li01/private/xiangjx/code/STORM/github/reproduce")
RESULTS = REPRO / "finetune_spot" / "results"
PACK_HVG = REPRO / "data" / "finetune_visium_hvg500" / "slides"
RELEASE_TEST = REPRO / "inference_spot" / "release"         # the exported release folder
SLIDES = Path("/mnt/radonc-li01/private/xiangjx/code/STORM/data/data")
NLST_SVS = SLIDES / "NLST" / "10024.svs"
SURGEN_CZI = SLIDES / "SURGEN" / "SR386_WSIs" / "SR386_40X_HE_T015_01.czi"
HEST_LIVER_WSI = Path("/mnt/radonc-li02/public/HEST_10_31/wsis/NCBI829.tif")
