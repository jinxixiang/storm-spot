"""The organs and panels the release covers, and where each was trained."""

ORGANS = ["bladder", "bowel", "breast", "dlbcl", "gbm", "kidney", "liver",
          "lung", "mesothelioma", "ovarian", "prostate"]
PANELS = ("hvg500", "full")

# Organ -> folder prefix under finetune_spot/results/. Lung and breast each have
# two trained cohorts; the release uses the newer ones.
SOURCE_RUN = {o: o for o in ORGANS}
SOURCE_RUN["lung"] = "lung_steiner"
SOURCE_RUN["breast"] = "breast_coutant"


def check(organ: str, panel: str) -> None:
    if organ not in ORGANS:
        raise ValueError(f"unknown organ {organ!r}; choose from: {', '.join(ORGANS)}")
    if panel not in PANELS:
        raise ValueError(f"unknown panel {panel!r}; choose from: {', '.join(PANELS)}")
