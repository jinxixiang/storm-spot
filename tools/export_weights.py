"""Unified finetune checkpoints -> release folder (Hugging Face layout).

    python tools/export_weights.py --results ../finetune_spot/results --out release

Per panel, one model for all organs (finetune_spot/unified.py): the EMA weights
without the frozen H0-mini, as safetensors, with each organ's genes and a small
config. H0-mini is written once and every checkpoint is checked against it.
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from storm_st.registry import ORGANS, PANELS, SOURCE_RUN

PATCH = "encoder.patch_encoder."
# Constant lookup tables. timm's ModelEma averages them like weights, which
# truncates the integer gene_index, so they are taken from the raw model.
TABLES = ("gene_index", "gene_mask", "gene_mu", "gene_sigma")


def export_one(run: Path, out: Path, panel: str) -> None:
    ckpts = {int(p.stem.rsplit("-", 1)[-1]): p for p in run.glob("checkpoint-*.pth")
             if p.stem.rsplit("-", 1)[-1].isdigit()}
    if not ckpts:
        raise SystemExit(f"{run} has no checkpoint-<epoch>.pth")
    ck_path = ckpts[max(ckpts)]
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    ema = dict(ck["model_ema"])
    ema.update({k: ck["model"][k] for k in TABLES})

    # The raw copy of the frozen encoder is exact; the EMA copy differs from it
    # only by float rounding.
    h0 = {k[len(PATCH):]: v.contiguous() for k, v in ck["model"].items()
          if k.startswith(PATCH)}
    h0_path = out / "h0mini.safetensors"
    if h0_path.exists():
        ref = load_file(str(h0_path))
        if ref.keys() != h0.keys() or any(not torch.equal(ref[k], h0[k]) for k in ref):
            raise SystemExit(f"{ck_path}: its H0-mini differs from {h0_path}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        save_file(h0, str(h0_path))
    for k, v in ema.items():
        if k.startswith(PATCH) and not torch.allclose(
                v.float(), h0[k[len(PATCH):]].float(), atol=1e-5):
            raise SystemExit(f"{ck_path}: EMA tensor {k} drifted from the frozen encoder")

    run_cfg = vars(ck["args"])
    trained = json.loads((run / "unified_panels.json").read_text())
    name = {v: k for k, v in SOURCE_RUN.items()}        # training cohort -> release organ
    organs = [name[o] for o in trained["organs"]]
    if sorted(organs) != sorted(ORGANS):
        raise SystemExit(f"{run}: trained on {organs}, the release covers {ORGANS}")
    genes = {name[o]: g for o, g in trained["panels"].items()}
    union = sorted(set().union(*genes.values()))
    if ema["he_head.fc2.bias"].numel() != len(union):
        raise SystemExit(f"{run}: head has {ema['he_head.fc2.bias'].numel()} outputs, "
                         f"the panels' union has {len(union)} genes")
    for i, o in enumerate(organs):
        n = len(genes[o])
        if [union[j] for j in ema["gene_index"][i, :n].tolist()] != genes[o] \
                or int(ema["gene_mask"][i].sum()) != n:
            raise SystemExit(f"{run}: gene_index does not spell out the {o} panel")
    metrics = json.loads((run / "metrics.json").read_text())["organs"]

    dst = out / panel
    dst.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in ema.items() if not k.startswith(PATCH)},
              str(dst / "model.safetensors"))
    (dst / "genes.json").write_text(json.dumps(genes))
    (dst / "config.json").write_text(json.dumps({
        "panel": panel, "organs": organs, "n_genes_union": len(union),
        "grid_size": run_cfg["grid_size"], "head_hidden": run_cfg["head_hidden"],
        "scale": run_cfg.get("scale"), "spot_pitch_um": 100.0, "tile_fov_um": 100.0,
        "source_run": run.name, "checkpoint": ck_path.name,
        "eval_pcc_gene": {name[o]: m["pcc_gene"] for o, m in metrics.items()},
    }, indent=2))
    print(f"{panel} <- {ck_path}  ({len(organs)} organs, {len(union)} genes in the union)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="finetune_spot/results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--panels", nargs="+", default=list(PANELS))
    a = ap.parse_args()
    for panel in a.panels:
        export_one(Path(a.results) / f"unified_{panel}", Path(a.out), panel)


if __name__ == "__main__":
    main()
