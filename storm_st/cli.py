"""storm-st: predict spot-level expression from H&E slides."""
import argparse
import sys
import time
from pathlib import Path

from .registry import ORGANS, PANELS


def _parser():
    p = argparse.ArgumentParser(prog="storm-st", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("organs", help="list supported organs and panels")
    r = sub.add_parser("predict", help="slides -> <out>/<slide>.h5ad")
    r.add_argument("slides", nargs="+")
    r.add_argument("--organ", required=True, choices=ORGANS)
    r.add_argument("--panel", default="hvg500", choices=PANELS)
    r.add_argument("--out", required=True, help="output folder")
    r.add_argument("--weights", default=None,
                   help="release folder or Hugging Face repo id (default: $STORM_ST_WEIGHTS, then xiangjx/storm_spot)")
    r.add_argument("--mpp", type=float, default=None,
                   help="microns per pixel, for slides without resolution metadata")
    r.add_argument("--device", default="cuda")
    r.add_argument("--batch-size", type=int, default=256)
    r.add_argument("--num-workers", type=int, default=8)
    r.add_argument("--overwrite", action="store_true")
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "organs":
        print("organs:", ", ".join(ORGANS))
        print("panels:", ", ".join(PANELS))
        return 0

    from .predictor import STORMPredictor
    out = Path(args.out)
    slides = list(dict.fromkeys(args.slides))        # given order, de-duplicated
    by_name = {}
    for s in slides:
        by_name.setdefault(f"{Path(s).stem}.h5ad", []).append(s)
    for name, group in by_name.items():
        if len(group) > 1:
            print(f"error: {' and '.join(group)} would both write {out / name}",
                  file=sys.stderr)
            return 2
    todo = []
    for s in slides:
        if args.overwrite or not (out / f"{Path(s).stem}.h5ad").exists():
            todo.append(s)
        else:
            print(f"skip {s}: output exists (use --overwrite)")
    if not todo:
        return 0
    try:
        model = STORMPredictor.from_pretrained(args.weights, organ=args.organ,
                                               panel=args.panel, device=args.device)
    except Exception as e:
        print(f"error: cannot load model: {type(e).__name__}: {e}".splitlines()[0],
              file=sys.stderr)
        return 1
    failed = []
    for s in todo:
        start = time.time()
        try:
            path = model.predict_to_file(s, out / f"{Path(s).stem}.h5ad", mpp=args.mpp,
                                         batch_size=args.batch_size,
                                         num_workers=args.num_workers)
            print(f"done {s} -> {path} ({time.time() - start:.0f} s)")
        except Exception as e:                       # one bad slide must not stop the rest
            failed.append(s)
            print(f"FAILED {s}: {type(e).__name__}: {e}", file=sys.stderr)
    if failed:
        print(f"{len(failed)} of {len(todo)} slides failed", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
