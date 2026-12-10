import contextlib
import io
import tempfile
from pathlib import Path

import anndata as ad

from _paths import NLST_SVS, RELEASE_TEST
from storm_st.cli import main
from storm_st.registry import ORGANS, PANELS


def _run(argv):
    """Run main(); return (exit code, stdout, stderr)."""
    o, e = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
        try:
            code = main(argv)
        except SystemExit as ex:
            code = ex.code
    return code, o.getvalue(), e.getvalue()


def test_organs_lists_eleven():
    code, out, _ = _run(["organs"])
    assert code == 0
    assert len(ORGANS) == 11
    for name in list(ORGANS) + list(PANELS):
        assert name in out, name


def test_predict_writes_h5ad_skips_and_reports_failures():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        bad = out / "not_a_slide.svs"
        bad.write_bytes(b"junk")
        args = ["predict", str(NLST_SVS), str(bad), "--organ", "lung",
                "--weights", str(RELEASE_TEST), "--out", str(out)]
        code, _, err = _run(args)
        assert code == 1                             # one slide failed
        assert "FAILED" in err and "not_a_slide.svs" in err
        h5 = out / f"{NLST_SVS.stem}.h5ad"
        assert h5.exists()
        a = ad.read_h5ad(h5)
        assert a.n_vars == 500 and a.n_obs > 200 and "spatial" in a.obsm
        first = h5.stat().st_mtime_ns
        code, o, _ = _run(args[:2] + args[3:])       # good slide only: skipped
        assert code == 0 and "skip" in o
        assert h5.stat().st_mtime_ns == first
        code, o, _ = _run(args[:2] + args[3:] + ["--overwrite"])
        assert code == 0 and "done" in o
        assert h5.stat().st_mtime_ns != first        # rewritten


def test_unknown_organ_is_rejected():
    code, _, _ = _run(["predict", "x.svs", "--organ", "skin", "--out", "/tmp/none"])
    assert code == 2


def test_same_stem_inputs_are_rejected_before_loading_a_model():
    from storm_st.predictor import STORMPredictor
    loaded = []
    orig = STORMPredictor.from_pretrained
    STORMPredictor.from_pretrained = lambda *a, **k: loaded.append(1)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for pair in (["a/x.svs", "b/x.svs"], ["x.svs", "x.czi"]):
                code, _, err = _run(["predict", *pair, "--organ", "lung",
                                     "--weights", "none", "--out", tmp])
                assert code == 2, pair
                lines = err.strip().splitlines()
                assert len(lines) == 1 and all(p in lines[0] for p in pair) \
                    and "x.h5ad" in lines[0], err
                assert list(Path(tmp).iterdir()) == []
            assert loaded == []
    finally:
        STORMPredictor.from_pretrained = orig


def test_same_path_twice_is_not_a_collision():
    with tempfile.TemporaryDirectory() as tmp:
        code, _, err = _run(["predict", "a/x.svs", "a/x.svs", "--organ", "lung",
                             "--weights", str(Path(tmp) / "nope"), "--out", tmp])
    assert code == 1 and err.startswith("error:"), err     # got as far as the model load


def test_bad_weights_is_a_one_line_error():
    with tempfile.TemporaryDirectory() as tmp:
        code, _, err = _run(["predict", "x.svs", "--organ", "lung",
                             "--weights", str(Path(tmp) / "nope"), "--out", tmp])
    assert code == 1
    lines = err.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error:"), err
    assert "Traceback" not in err


def test_interrupted_write_leaves_nothing_and_next_run_recovers():
    orig = ad.AnnData.write_h5ad

    def broken(self, filename, *a, **k):
        Path(filename).write_bytes(b"partial")
        raise OSError("disk full")

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        args = ["predict", str(NLST_SVS), "--organ", "lung",
                "--weights", str(RELEASE_TEST), "--out", str(out)]
        ad.AnnData.write_h5ad = broken
        try:
            code, _, err = _run(args)
        finally:
            ad.AnnData.write_h5ad = orig
        assert code == 1 and "FAILED" in err
        assert list(out.iterdir()) == []             # no final file, no temporary file
        code, o, _ = _run(args)                      # not skipped as "exists"
        assert code == 0 and "done" in o
        assert (out / f"{NLST_SVS.stem}.h5ad").exists()
        assert [p.name for p in out.iterdir()] == [f"{NLST_SVS.stem}.h5ad"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
