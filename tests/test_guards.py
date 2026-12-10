"""Input checks that need no GPU and no model weights."""
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

from _paths import NLST_SVS
from storm_st import STORMPredictor
from storm_st.hub import fetch


class _Reader:
    dimensions = (10000, 10000)

    def __init__(self, mpp):
        self.mpp = mpp


def test_implausible_metadata_resolution_is_an_error():
    try:
        STORMPredictor._resolution(_Reader(352.8), None)
    except ValueError as e:
        assert "352.8" in str(e) and "mpp=" in str(e) and "--mpp" in str(e), str(e)
    else:
        raise AssertionError("expected ValueError")


def test_plausible_and_explicit_resolutions():
    assert STORMPredictor._resolution(_Reader(0.25), None) == 0.25
    assert STORMPredictor._resolution(_Reader(352.8), 3.0) == 3.0     # caller is trusted
    assert STORMPredictor._resolution(_Reader(None), 3.0) == 3.0
    for bad in (0, -1.0, float("nan"), float("inf")):
        try:
            STORMPredictor._resolution(_Reader(0.25), bad)
        except ValueError as e:
            assert "positive" in str(e), str(e)
        else:
            raise AssertionError(f"expected ValueError for mpp={bad}")


def test_mistyped_local_weights_path_is_a_file_not_found():
    for bad in ("./no_such_release", "/no/such/release", "~/no_such", "a/b/c"):
        try:
            fetch(bad, "h0mini.safetensors")
        except FileNotFoundError as e:
            assert bad in str(e), str(e)
        else:
            raise AssertionError(f"expected FileNotFoundError for {bad}")
    with tempfile.TemporaryDirectory() as tmp:                  # a real folder, missing file
        try:
            fetch(tmp, "h0mini.safetensors")
        except FileNotFoundError as e:
            assert "missing" in str(e)


def test_home_relative_weights_folder_is_expanded():
    with tempfile.TemporaryDirectory() as home:
        (Path(home) / "rel").mkdir()
        (Path(home) / "rel" / "h0mini.safetensors").write_bytes(b"x")
        old = os.environ.get("HOME")
        os.environ["HOME"] = home
        try:
            assert fetch("~/rel", "h0mini.safetensors") == Path(home) / "rel" / "h0mini.safetensors"
        finally:
            if old is None:
                del os.environ["HOME"]
            else:
                os.environ["HOME"] = old


def test_upload_refuses_a_release_without_a_model_card():
    script = Path(__file__).resolve().parent.parent / "tools" / "upload_to_hf.py"
    with tempfile.TemporaryDirectory() as tmp:               # exits before any network call
        r = subprocess.run([sys.executable, str(script), "--release", tmp, "--repo", "x/y"],
                           capture_output=True, text=True)
    assert r.returncode != 0 and "is missing" in r.stderr, r.stderr


def test_coords_outside_the_slide_warn():
    p = STORMPredictor.__new__(STORMPredictor)
    p.pitch_um, p.grid_size = 100.0, 5
    xy = (np.random.rand(10, 2) * 1000 + 1e7).astype(np.float32)       # far off the slide
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            p.predict(NLST_SVS, coords=xy)
        except ValueError:                       # only 10 spots: stops before the model
            pass
    assert any("outside the slide" in str(x.message) for x in w), [str(x.message) for x in w]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
