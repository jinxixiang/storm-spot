import torch

from storm_st.model import SpotModel


def _hex_neighbourhood(n=25, pitch=200.0):
    pts = [(c * pitch + (r % 2) * pitch / 2, r * pitch * 0.866)
           for r in range(-3, 4) for c in range(-3, 4)]
    pts.sort(key=lambda p: p[0] ** 2 + p[1] ** 2)
    return torch.tensor(pts[:n]) + 5000.0


def test_predict_centre_shape_and_range():
    torch.manual_seed(0)
    model = SpotModel(n_genes=7).eval()
    coords = _hex_neighbourhood()[None].repeat(2, 1, 1)
    coords[1, 20:] = -1.0                              # a short neighbourhood
    feats = torch.randn(2, 25, 768)
    out = model.predict_centre(feats, coords)
    assert out.shape == (2, 7) and out.dtype == torch.float32
    assert torch.isfinite(out).all() and (out >= 0).all()


def test_state_dict_keys_match_the_finetune_checkpoints():
    keys = set(SpotModel(n_genes=7).state_dict())
    assert {"gene_mu", "gene_sigma", "he_head.fc2.weight",
            "encoder.he_embedding"} <= keys
    assert any(k.startswith("encoder.patch_encoder.") for k in keys)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
