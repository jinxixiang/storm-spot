"""H0-mini tile encoder — self-contained.

This module reads no sibling files and hardcodes no absolute paths, so the
project can be moved or shared without breaking. Everything except the 343 MB of
weights is inlined below, taken from the model card's `config.json`.

The weights are needed **only to bootstrap pretraining**. Once STORM has been
pretrained, its checkpoint contains the patch encoder (it is a submodule, frozen
but still in `state_dict`), so resuming and all downstream stages build the
architecture with `pretrained=False` and let the STORM checkpoint fill it in.
Nothing after step one needs this file to exist.

Weight resolution when `pretrained=True`:

    1. `weights=` argument — a file or a directory (this is what pretraining passes)
    2. `$H0MINI_DIR`
    3. Hugging Face hub: `bioptimus/H0-mini`

The hub repo is gated — accept the terms once at
https://huggingface.co/bioptimus/H0-mini and log in with `huggingface-cli login`.
The token lands in ~/.cache/huggingface, never in this repo. Compute nodes here
have no outbound network, so in practice 1 or 2 must resolve.

Ref: https://huggingface.co/bioptimus/H0-mini
"""
import os
from pathlib import Path

import timm
import torch
from torchvision import transforms

H0MINI_REPO = "bioptimus/H0-mini"

# --------------------------------------------------------------------------- #
# Inlined from the model card's config.json.
#
# NOTE: config.json's `model_args` also carries `global_pool: ""` and
# `dynamic_img_size: true`. They are deliberately NOT applied — `global_pool=""`
# makes timm return unpooled tokens (B, N, 768) instead of the (B, 768) CLS
# vector STORM's slide encoder consumes. Only the arguments below are needed for
# the checkpoint to load with strict=True.
# --------------------------------------------------------------------------- #
ARCHITECTURE = "vit_base_patch14_reg4_dinov2"
IMG_SIZE = 224
MLP_RATIO = 5.33334           # not the ViT default 4.0 — a wrong value here
                              # changes the FFN shapes and the load fails
NUM_FEATURES = 768
MEAN = (0.707223, 0.578729, 0.703617)
STD = (0.211883, 0.230117, 0.177517)

# safetensors first: no pickle.
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def h0mini_norm_stats() -> tuple[tuple, tuple]:
    """(mean, std) the tiles must be normalised with.

    Dataloaders take these from here rather than repeating the numbers: v1 kept
    its own copy and drifted (ImageNet stats with CONCH), which is silent
    because the tiles still look like tiles and only the features are wrong.
    """
    return MEAN, STD


def build_h0mini_architecture():
    """The model with random weights. No files touched.

    `dynamic_img_size=True` is H0-mini's own `config.json` setting and lets the
    encoder accept inputs other than 224 px by interpolating `pos_embed` per
    forward. The single-cell stage needs it: its tiles are 96 px on disk, so
    feeding them at 98 px (14x7 = 49 patch tokens) puts the encoder at
    0.3125 um/px instead of the 0.134 it sees when they are upsampled to 224 —
    1.6x off its native scale rather than 3.7x.

    NOTE `img_size` STAYS 224 and is not a function of the input. timm sizes
    `pos_embed` from `img_size`, so building at 98 would allocate 49 position
    tokens and the checkpoint's 256 could not load:
        size mismatch for pos_embed: [1, 256, 768] vs [1, 49, 768]
    Keeping 224 preserves the checkpoint's own `pos_embed`; the flag then
    interpolates it down at forward time.

    Enabled unconditionally rather than behind a parameter because it is a
    verified no-op at 224 px: output is bit-identical to the model built without
    it (max|diff| = 0.0), so every existing caller and every embedding cache
    built before this change remains valid. `tests/test_h0mini_dynamic.py` pins
    that.
    """
    return timm.create_model(
        ARCHITECTURE,
        pretrained=False,
        img_size=IMG_SIZE,
        dynamic_img_size=True,
        num_classes=0,
        mlp_ratio=MLP_RATIO,
        mlp_layer=timm.layers.SwiGLUPacked,
        act_layer=torch.nn.SiLU,
    )


def h0mini_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.CenterCrop((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def _load_state_dict(path: str) -> dict:
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(str(path))
    return torch.load(path, map_location="cpu")


def _resolve_weights(weights: str | None = None) -> str:
    cand = weights or os.environ.get("H0MINI_DIR")
    if cand:
        p = Path(cand)
        if p.is_file():
            return str(p)
        if p.is_dir():
            for fname in _WEIGHT_FILES:
                if (p / fname).exists():
                    return str(p / fname)
            raise FileNotFoundError(f"{p} holds none of {_WEIGHT_FILES}")
        raise FileNotFoundError(f"H0-mini weights path does not exist: {p}")

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:                                # pragma: no cover
        raise ImportError(
            "huggingface_hub is needed to fetch H0-mini; pass weights=/path "
            "or set $H0MINI_DIR") from e

    last = None
    for fname in _WEIGHT_FILES:
        try:
            return hf_hub_download(H0MINI_REPO, fname)
        except Exception as e:
            last = e
    # Distinguish the two very different causes: the hub's own message conflates
    # them, which sent us looking at gating when the node simply had no network.
    msg = str(last).lower()
    reason = ("this node appears to have no network access"
              if "connection" in msg or "cannot find the requested files" in msg
              else f"the repo is gated — accept the terms at "
                   f"https://huggingface.co/{H0MINI_REPO} and run `huggingface-cli login`")
    raise RuntimeError(
        f"could not obtain H0-mini weights from {H0MINI_REPO}: {reason}. "
        f"Pass weights=/path/to/H0-mini or set $H0MINI_DIR. Last error: {last}")


def create_h0mini(weights: str | None = None, pretrained: bool = True,
                  verbose: bool = True):
    """Returns (model, eval_transform). The model maps (B, 3, 224, 224) -> (B, 768).

    pretrained=False builds the architecture only and touches no weight file —
    used when a full STORM checkpoint is about to overwrite it anyway.
    """
    model = build_h0mini_architecture()

    if pretrained:
        path = _resolve_weights(weights)
        # strict=True on purpose: a silent partial load here would leave a
        # randomly initialised tile encoder, invisible downstream.
        model.load_state_dict(_load_state_dict(path), strict=True)
        if verbose:
            print(f"H0-mini loaded from {path}")
    elif verbose:
        print("H0-mini architecture only (weights come from the STORM checkpoint)")

    if int(model.num_features) != NUM_FEATURES:
        raise RuntimeError(
            f"H0-mini produced num_features={model.num_features}, expected "
            f"{NUM_FEATURES}; the slide encoder and heads assume the latter")

    return model, h0mini_transform()


if __name__ == "__main__":
    m, t = create_h0mini()
    m.eval()
    with torch.no_grad():
        out = m(torch.rand(2, 3, IMG_SIZE, IMG_SIZE))
    print("forward ->", tuple(out.shape))
    print("norm stats:", h0mini_norm_stats())
