"""Inference-only STORM spot model: frozen H0-mini, spatial encoder, head.

Same parameter names as finetune_spot's STORMFinetune. The one difference is that tiles are encoded once per slide
(`encode_tiles`) and the spatial encoder runs on those cached features
(`predict_centre`), instead of re-encoding 25 tiles for every spot.
"""
import contextlib
import io

import torch

from .encoder import SCALE_CELL, SCALE_SPOT, STORMEncoder
from .heads import RegHead


class SpotModel(torch.nn.Module):
    def __init__(self, n_genes: int, head_hidden: int = 1024, scale=None):
        super().__init__()
        with contextlib.redirect_stdout(io.StringIO()):      # the copied encoder prints a banner
            self.encoder = STORMEncoder(pretrained=False)
        self.scale_idx = {None: None, "spot": SCALE_SPOT, "cell": SCALE_CELL}[scale]
        self.he_head = RegHead(self.encoder.embed_dim, n_genes, hidden_size=head_hidden)
        self.register_buffer("gene_mu", torch.zeros(n_genes))
        self.register_buffer("gene_sigma", torch.ones(n_genes))

    @torch.no_grad()
    def encode_tiles(self, tiles):
        """(N, 3, 224, 224) H0-mini-normalised tiles -> (N, 768) float32."""
        # Half precision only on CUDA; bfloat16 on CPU misses the parity bar.
        return self.encoder.encode_tiles(tiles[None], amp=tiles.is_cuda)[0].float()

    @torch.no_grad()
    def predict_centre(self, feats, coords):
        """feats (B, S, 768), coords (B, S, 2) with [-1, -1] padding and the
        centre spot at index 0 -> (B, G) log1p CPM for the centre spot."""
        scale_id = None if self.scale_idx is None else torch.full(
            (coords.shape[0],), self.scale_idx, dtype=torch.long, device=coords.device)
        with torch.autocast(device_type=feats.device.type, dtype=torch.float16,
                            enabled=feats.device.type == "cuda"):
            enc = self.encoder(None, None, coords, he_precomputed=feats,
                               scale_id=scale_id)
            z = self.he_head(enc["he_tokens"][:, 0])
        return torch.clamp(z.float() * self.gene_sigma + self.gene_mu, min=0.0)


def load_model(weights, organ: str, panel: str, device="cuda"):
    """-> (model in eval mode on `device`, gene symbols, config dict).

    One unified model per panel serves every organ: a shared encoder and a head
    over the union of the organs' panels, conditioned on an organ embedding.
    For one organ that reduces exactly to a plain SpotModel — the embedding is
    added to the token just before the head's first Linear, so it folds into
    that layer's bias, and the organ's genes are rows of the last Linear.
    """
    import json

    from safetensors.torch import load_file

    from ..hub import fetch
    from ..registry import check

    check(organ, panel)
    cfg = json.loads(fetch(weights, f"{panel}/config.json").read_text())
    genes = json.loads(fetch(weights, f"{panel}/genes.json").read_text())[organ]
    sd = load_file(str(fetch(weights, f"{panel}/model.safetensors")))
    o, n = cfg["organs"].index(organ), len(genes)
    embed = sd.pop("organ_embed.weight")[o]
    index = sd.pop("gene_index")[o, :n]
    if not bool(sd.pop("gene_mask")[o, :n].all()):
        raise RuntimeError(f"{panel}/model.safetensors: the {organ} panel is not {n} genes wide")
    sd["he_head.fc1.bias"] = sd["he_head.fc1.bias"] + sd["he_head.fc1.weight"] @ embed
    sd["he_head.fc2.weight"] = sd["he_head.fc2.weight"][index]
    sd["he_head.fc2.bias"] = sd["he_head.fc2.bias"][index]
    sd["gene_mu"], sd["gene_sigma"] = sd["gene_mu"][o, :n], sd["gene_sigma"][o, :n]

    model = SpotModel(n, head_hidden=cfg["head_hidden"], scale=cfg.get("scale"))
    model.encoder.patch_encoder.load_state_dict(
        load_file(str(fetch(weights, "h0mini.safetensors"))), strict=True)
    info = model.load_state_dict(sd, strict=False)
    missing = [k for k in info.missing_keys if not k.startswith("encoder.patch_encoder.")]
    if missing or info.unexpected_keys:
        raise RuntimeError(f"{panel}/model.safetensors does not match the model: "
                           f"missing {missing[:5]}, unexpected {info.unexpected_keys[:5]}")
    cfg = {k: v for k, v in cfg.items() if k not in ("organs", "eval_pcc_gene")}
    cfg.update(organ=organ, n_genes=n)
    return model.to(device).eval(), genes, cfg
