"""STORMEncoder — the shared, task-agnostic encoder.

    H&E tiles  --patch encoder (frozen)--> \
                                            >-- slide encoder --> per-spot tokens
    NOVAE 64-d --st_proj----------------->  /

This module deliberately contains NO heads and NO losses. What the tokens are
used for is task-specific and lives in the stage folders:

    2_pretrain/            FiLM heads -> HVG expression + Virchow2 embedding
    3_finetune_visium/     spot-level expression head
    4_finetune_singlecell/ single-cell ST heads

Everything downstream therefore shares one encoder definition and one set of
pretrained weights, and a change here reaches every stage.

OUTPUT CONTRACT. Tokens come back on the CALLER'S spot axis, shape (B, S, D)
with a validity mask (B, S), where S is the number of spots supplied. This is
not free: the slide encoder projects spots onto a dense grid and reads it out
row-major, so internally token k is not spot k. `grid.preprocess_features`
carries the permutation out as an index map and `_scatter_to_spot_order` undoes
it here, once, so no head or engine can pair a prediction with the wrong spot.
"""
import contextlib

import torch
from einops import rearrange

from .configs import VisionConfig
from .patch_encoders.h0mini import create_h0mini, h0mini_norm_stats
from .slide_encoder import build_vision_tower


# Scale tags. These index a learned embedding that travels in checkpoints, so
# the values must never be reordered.
SCALE_SPOT = 0      # ~100 um spot / pseudo-spot neighbourhoods
SCALE_CELL = 1      # ~30 um cell-centroid neighbourhoods


class STORMEncoder(torch.nn.Module):
    """ H0-mini + slide encoder over a spot neighbourhood.

    H0-mini is the only supported tile encoder. v1 carried a CONCH branch too,
    but the two need different input resolutions and normalisation stats, and
    keeping both alive is how v1 ended up normalising CONCH tiles with ImageNet
    statistics. If another encoder is ever added, give it its own module under
    `patch_encoders/` and make the normalisation travel with it — see
    `h0mini_norm_stats`.

    INITIALISATION. The slide (spatial) encoder is never initialised from a
    foundation model: it starts from random init, or from a STORM checkpoint.
    H0-mini is the only foundation weight, and it is needed just to start
    pretraining. A STORM checkpoint contains the whole encoder — the frozen
    patch encoder included, since it is a submodule and stays in `state_dict`
    (measured: patch encoder 343 MB, slide encoder 307 MB of a 1.36 GB
    checkpoint). So resuming, and every downstream stage, builds with
    `pretrained=False` and loads one STORM checkpoint instead, and nothing after
    step one depends on the H0-mini files existing at all.

    Args:
        novae_dim: width of the precomputed ST embedding (NOVAE = 64).
        freeze_patch_encoder: the tile encoder is frozen by default; STORM
            trains the slide encoder and whatever heads a stage attaches. Set
            False to finetune it end to end (see set_patch_encoder_trainable --
            it also governs no_grad and eval(), which requires_grad alone does
            not).
        train_patch_layers: unfreeze only the last N blocks of H0-mini instead
            of all 12. Implies freeze_patch_encoder=False. See
            set_patch_encoder_trainable for why partial is the safer default
            once you unfreeze anything at all.
        pretrained: load H0-mini weights into the patch encoder (the slide
            encoder stays at random init either way). Set False when a STORM
            checkpoint will supply the weights.
        h0mini_path: where the H0-mini weights live. Passed in rather than
            defaulted, so the package holds no machine-specific paths.
    """

    def __init__(self, novae_dim=64, freeze_patch_encoder=True,
                 pretrained=True, h0mini_path=None,
                 train_patch_layers=None):
        super().__init__()
        self.encoder = build_vision_tower(VisionConfig())  # random init
        self.patch_encoder, self.eval_transforms = create_h0mini(
            weights=h0mini_path, pretrained=pretrained)

        if train_patch_layers is not None:
            self.set_patch_encoder_trainable(True, last_n=train_patch_layers)
        else:
            self.set_patch_encoder_trainable(not freeze_patch_encoder)

        # Read the width off the model rather than asserting 768, so a config
        # change cannot silently disagree with the head input dims.
        self.embed_dim = int(self.patch_encoder.num_features)
        self.novae_dim = novae_dim
        # Modality tags, so the shared attention can tell H&E tokens from ST ones.
        self.he_embedding = torch.nn.Parameter(torch.randn(self.embed_dim))
        self.st_embedding = torch.nn.Parameter(torch.randn(self.embed_dim))
        self.st_proj = torch.nn.Linear(novae_dim, self.embed_dim)

        # Scale tag, added to tokens exactly as the modality tags are. The
        # encoder is otherwise scale-BLIND: grid_layout normalises its binning
        # tolerance by the empirical nearest-neighbour distance and hands the
        # transformer integer grid indices, so a 30 um cell neighbourhood and a
        # 100 um spot neighbourhood are identical inputs. dataset_id does not
        # help -- it never reaches the encoder, only the FiLM heads.
        #
        # Zero-init, so a caller that passes no scale_id is bit-identical to the
        # pre-change model and every existing checkpoint still loads.
        self.scale_embedding = torch.nn.Parameter(
            torch.zeros(2, self.embed_dim))

        # e_[M]: the token a masked spot presents to the encoder. ONE embedding
        # for both modalities, as the pretraining objective writes it — the
        # modality tag is added on top (see forward), so an H&E mask token and
        # an ST mask token at the same spot are still distinguishable to the
        # shared attention. Zero-init: an untouched run must behave exactly as
        # if masking did not exist.
        #
        # It lives here rather than in 2_pretrain_mae because it is part of how
        # tokens ENTER the encoder, it must be identical wherever masking is
        # used, and it has to travel in the checkpoint next to he_embedding and
        # st_embedding, which are the same kind of thing. Stages that never mask
        # simply never read it.
        self.mask_embed = torch.nn.Parameter(torch.zeros(self.embed_dim))

    # ---------------------------------------------------------------- utils
    def no_weight_decay(self):
        no_decay = {"pos_embed", "cls_token"}
        no_decay.update({k for k in self.encoder.state_dict() if k.endswith(".bias")})
        return no_decay

    def get_num_layers_slide(self):
        return len(self.encoder.blocks.modules_list)

    def get_num_layers_patch(self):
        return len(self.patch_encoder.blocks)

    @staticmethod
    def norm_stats():
        """(mean, std) the tiles must be normalised with. Dataloaders should
        take these from here rather than repeating the numbers."""
        return h0mini_norm_stats()

    @staticmethod
    def _scatter_to_spot_order(tokens, token_index, valid, n_spots):
        """(B, T, D) grid-order tokens -> (B, n_spots, D) caller-order tokens."""
        B, _, D = tokens.shape
        out = tokens.new_zeros((B, n_spots, D))
        out_valid = torch.zeros((B, n_spots), dtype=torch.bool, device=tokens.device)
        b_idx = torch.arange(B, device=tokens.device)[:, None].expand_as(token_index)
        bi, si = b_idx[valid], token_index[valid]
        out[bi, si] = tokens[valid]
        out_valid[bi, si] = True
        return out, out_valid

    def set_patch_encoder_trainable(self, trainable: bool, last_n: int | None = None):
        """Freeze or unfreeze the tile encoder, including its forward behaviour.

        Both halves matter. Flipping `requires_grad` alone is not enough: while
        frozen, `encode_tiles` also runs under `no_grad` and in `eval()`, so a
        caller that only set the flag would still get no gradient. Call this
        rather than touching `requires_grad` directly.

        `last_n` unfreezes only the final N blocks plus the encoder's output
        norm; None means all of them. PREFER A SMALL N. H0-mini is a pathology
        foundation model trained on far more tissue than this corpus, and the
        expression targets here are noisy and panel-dependent, so full
        finetuning is a real catastrophic-forgetting risk — the tile features
        every downstream stage depends on can degrade while the pretraining
        loss still falls, and nothing in the training curves shows it.

        Two things bound that risk, and they are complementary:
          * this, which limits WHICH weights can move — the lower blocks that
            carry the general-purpose features stay bit-identical;
          * `storm.engine.layer_decay`, which limits HOW FAR they move — the
            top H0-mini block sits at `layer_decay ** 8` (0.058 at 0.7, ~17x
            below the head), so even the unfrozen blocks barely drift.

        It also costs less than full finetuning. The forward is unchanged — every
        tile runs all 12 blocks either way — but blocks below the cut have
        `requires_grad=False` on a graph-free input, so autograd builds nothing
        for them: activation memory and backward compute scale with `last_n`,
        not with 12. Against a FROZEN encoder it is still pure added cost, since
        that path runs under `no_grad` entirely.
        """
        n_blocks = len(self.patch_encoder.blocks)
        if last_n is not None and not trainable:
            raise ValueError(
                "last_n is meaningless with trainable=False — say "
                "set_patch_encoder_trainable(False) to freeze everything")
        if last_n is None:
            last_n = n_blocks if trainable else 0
        if not 0 <= last_n <= n_blocks:
            raise ValueError(
                f"last_n={last_n} outside 0..{n_blocks} (H0-mini's block count)")
        trainable = trainable and last_n > 0
        # last_n == n_blocks is "all of it", which includes the stem
        # (patch_embed, cls/reg tokens, pos_embed) — those sit outside `blocks`.
        full = trainable and last_n == n_blocks

        for p in self.patch_encoder.parameters():
            p.requires_grad = full
        if trainable and not full:
            tail = list(self.patch_encoder.blocks[n_blocks - last_n:])
            tail.append(self.patch_encoder.norm)   # the output norm rides along
            for m in tail:
                for p in m.parameters():
                    p.requires_grad = True

        self.freeze_patch_encoder = not trainable
        self.n_patch_layers_trainable = last_n if trainable else 0

    def encode_tiles(self, he_input, amp=True):
        """Patch encoder over (B, S, 3, H, W) tiles -> (B, S, 768).

        Frozen: runs in eval() under no_grad, so its norm/dropout do not follow
        the parent's training flag and it builds no graph.
        Trainable: follows the parent's train/eval mode and keeps the graph, so
        gradient reaches the tile encoder. Note this backprops through
        batch*grid_size^2 tile forwards (200 ViT-B passes at bs 8, grid 5), which
        is the dominant memory cost of the whole model — expect to cut the batch
        size when enabling it.

        `amp=False` runs the tile encoder in full precision. It exists because
        this autocast is opened HERE, not by the caller, so a caller that
        disables autocast around the model (a `--no_amp` debug run) would
        otherwise still get an fp16 patch encoder and a flag that lies. Default
        True, so nothing that does not ask changes behaviour.
        """
        frozen = self.freeze_patch_encoder
        if frozen:
            self.patch_encoder.eval()
        # fp16 autocast overflows to NaN on CPU (all 768 dims). CUDA gets fp16;
        # CPU gets bfloat16, which keeps fp32's exponent range.
        dev = he_input.device.type
        amp_dtype = torch.float16 if dev == "cuda" else torch.bfloat16
        grad_ctx = torch.no_grad() if frozen else contextlib.nullcontext()
        with torch.autocast(device_type=dev, dtype=amp_dtype, enabled=amp), grad_ctx:
            stack = rearrange(he_input, 'b g c w h -> (b g) c h w')
            feats = torch.cat([self.patch_encoder(chunk)
                               for chunk in torch.split(stack, 1024)])
        return rearrange(feats, '(b s) d -> b s d', b=he_input.shape[0])

    def _encode_visible_tiles(self, he_input, he_masked, valid, amp=True):
        """(B, V, 3, H, W) visible tiles -> (B, S, D), zeros where not visible.

        `he_input[b, :n]` holds the tiles of item b's n visible spots in
        ASCENDING SPOT ORDER, where n = (valid & ~he_masked)[b].sum(). Rows
        beyond n are padding and are never read, which is what lets the caller
        use a fixed V and still collate short neighbourhoods.

        The ordering is a contract, not a convention. `visible.nonzero()` walks
        (b, s) row-major, so slot j pairs with the j-th smallest visible spot
        index. A caller that emitted tiles distance-ordered instead would land
        every tile on the wrong spot with correct shapes throughout, and the
        loss would still fall — the same class of defect as the grid
        reordering this module already guards against.

        PADDING ROWS ARE DROPPED BEFORE THE PATCH ENCODER, not after. Both
        orders give the same numbers — the padded features were always
        discarded — but V is an upper bound the caller must size for its
        worst case, while the mean fill can be far lower. Under a Dirichlet
        mask split V is twice the mean, so encoding the buffer would double
        the H0-mini forwards, which are the dominant cost of the step.
        """
        visible = valid & ~he_masked                       # (B, S)
        n_vis = visible.sum(1)                             # (B,)
        V = he_input.shape[1]
        if int(n_vis.max()) > V:
            raise ValueError(
                f"he_input carries {V} tiles per item but up to "
                f"{int(n_vis.max())} spots are visible — he_input and "
                f"he_masked disagree")
        take = (torch.arange(V, device=he_input.device)[None, :]
                < n_vis[:, None])                          # (B, V)
        out_shape = (he_masked.shape[0], he_masked.shape[1], self.embed_dim)
        if int(n_vis.sum()) == 0:
            # Every spot masked in every item. Legal under a Dirichlet split,
            # and the patch encoder is not defined on an empty batch.
            #
            # fp32 here where the other path returns the autocast dtype. It
            # does not matter and must not be "fixed" into an fp16 constant:
            # the caller casts immediately, and every position in this path is
            # masked, so mask_embed overwrites all of it.
            #
            # Under DDP with a trainable patch encoder this rank contributes no
            # patch-encoder gradient. find_unused_parameters=True keeps that
            # from hanging. Reaching it needs every item in the batch to draw
            # the empty corner — 0.05**batch_size, so only at batch_size 1.
            return he_input.new_zeros(out_shape)
        # (N, 3, H, W) real tiles, walked (b, v) row-major -- the same order
        # `out[visible]` writes in, which is what preserves the pairing above.
        flat = he_input[take]
        feats = self.encode_tiles(flat[None], amp=amp)[0]  # (N, D)
        out = feats.new_zeros(out_shape)
        out[visible] = feats
        return out

    # -------------------------------------------------------------- forward
    def forward(self, he_input, st_input, coords, amp=True,
                he_masked=None, st_masked=None, he_precomputed=None,
                scale_id=None):
        """
        he_input (B, S, 3, H, W) tiles, or None
        st_input (B, S, novae_dim) NOVAE embeddings, or None
        coords   (B, S, 2) spot coordinates; [-1, -1] marks padding
        amp      False to run the tile encoder in fp32; see `encode_tiles`
        he_masked (B, S) bool, or None. True marks a spot whose H&E token is
                 replaced by `mask_embed`. When given, `he_input` holds ONLY
                 the visible tiles, shape (B, V, 3, H, W), ascending spot
                 order — see `_encode_visible_tiles`.
        st_masked (B, S) bool, or None. Same, but `st_input` stays full length
                 (B, S, novae_dim): 64 floats are free, so there is nothing to
                 save by compacting them.
        he_precomputed (B, S, D) already-encoded H&E tokens, or None. When
                 given, `he_input` must be None and the patch encoder is not
                 run — this is the embedding-cache path
                 (4_finetune_sc/1_storm/precompute_embeddings.py). Only legal
                 with a FROZEN patch encoder, since there is no graph to
                 backprop into. Mutually exclusive with `he_masked`, which
                 compacts `he_input` to visible tiles only.
        scale_id (B,) long, or None. Indexes `scale_embedding`; None means
                 all-spot, which reproduces the pre-change forward exactly.

        Both default to None, which reproduces the unmasked forward exactly.

        Returns a dict with `he_tokens`/`st_tokens` (B, S, 768) and
        `he_valid`/`st_valid` (B, S), all on the caller's spot axis. An absent
        modality yields None for its pair.
        """
        dtype = next(self.parameters()).dtype
        he_present = he_input is not None or he_precomputed is not None
        st_present = st_input is not None
        if not (he_present or st_present):
            raise ValueError("at least one of he_input or st_input must be provided")

        coords = coords.to(dtype=dtype)
        n_spots = coords.shape[1]

        # Resolved once and reused for both modalities: the tag marks the SPOT
        # NEIGHBOURHOOD's scale, not the modality, so H&E and ST tokens at one
        # spot must carry the same value.
        scale_tag = None
        if scale_id is not None:
            scale_tag = self.scale_embedding[scale_id][:, None, :].to(dtype)

        valid = ~torch.all(coords == -1, dim=-1)          # (B, S)

        he_embed = st_embed = None
        if he_present:
            if he_precomputed is not None:
                if he_input is not None:
                    raise ValueError(
                        "pass he_input or he_precomputed, not both")
                if he_masked is not None:
                    raise ValueError(
                        "he_precomputed does not support he_masked: masking "
                        "compacts he_input to visible tiles, and a cache is "
                        "already dense over spots")
                if not self.freeze_patch_encoder:
                    raise ValueError(
                        "he_precomputed requires a frozen patch encoder — "
                        "there is no graph to backprop into a cached tensor")
                he_embed = he_precomputed.to(dtype=dtype)
            elif he_masked is None:
                he_embed = self.encode_tiles(he_input, amp=amp).to(dtype=dtype)
            else:
                he_embed = self._encode_visible_tiles(
                    he_input, he_masked, valid, amp=amp).to(dtype=dtype)
                he_embed = torch.where(he_masked[..., None],
                                       self.mask_embed.to(dtype), he_embed)
            # The modality tag is added AFTER the substitution, so a masked
            # token is e_[M] + tag. Without this the H&E and ST mask tokens at
            # one spot are identical vectors and the shared attention cannot
            # tell them apart; the expert FFN would still route correctly on
            # split_position, so the bug would leave no trace.
            he_embed = he_embed + self.he_embedding[None, None, :]
            if scale_tag is not None:
                he_embed = he_embed + scale_tag
        if st_present:
            st_embed = self.st_proj(st_input.to(dtype=dtype))
            if st_masked is not None:
                st_embed = torch.where(st_masked[..., None],
                                       self.mask_embed.to(dtype), st_embed)
            st_embed = st_embed + self.st_embedding[None, None, :]
            if scale_tag is not None:
                st_embed = st_embed + scale_tag

        mm = torch.cat([e for e in (he_embed, st_embed) if e is not None], dim=1)
        split_position = he_embed.shape[1] if he_present else 0

        tokens, mask_pad, token_index = self.encoder(
            mm, coords, split_position=split_position,
            return_all_tokens=True, no_proj=True)

        if he_present and st_present:
            n_tok = tokens.shape[1] // 2
            x_he, x_st = torch.split(tokens, n_tok, dim=1)
            m_he, m_st = torch.split(mask_pad, n_tok, dim=1)
            i_he, i_st = torch.split(token_index, n_tok, dim=1)
        elif he_present:
            x_he, m_he, i_he = tokens, mask_pad, token_index
            x_st = m_st = i_st = None
        else:
            x_st, m_st, i_st = tokens, mask_pad, token_index
            x_he = m_he = i_he = None

        out = {"he_tokens": None, "st_tokens": None,
               "he_valid": None, "st_valid": None}
        if he_present:
            out["he_tokens"], out["he_valid"] = self._scatter_to_spot_order(
                x_he, i_he, m_he, n_spots)
        if st_present:
            out["st_tokens"], out["st_valid"] = self._scatter_to_spot_order(
                x_st, i_st, m_st, n_spots)
        return out
