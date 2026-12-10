'''
    Adapted from https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/transformer.py
                 https://github.com/bytedance/ibot/blob/main/models/vision_transformer.py 
                 https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/vision_transformer.py
'''
import math
from functools import partial
from typing import Callable
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from timm.layers import DropPath, Mlp, trunc_normal_
from timm.models._manipulate import checkpoint_seq, named_apply
from timm.models.vision_transformer import get_init_weights_vit
from einops import repeat, rearrange
from .configs import VisionConfig
from .grid import preprocess_features
import matplotlib.pyplot as plt




class Attention(nn.Module):
    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            qk_norm=False,
            attn_drop=0.,
            proj_drop=0.,
            norm_layer=nn.LayerNorm,
            pos_encode: str = None,
    ):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.pos_encode = pos_encode

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.attn_drop_prob = attn_drop

    def forward(self, x, attn_bias, bg_mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        
        if self.pos_encode == 'alibi':
            if bg_mask is not None and B > 1:
                bg_mask = bg_mask.view(B, -1)
                # bg_mask = torch.cat((torch.ones((B, 1), dtype=bg_mask.dtype, device=bg_mask.device), bg_mask), dim=-1)
                attn_mask = bg_mask.unsqueeze(2) * bg_mask.unsqueeze(1)
                # add entries on the diagonal to avoid entire rows being False                
                diag_mask = torch.eye(attn_mask.size(1), device=attn_mask.device, dtype=torch.bool).unsqueeze(0)
                attn_mask = torch.logical_or(attn_mask, diag_mask)
                attn_mask = (1 - attn_mask.float()) * torch.finfo(q.dtype).min
                attn_mask = repeat(attn_mask, 'b i j -> b h i j', h=self.num_heads)
                attn_mask = attn_mask + attn_bias
                attn_mask_c = torch.clamp(attn_mask, min=torch.finfo(q.dtype).min)  # to avoid overflow of dtype
                x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask_c, dropout_p=self.attn_drop_prob)
            else:
                x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=self.attn_drop_prob)
        elif self.pos_encode in ['none', 'abs']:
            if bg_mask is not None and B > 1:
                bg_mask = bg_mask.view(B, -1)
                bg_mask = torch.cat((torch.ones((B, 1), dtype=bg_mask.dtype, device=bg_mask.device), bg_mask), dim=-1)
                # add entries on the diagonal to avoid entire rows being False                
                attn_mask = bg_mask.unsqueeze(2) * bg_mask.unsqueeze(1)
                diag_mask = torch.eye(attn_mask.size(1), device=attn_mask.device, dtype=torch.bool).unsqueeze(0)
                attn_mask = torch.logical_or(attn_mask, diag_mask)
                attn_mask = (1 - attn_mask.float()) * torch.finfo(q.dtype).min
                x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask.unsqueeze(1), dropout_p=self.attn_drop_prob)
            else:
                x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop_prob)
        else:
            raise ValueError(f'pos_encode {self.pos_encode} not supported')

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class Block(nn.Module):
    def __init__(
            self,
            dim,
            num_heads,
            mlp_ratio=4.,
            qkv_bias=False,
            qk_norm=False,
            proj_drop=0.,
            attn_drop=0.,
            init_values=None,
            drop_path=0.,
            act_layer=nn.GELU,
            norm_layer=nn.LayerNorm,
            mlp_layer=Mlp,
            pos_encode=None,
    ):
        super().__init__()
        self.dim = dim
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
            pos_encode=pos_encode,
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        # ---- H&E expert ---- #
        self.norm2_he = norm_layer(dim)
        self.mlp_he = mlp_layer(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=proj_drop,
        )
        self.ls2_he = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2_he = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        # ---- ST expert: same shape, separate weights ---- #
        self.norm2_st = norm_layer(dim)
        self.mlp_st = mlp_layer(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=proj_drop,
        )
        self.ls2_st = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2_st = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x, split_position, attn_bias, bg_mask=None):
        
        # ------------ Shared attention ------------ #
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_bias=attn_bias, bg_mask=bg_mask)))
        
        # ---- Modality-expert FFN: exactly ONE runs per token ---- #
        if split_position == x.size(1):    # H&E only
            x = x + self.drop_path2_he(self.ls2_he(self.mlp_he(self.norm2_he(x))))
        elif split_position == 0:   # ST only
            x = x + self.drop_path2_st(self.ls2_st(self.mlp_st(self.norm2_st(x))))
        else:                       # H&E + ST
            x1, x2 = torch.split(x, split_position, dim=1)
            y1 = x1 + self.drop_path2_he(self.ls2_he(self.mlp_he(self.norm2_he(x1))))
            y2 = x2 + self.drop_path2_st(self.ls2_st(self.mlp_st(self.norm2_st(x2))))
            x = torch.cat([y1, y2], dim=1)
        return x

class CustomSequential(nn.Module):
    def __init__(self, *modules):
        super(CustomSequential, self).__init__()
        self.modules_list = nn.ModuleList(modules)

    def forward(self, x, split_position, attn_bias, bg_mask=None):
        for i, module in enumerate(self.modules_list):
            x = module(x, split_position, attn_bias, bg_mask)
        return x

class AttentionalPooler(nn.Module):
    def __init__(
            self,
            d_model: int,
            context_dim: int,
            n_head: int = 8,
            n_queries: int = 256,
            norm_layer: Callable = nn.LayerNorm
    ):
        super().__init__()
        self.query = nn.Parameter(torch.randn(n_queries, d_model))
        self.attn = nn.MultiheadAttention(d_model, n_head, kdim=context_dim, vdim=context_dim)
        self.ln_q = norm_layer(d_model)
        self.ln_k = norm_layer(context_dim)
        self.n_head = n_head

    def forward(self, x: torch.Tensor, bg_mask: torch.Tensor = None):
        B = x.shape[0]
        if bg_mask is not None and B > 1:
            bg_mask = bg_mask.view(B, -1)
            bg_mask = torch.cat((torch.ones((B, 1), dtype=bg_mask.dtype, device=bg_mask.device), bg_mask), dim=-1)
            bg_mask = bg_mask.unsqueeze(1).repeat(self.n_head, self.query.shape[0], 1)
            bg_mask = ~bg_mask
        x = self.ln_k(x).permute(1, 0, 2).contiguous()  # NLD -> LND
        N = x.shape[1]
        q = self.ln_q(self.query)
        if B == 1:
            out, _ = self.attn(q.unsqueeze(1).expand(-1, N, -1), x, x, need_weights=False)
        else:
            out = self.attn(q.unsqueeze(1).expand(-1, N, -1), x, x, attn_mask=bg_mask, need_weights=False)[0]
        return out.permute(1, 0, 2).contiguous()  # LND -> NLD

class VisionTransformer(nn.Module):
    """ Vision Transformer
    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`
        - https://arxiv.org/abs/2010.11929
    """

    def __init__(
            self,
            grid_size=14,
            num_classes=0,
            global_pool='token',
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4.,
            qkv_bias=True,
            qk_norm=False,
            init_values=None,
            class_token=True,
            no_embed_class=False,
            pre_norm=False,
            fc_norm=None,
            drop_rate=0.,
            attn_drop_rate=0.,
            drop_path_rate=0.,
            weight_init='',
            norm_layer=None,
            act_layer=None,
            block_fn=Block,
            return_all_tokens=False, 
            masked_im_modeling=False,
            mlp_patch_embed_dim=768,
            pos_encode_type='alibi',
            #### CoCa params ####
            attentional_pool: str = None,
            attn_pooler_queries: int = 128,
            attn_pooler_heads: int = 8
    ):
        """
        Args:
            grid_size (int): input feature grid size
            num_classes (int): number of classes for classification head
            global_pool (str): type of global pooling for final sequence (default: 'token')
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            init_values: (float): layer-scale init values
            class_token (bool): use class token
            fc_norm (Optional[bool]): pre-fc norm after pool, set if global_pool == 'avg' if None (default: None)
            drop_rate (float): dropout rate
            attn_drop_rate (float): attention dropout rate
            drop_path_rate (float): stochastic depth rate
            weight_init (str): weight init scheme
            norm_layer: (nn.Module): normalization layer
            act_layer: (nn.Module): MLP activation layer
        """
        super().__init__()
        assert global_pool in ('', 'avg', 'token')
        assert class_token or global_pool != 'token'
        use_fc_norm = global_pool == 'avg' if fc_norm is None else fc_norm
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU
        self.return_all_tokens = return_all_tokens     # from ibot
        self.masked_im_modeling = masked_im_modeling   # from ibot
        
        self.num_classes = num_classes
        self.global_pool = global_pool
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.num_prefix_tokens = 1 if class_token else 0
        self.no_embed_class = no_embed_class
        self.grad_checkpointing = False

        ## change embed_layer to mlp
        self.patch_embed = nn.Sequential(
            nn.Linear(mlp_patch_embed_dim, embed_dim),
            nn.GELU()
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if class_token else None
        # instead of embed_len = num_patches, we use grid_size
        self.pos_encode_type = pos_encode_type
        self.num_heads = num_heads
        self.pos_embed = nn.Parameter(torch.randn(1, grid_size ** 2 + self.num_prefix_tokens, embed_dim)) if pos_encode_type not in ['none', 'alibi'] else None
        self.pos_drop = nn.Dropout(p=drop_rate)
        # if pos_encode_type == 'alibi':
        #     self.local_alibi = self.get_alibi(6, 6)
        #     self.global_alibi = self.get_alibi(14, 14)
        #     self.global_alibi_status = False
        #     self.local_alibi_status = False

        self.norm_pre = norm_layer(embed_dim) if pre_norm else nn.Identity()

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = CustomSequential(*[
            block_fn(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                init_values=init_values,
                proj_drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                pos_encode=pos_encode_type,
            )
            for i in range(depth)])
        
        self.norm = norm_layer(embed_dim) if not use_fc_norm else nn.Identity()

        # classifier head
        self.fc_norm = norm_layer(embed_dim) if use_fc_norm else nn.Identity()
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        if weight_init != 'skip':
            self.init_weights(weight_init)
        
        self.masked_im_modeling = masked_im_modeling
        if masked_im_modeling:
            self.masked_embed = nn.Parameter(torch.zeros(1, embed_dim))
        
        if attentional_pool:
            self.attn_pool_type = attentional_pool
            self.pool_type = 'none'
            if attentional_pool in ('parallel', 'cascade'):
                self.attn_pool = AttentionalPooler(
                    embed_dim,
                    embed_dim,
                    n_head=attn_pooler_heads,
                    n_queries=attn_pooler_queries,
                )
                self.attn_pool_contrastive = AttentionalPooler(
                    embed_dim,
                    embed_dim,
                    n_head=attn_pooler_heads,
                    n_queries=1,
                )
            else:
                raise NotImplementedError
            pool_dim = embed_dim
            scale = embed_dim ** -0.5
            self.proj = nn.Parameter(scale * torch.randn(pool_dim, pool_dim))
        else:
            self.attn_pool = None
            self.attn_pool_contrastive = None

    def init_weights(self, mode=''):
        assert mode in ('jax', 'jax_nlhb', 'moco', '')
        head_bias = -math.log(self.num_classes) if 'nlhb' in mode else 0.
        if self.pos_encode_type not in ['none', 'alibi']:
            trunc_normal_(self.pos_embed, std=.02)
        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=1e-6)
        named_apply(get_init_weights_vit(mode, head_bias), self)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token', 'dist_token'}

    @torch.jit.ignore
    def group_matcher(self, coarse=False):
        return dict(
            stem=r'^cls_token|pos_embed|patch_embed',  # stem and embed
            blocks=[(r'^blocks\.(\d+)', None), (r'^norm', (99999,))]
        )

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.grad_checkpointing = enable

    @torch.jit.ignore
    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes: int, global_pool=None):
        self.num_classes = num_classes
        if global_pool is not None:
            assert global_pool in ('', 'avg', 'token')
            self.global_pool = global_pool
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(
        self, 
        x_he, 
        x_st, 
        coords=None,
        he_mask=None,
        st_mask=None,
        bg_mask=None,
        index_grid=None
    ):
        # Determine modality presence and spatial dimensions
        he_present = ~torch.all(x_he==0)
        st_present = ~torch.all(x_st==0)
        
        # Get valid spatial dimensions from existing modality
        if he_present:
            w, h = x_he.shape[2], x_he.shape[3]
        elif st_present:
            w, h = x_st.shape[2], x_st.shape[3]
        else:
            raise ValueError("At least one modality must be present")

        # Flatten features and coordinates
        x_he_flat = x_he.flatten(2, 3).transpose(1, 2) if he_present else None
        x_st_flat = x_st.flatten(2, 3).transpose(1, 2) if st_present else None
        coords_flat = coords.flatten(2, 3).transpose(1, 2)
        
        # Generate attention bias if needed
        if self.pos_encode_type == 'alibi':
            attn_bias = self.get_alibi(w, h)
            x_flat = x_he_flat if x_he_flat is not None else x_st_flat
            attn_bias = attn_bias.repeat(x_flat.size(0), 1, 1, 1).to(x_flat)
        else:
            attn_bias = None

        # Combine modalities and process
        if he_present and st_present:
            mm_features = torch.cat([x_he_flat, x_st_flat], dim=1)
            split_pos = x_he_flat.size(1)
        elif he_present:
            mm_features = x_he_flat
            split_pos = x_he_flat.size(1)
        elif st_present:
            mm_features = x_st_flat
            split_pos = 0
        else:
            raise ValueError("At least one modality must be present")

        # Feature projection and normalization
        mm_features = self.patch_embed(mm_features)
        mm_features = self.norm_pre(mm_features)
        x_he = mm_features[:, :split_pos] if he_present else None
        x_st = mm_features[:, split_pos:] if st_present else None
        
        # Handle background masking
        if bg_mask is not None:

            bg_mask = bg_mask.view(mm_features.size(0), -1)
            num_valid = bg_mask.sum(dim=1)
            max_valid = num_valid.max()

            # Initialize padded tensors
            if he_present:
                x_he_pad = torch.zeros_like(mm_features[:, :max_valid])
            if st_present:
                x_st_pad = torch.zeros_like(mm_features[:, :max_valid])
            
            coords_pad = torch.zeros(
                (mm_features.size(0), max_valid, 2),
                device=coords_flat.device,
                dtype=coords_flat.dtype
                )
            # Compacted the same way as the features below, so token t of the
            # output corresponds to input spot index_pad[i, t].
            index_flat = (index_grid.view(mm_features.size(0), -1)
                          if index_grid is not None else None)
            index_pad = torch.full((mm_features.size(0), max_valid), -1,
                                   dtype=torch.long, device=mm_features.device)

            # Populate valid features
            for i in range(mm_features.size(0)):
                if he_present:
                    x_he_pad[i, :num_valid[i]] = x_he[i][bg_mask[i]]
                if st_present:
                    x_st_pad[i, :num_valid[i]] = x_st[i][bg_mask[i]]
                coords_pad[i, :num_valid[i]] = coords_flat[i][bg_mask[i]]
                if index_flat is not None:
                    index_pad[i, :num_valid[i]] = index_flat[i][bg_mask[i]]

            # Update references to padded features
            x_he = x_he_pad if he_present else None
            x_st = x_st_pad if st_present else None
            coords_flat = coords_pad

            # Adjust attention bias for padding
            if attn_bias is not None:
                attn_bias = self._adjust_attn_bias(attn_bias, bg_mask, max_valid, num_valid)
            
            # bg_mask
            pad_mask = torch.arange(max_valid, device=bg_mask.device)[None, :] < num_valid[:, None]
            if he_present and st_present:
                bg_mask = torch.cat([pad_mask, pad_mask], dim=-1)
                # H&E and ST tokens describe the SAME spots in the same order,
                # so the map is duplicated to match the doubled token axis.
                index_pad = torch.cat([index_pad, index_pad], dim=-1)
            else:
                bg_mask = pad_mask
        else:
            # No background mask: tokens are the raw flattened grid, so the
            # index map is just that grid flattened.
            index_pad = (index_grid.view(mm_features.size(0), -1)
                         if index_grid is not None else None)
            if index_pad is not None and he_present and st_present:
                index_pad = torch.cat([index_pad, index_pad], dim=-1)

        # Apply masking if needed
        if self.masked_im_modeling and self.training:
            if he_present:
                x_he = self.mask_model(x_he, he_mask)
            if st_present:
                x_st = self.mask_model(x_st, st_mask)
        
        # Final feature combination
        mm_features = torch.cat([x for x in [x_he, x_st] if x is not None], dim=1)
        if he_present and st_present:
            split_pos = x_he.size(1)
        elif he_present:
            split_pos = x_he.size(1)
        elif st_present:
            split_pos = 0
        else:
            raise NotImplementedError("At least one of 'he_present' or 'st_present' must be True.")

        # Adjust attention bias for multimodal case
        if he_present and st_present and attn_bias is not None:
            attn_bias = attn_bias.repeat(1, 1, 2, 2)
        
        # Transformer processing
        output = self.blocks(
            mm_features,
            split_position=split_pos,
            attn_bias=attn_bias,
            bg_mask=bg_mask
        )
        
        return self.norm(output), bg_mask, index_pad

    def forward(
        self, 
        patch_features, 
        patch_coords, 
        return_all_tokens=False, 
        he_mask=None, 
        st_mask=None,
        split_position=0,
        no_proj=False
    ):
        
        # Split features and validate masks
        total_tokens = patch_features.size(1)
        he_present = split_position > 0
        st_present = split_position < total_tokens
        
        # ONE projection for both modalities. H&E token k and ST token k are the
        # same spot at the same coordinate, so `patch_coords` -- and therefore
        # the grid layout, the background mask and the index map -- is shared.
        # This used to be two calls whose second copy of the geometry was
        # immediately discarded, i.e. half the work here was done twice.
        parts = {}
        if he_present:
            parts["he"] = patch_features[:, :split_position]
        if st_present:
            parts["st"] = patch_features[:, split_position:]
        # Keyed by name, not by position. `preprocess_features` returns grids in
        # the order given, so an index would silently route H&E features into
        # x_st when only one modality is present — a swap no shape check can
        # see, since both grids are (B, C, H, W) and both are non-empty.
        grids, coords, bg_mask, index_grid = preprocess_features(
            list(parts.values()), patch_coords)
        by_name = dict(zip(parts, grids))

        x_he = by_name.get("he")
        x_st = by_name.get("st")

        # Feature processing pipeline
        if self.masked_im_modeling and self.training:
            features, mask_pad, token_index = self.forward_features(
                x_he if he_present else torch.zeros_like(x_st),
                x_st if st_present else torch.zeros_like(x_he),
                coords=coords,
                he_mask=he_mask,
                st_mask=st_mask,
                bg_mask=bg_mask,
                index_grid=index_grid,
            )
        else:
            features, mask_pad, token_index = self.forward_features(
                x_he if he_present else torch.zeros_like(x_st),
                x_st if st_present else torch.zeros_like(x_he),
                coords=coords,
                bg_mask=bg_mask,
                index_grid=index_grid,
            )

        # token_index[b, t] = which input spot token t came from (-1 = padding).
        # Callers MUST use it to line predictions up with labels.
        return features, mask_pad, token_index

    def _adjust_attn_bias(self, attn_bias, bg_mask, max_valid, num_valid):
        """Helper function to adjust attention bias for padding"""
        B, H, _, _ = attn_bias.shape
        attn_padded = torch.full(
            (B, H, max_valid, max_valid),
            -65504,   # the min of type
            dtype=attn_bias.dtype,
            device=attn_bias.device
        )
        
        for i in range(B):
            mask_i = bg_mask[i]
            attn_bias_i_masked = attn_bias[i, :, mask_i][:, :, mask_i]
            attn_padded[i, :, :num_valid[i], :num_valid[i]] = attn_bias_i_masked
        return attn_padded

    def mask_model(self, x, mask):
        mask = mask.view(mask.shape[0], -1).bool()
        mask = mask.unsqueeze(-1).expand_as(x)  # Shape: [8, 26, 768]
        x = torch.where(mask, self.masked_embed.to(x.dtype), x)
        return x

    def get_alibi(self, w, h, bg_mask=None):
        
        x, y = np.meshgrid(np.arange(w), np.arange(h), indexing='ij')
        if bg_mask is not None:
            x = x[bg_mask.cpu().squeeze(0)]
            y = y[bg_mask.cpu().squeeze(0)]
        points = np.stack([x.ravel(), y.ravel()], axis=1)  # (w*h, 2)
        diffs = points[:, None, :] - points[None, :, :]
        dists = np.sqrt(np.sum(diffs ** 2, axis=-1))  # (w*h, w*h)
        def get_slopes(n):
            if math.log2(n).is_integer():
                p = 2 ** (-2 ** -(math.log2(n) - 3))
                return [p * (p ** i) for i in range(n)]
            nearest_power_of_2 = 2 ** math.floor(math.log2(n))
            base_slopes = get_slopes(nearest_power_of_2)
            if nearest_power_of_2 == n:
                return base_slopes
            extra_slopes = get_slopes(2 * nearest_power_of_2)[0::2][:n - nearest_power_of_2]
            return base_slopes + extra_slopes
        
        slopes = torch.tensor(get_slopes(self.num_heads), dtype=torch.float32).view(self.num_heads, 1, 1)
        n_patches = dists.shape[-1]  # w*h or bg_mask.sum()
        dists_tensor = torch.tensor(dists, dtype=torch.float32).view(1, n_patches, n_patches)
        bias_matrix = dists_tensor * slopes * -1  # (1, num_heads, w*h, w*h)

        #  With [CLS] bias
        # embed_len = n_patches + 1
        # all_bias = torch.zeros(1, self.num_heads, embed_len, embed_len)
        # all_bias[:, :, 1:, 1:] = bias_matrix
        
        # No [CLS] bias
        embed_len = n_patches
        all_bias = torch.zeros(1, self.num_heads, embed_len, embed_len)
        all_bias = bias_matrix
        
        return all_bias
    

def build_vision_tower(
        vision_cfg: VisionConfig
    ):
    vision = VisionTransformer(
        grid_size=vision_cfg.grid_size,
        global_pool=vision_cfg.global_pool,
        embed_dim=vision_cfg.embed_dim,
        depth=vision_cfg.depth,
        num_heads=vision_cfg.num_heads,
        mlp_ratio=vision_cfg.mlp_ratio,
        qkv_bias=vision_cfg.qkv_bias,
        mlp_patch_embed_dim=vision_cfg.mlp_patch_embed_dim,
        pos_encode_type=vision_cfg.pos_encode_type,
        attentional_pool=vision_cfg.attentional_pool,
        attn_pooler_queries=vision_cfg.attn_pooler_queries,
        attn_pooler_heads=vision_cfg.attn_pooler_heads
    )
    return vision

