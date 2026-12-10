import copy
from typing import Any

from transformers import PretrainedConfig

class VisionConfig(PretrainedConfig):
    model_type = "storm_vision"
    
    def __init__(
        self,
        grid_size: int =14,
        global_pool: str ='token',
        embed_dim: int = 768,
        depth: int = 6,
        num_heads: int = 12,
        mlp_ratio: float = 4.,
        qkv_bias: bool = True,
        mlp_patch_embed_dim: int =768,
        pos_encode_type: str ='alibi',
        
        #### CoCa params ####
        attentional_pool: str = 'parallel',
        attn_pooler_queries: int = 128,
        attn_pooler_heads: int = 8,
        **kwargs: Any,
    ):
        self.grid_size = grid_size
        self.global_pool = global_pool
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.mlp_patch_embed_dim = mlp_patch_embed_dim
        self.pos_encode_type = pos_encode_type
        self.attentional_pool = attentional_pool
        self.attn_pooler_queries = attn_pooler_queries
        self.attn_pooler_heads = attn_pooler_heads
        super().__init__(**kwargs)
