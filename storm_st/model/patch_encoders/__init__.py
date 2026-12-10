"""Frozen tile encoders.

H0-mini only. Any new encoder gets its own module here and must carry its own
normalisation statistics with it (see `h0mini_norm_stats`) — a global stats
constant is how v1 ended up feeding CONCH tiles ImageNet normalisation.
"""
from .h0mini import create_h0mini, h0mini_norm_stats

__all__ = ["create_h0mini", "h0mini_norm_stats"]
