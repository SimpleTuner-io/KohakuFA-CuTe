"""CuTe attention extracted from SimpleTuner, inspired by KohakuFA."""

from .api import (
    attention,
    automatic_scaled_dot_product_attention,
    indexed_attention,
    neighborhood_attention,
    neighborhood_attention_3d,
    scaled_dot_product_attention,
)
from .rtx3090 import rtx3090_attention

__version__ = "0.1.0"
__all__ = [
    "attention",
    "indexed_attention",
    "scaled_dot_product_attention",
    "automatic_scaled_dot_product_attention",
    "neighborhood_attention",
    "neighborhood_attention_3d",
    "rtx3090_attention",
]
