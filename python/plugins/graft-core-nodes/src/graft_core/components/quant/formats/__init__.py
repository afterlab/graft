"""Built-in quantised weight formats (each a `QuantBuffers` subclass) and the table the loader builds them from."""

from __future__ import annotations

from graft_core.components.quant.formats.fp8_scaled import Fp8ScaledWeight
from graft_core.components.quant.formats.int8 import Int8Weight
from graft_core.components.quant.formats.mx import Mxfp8Weight, Nvfp4Weight
from graft_core.components.quant.formats.w4a4 import ConvRotW4A4Weight
from graft_core.components.quant.formats.wxa8 import WxA8Weight

# QuantSpec.fmt -> weight class
WEIGHT_CLASSES = {
    "fp8_scaled": Fp8ScaledWeight,
    "fp8_scaled_hq": Fp8ScaledWeight,
    "int8_rowwise": Int8Weight,
    "int8_convrot": Int8Weight,
    "w3a8": WxA8Weight,
    "w4a8": WxA8Weight,
    "w5a8": WxA8Weight,
    "w6a8": WxA8Weight,
    "convrot_w4a4": ConvRotW4A4Weight,
    "nvfp4": Nvfp4Weight,
    "mxfp8": Mxfp8Weight,
}

__all__ = ["WEIGHT_CLASSES", "ConvRotW4A4Weight", "Fp8ScaledWeight", "Int8Weight", "Mxfp8Weight", "Nvfp4Weight", "WxA8Weight"]
