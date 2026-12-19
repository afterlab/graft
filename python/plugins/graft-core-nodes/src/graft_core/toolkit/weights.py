"""Model files: reading them (safetensors, GGUF, torch), what they hold, and filling a module built without memory."""

from __future__ import annotations

from graft_core.components.quant import UnsupportedFormat, quantize_fp8_scaled, read_quant_state
from graft_core.components.quant.compressed import compressed_tensors_state, hold_quantized
from graft_core.loading.meta import LoadError, assign_weights, empty_module
from graft_core.loading.quant import QuantReport, load_quantized
from graft_core.loading.state_dict import (
    SAFETENSORS_DTYPES, VAE_PREFIXES, TensorInfo, WeightsFormatError, is_gguf, open_state_dict, read_header, select_prefix, strip_prefixes,
    write_safetensors,
)
from graft_core.loading.state_files import file_sha256, read_state_dict
from graft_core.loading.storage import estimate_bytes, storage_dtype

__all__ = ["LoadError", "QuantReport", "SAFETENSORS_DTYPES", "TensorInfo", "UnsupportedFormat", "VAE_PREFIXES", "WeightsFormatError", "assign_weights",
           "compressed_tensors_state", "empty_module", "estimate_bytes", "file_sha256", "hold_quantized", "is_gguf", "load_quantized",
           "open_state_dict", "quantize_fp8_scaled", "read_header", "read_quant_state", "read_state_dict", "select_prefix",
           "storage_dtype", "strip_prefixes", "write_safetensors"]
