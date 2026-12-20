"""`QuantEmbedding`: an embedding table kept packed (int8, fp8 scaled, ...); a lookup gathers the rows, then dequantises
only those rows. A table that is not tied to an output projection can stay in host RAM (`host=True`: the table is not
a submodule, so moving the model leaves it where it is, and the looked-up rows are moved to the ids' device). `scale`: what
Gemma multiplies the rows by.
"""

from __future__ import annotations

import torch
from torch import nn

from graft_core.components.quant.linear import stand_in
from graft_core.components.quant.spec import QuantBuffers


class QuantEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, weight: QuantBuffers, compute_dtype: torch.dtype, *,
                 padding_idx: int | None = None, host: bool = False, scale: float | None = None):
        super().__init__()
        if tuple(weight.shape) != (num_embeddings, embedding_dim):
            raise ValueError(f"QuantEmbedding: table shape {weight.shape} vs [{num_embeddings}, {embedding_dim}]")
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        self.padding_idx = padding_idx
        self.compute_dtype = compute_dtype
        self.host = host
        self.scale = None if scale is None else torch.tensor(scale).to(compute_dtype).item()  # rounded as the model rounds it
        if host:
            object.__setattr__(self, "_table", weight)  # not registered: stays in host RAM
        else:
            self.qweight = weight

    @property
    def table(self) -> QuantBuffers:
        return self._table if self.host else self.qweight

    @property
    def weight(self) -> torch.Tensor:
        return stand_in(self.table, self.compute_dtype)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        table = self.table
        rows = table.rows(ids.reshape(-1).to(table.device), self.compute_dtype)
        if self.scale is not None:
            rows = rows * self.scale
        return rows.to(ids.device).reshape(*ids.shape, self.embedding_dim)

    def extra_repr(self) -> str:
        return f"{self.num_embeddings}, {self.embedding_dim}, {self.table.spec.fmt}, host={self.host}"
