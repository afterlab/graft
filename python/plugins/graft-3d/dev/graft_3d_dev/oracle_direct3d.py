"""The release's Direct3D-V3 network, for tests only (dev): DreamTechAI/Direct3D-V3 @ 9429fd8d
`direct3d/models/sparse_atten.py`, `decoder.py` and `sparse_dit.py` (MIT, Copyright (c) 2026 DreamTech), in one file, with
flash-attn's two variable-length calls written out as plain softmax attention. Graft's own network
(`graft_3d.direct3d.dit`) is compared against it on tiny random weights.
"""
# ruff: noqa
import math

import torch
import torch.nn.functional as F
from torch import nn


def sparse_scaled_dot_product_attention(q, kv, layout, layout_kv=None):
    # flash_attn.flash_attn_varlen_kvpacked_func, written out: each batch item's queries attend to its keys.
    if layout_kv is None:
        kv_parts = [kv[i] for i in range(kv.shape[0])]
    else:
        kv_parts = [kv[part] for part in layout_kv]
    outs = []
    for part, kvp in zip(layout, kv_parts):
        qi = q[part].float()
        k, v = kvp[:, 0].float(), kvp[:, 1].float()
        w = torch.einsum("nhd,mhd->hnm", qi, k) / math.sqrt(q.shape[-1])
        outs.append(torch.einsum("hnm,mhd->nhd", w.softmax(-1), v).to(q.dtype))
    out = torch.cat(outs)
    return out.reshape(q.shape[0], -1)


def calc_window_partition(
    coords: torch.Tensor, window_size: int | tuple[int, ...], shift_window: int | tuple[int, ...] = 0
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Sort sparse tokens into shifted spatial windows and record the inverse permutation."""
    DIM = coords.shape[1] - 1
    shift_window = (shift_window,) * DIM if isinstance(shift_window, int) else shift_window
    window_size = (window_size,) * DIM if isinstance(window_size, int) else window_size
    shifted_coords = coords.clone().detach()
    shifted_coords[:, 1:] += torch.tensor(shift_window, device=coords.device, dtype=torch.int32).unsqueeze(0)

    MAX_COORDS = shifted_coords[:, 1:].max(dim=0).values.tolist()
    NUM_WINDOWS = [math.ceil((mc + 1) / ws) for mc, ws in zip(MAX_COORDS, window_size)]
    OFFSET = torch.cumprod(torch.tensor([1] + NUM_WINDOWS[::-1]), dim=0).tolist()[::-1]

    shifted_coords[:, 1:] //= torch.tensor(window_size, device=coords.device, dtype=torch.int32).unsqueeze(0)
    shifted_indices = (
        shifted_coords * torch.tensor(OFFSET, device=coords.device, dtype=torch.int32).unsqueeze(0)
    ).sum(dim=1)
    fwd_indices = torch.argsort(shifted_indices)
    bwd_indices = torch.empty_like(fwd_indices)
    bwd_indices[fwd_indices] = torch.arange(fwd_indices.shape[0], device=coords.device)
    seq_lens = torch.bincount(shifted_indices)
    mask = seq_lens != 0
    seq_lens = seq_lens[mask].tolist()
    return fwd_indices, bwd_indices, seq_lens


def sparse_windowed_scaled_dot_product_self_attention(qkv, window_size, partition):
    fwd_indices, bwd_indices, seq_lens = partition
    H = qkv.shape[2]
    C = qkv.shape[3]
    qkv_feats = qkv[fwd_indices]  # [M, 3, H, C]

    # flash_attn.flash_attn_varlen_qkvpacked_func, written out window by window.
    outs, start = [], 0
    for n in seq_lens:
        w = qkv_feats[start : start + n].float()
        a = torch.einsum("nhd,mhd->hnm", w[:, 0], w[:, 1]) / math.sqrt(C)
        outs.append(torch.einsum("hnm,mhd->nhd", a.softmax(-1), w[:, 2]).to(qkv.dtype))
        start += n
    out = torch.cat(outs)

    out = out[bwd_indices]  # [T, H, C]

    return out


class SparseRotaryPositionEmbedder(nn.Module):
    def __init__(self, head_dim: int, dim: int = 3, rope_freq: tuple[float, float] = (1.0, 10000.0)):
        super().__init__()
        assert head_dim % 2 == 0, "Head dim must be divisible by 2"
        self.head_dim = head_dim
        self.dim = dim
        self.rope_freq = rope_freq
        self.freq_dim = head_dim // 2 // dim
        self.freqs = torch.arange(self.freq_dim, dtype=torch.float32, device="cpu") / self.freq_dim
        self.freqs = rope_freq[0] / (rope_freq[1] ** (self.freqs))

    def _get_phases(self, indices: torch.Tensor) -> torch.Tensor:
        self.freqs = self.freqs.to(indices.device)
        freqs = self.freqs
        phases = torch.outer(indices, freqs)
        phases = torch.polar(torch.ones_like(phases), phases)
        return phases

    def _rotary_embedding(self, x: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        x_rotated = x_complex * phases.unsqueeze(-2)
        x_embed = torch.view_as_real(x_rotated).reshape(*x_rotated.shape[:-1], -1).to(x.dtype)
        return x_embed

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q (SparseTensor): [..., N, H, D] tensor of queries
            k (SparseTensor): [..., N, H, D] tensor of keys
        """

        phases = self._get_phases(indices.reshape(-1)).reshape(*indices.shape[:-1], -1)
        if phases.shape[-1] < self.head_dim // 2:
            padn = self.head_dim // 2 - phases.shape[-1]
            phases = torch.cat(
                [
                    phases,
                    torch.polar(
                        torch.ones(*phases.shape[:-1], padn, device=phases.device),
                        torch.zeros(*phases.shape[:-1], padn, device=phases.device),
                    ),
                ],
                dim=-1,
            )

        q_embed = self._rotary_embedding(q, phases)
        k_embed = self._rotary_embedding(k, phases)
        return q_embed, k_embed


class CrossAttention(nn.Module):
    def __init__(
        self,
        qdim,
        kdim,
        num_heads,
        qkv_bias=True,
        qk_norm=False,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.qdim = qdim
        self.kdim = kdim
        self.num_heads = num_heads
        assert self.qdim % num_heads == 0, "self.qdim must be divisible by num_heads"
        self.head_dim = self.qdim // num_heads
        assert self.head_dim % 8 == 0 and self.head_dim <= 128, (
            "Only support head_dim <= 128 and divisible by 8"
        )

        self.to_q = nn.Linear(qdim, qdim, bias=qkv_bias)
        self.to_k = nn.Linear(kdim, qdim, bias=qkv_bias)
        self.to_v = nn.Linear(kdim, qdim, bias=qkv_bias)

        self.q_norm = (
            norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.k_norm = (
            norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.out_proj = nn.Linear(qdim, qdim, bias=True)

    def forward(self, x, y, layout, layout_y=None):
        q = self.to_q(x)
        q = q.reshape(q.shape[0], self.num_heads, self.head_dim)  # [b, s1, h, d]

        k = self.to_k(y).unflatten(-1, (self.num_heads, self.head_dim))
        v = self.to_v(y).unflatten(-1, (self.num_heads, self.head_dim))
        q = self.q_norm(q)
        k = self.k_norm(k)

        kv = torch.stack([k, v], dim=-3)
        context = sparse_scaled_dot_product_attention(q, kv, layout, layout_y)

        context = context.reshape(x.shape[0], -1)
        out = self.out_proj(context)

        return out


class Attention(nn.Module):
    """Self-attention over regular and shifted windows, using half the heads for each."""

    def __init__(
        self,
        dim,
        num_heads,
        qkv_bias=True,
        qk_norm=False,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        assert self.dim % num_heads == 0, "dim should be divisible by num_heads"
        self.head_dim = self.dim // num_heads
        # This assertion is aligned with flash attention
        assert self.head_dim % 8 == 0 and self.head_dim <= 128, (
            "Only support head_dim <= 128 and divisible by 8"
        )

        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_k = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_v = nn.Linear(dim, dim, bias=qkv_bias)
        self.q_norm = (
            norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.k_norm = (
            norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        )
        self.out_proj = nn.Linear(dim, dim)
        self.rope = SparseRotaryPositionEmbedder(head_dim=self.head_dim, dim=3)
        assert num_heads % 2 == 0, "Split-window attention requires an even number of heads"

    def forward(self, x, index, window_size, window_cache):
        N = len(x)

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        qkv = torch.cat((q, k, v), dim=-1)

        qkv = qkv.reshape(N, 3, self.num_heads, -1)

        q, k, v = qkv.unbind(dim=1)

        q, k = self.rope(q, k, index[..., 1:])

        q = self.q_norm(q)
        k = self.k_norm(k)

        qkv = torch.stack([q, k, v], dim=1)

        half_heads = self.num_heads // 2
        cache0, cache1 = window_cache
        x0 = sparse_windowed_scaled_dot_product_self_attention(
            qkv[:, :, :half_heads].contiguous(),
            window_size,
            cache0,
        )
        x1 = sparse_windowed_scaled_dot_product_self_attention(
            qkv[:, :, half_heads:].contiguous(),
            window_size,
            cache1,
        )
        x = torch.cat([x0, x1], dim=1)
        x = x.reshape(x.shape[0], -1)
        x = self.out_proj(x)
        return x


class MLP(nn.Module):
    def __init__(self, *, width: int):
        super().__init__()
        self.width = width
        self.fc1 = nn.Linear(width, width * 4)
        self.fc2 = nn.Linear(width * 4, width)
        self.gelu = nn.GELU()

    def forward(self, x):
        return self.fc2(self.gelu(self.fc1(x)))


# --- decoder.py



class DecoderFinalLayer(nn.Module):
    """
    The final layer adopted from DiT.
    """

    def __init__(self, model_channels, out_channels, norm_layer=nn.LayerNorm, *, elementwise_affine=False):
        super().__init__()
        self.norm_final = norm_layer(model_channels, elementwise_affine=elementwise_affine, eps=1e-6)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)

    def forward(self, x):
        x = self.norm_final(x)
        x = self.linear(x)
        return x


class PixelAttentionBlock(nn.Module):
    """Mix patch features with compact window attention and a per-pixel MLP."""

    def __init__(
        self,
        channels,
        z_channels,
        patch_size,
        num_heads,
        norm_layer=nn.LayerNorm,
        qkv_bias=True,
        qk_norm=False,
        qk_norm_layer=nn.RMSNorm,
    ):
        super().__init__()
        self.channels = channels
        self.patch_size = patch_size

        self.norm1 = norm_layer(channels, elementwise_affine=True, eps=1e-6)

        self.compact_proj = nn.Linear(patch_size**3 * channels, z_channels)
        self.compact_unproj = nn.Linear(z_channels, patch_size**3 * channels)

        self.attn1 = Attention(
            z_channels, num_heads=num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm, norm_layer=qk_norm_layer
        )

        self.norm2 = norm_layer(channels, elementwise_affine=True, eps=1e-6)

        self.mlp = MLP(width=channels)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(z_channels, patch_size**3 * 6 * channels, bias=True)
        )

    def forward(self, x, y, index, *, window_size, window_cache):
        # Modulation and the pixel MLP are patch-local. Only the compact tokens
        # need to be resident together for attention across sparse windows.
        chunk_size = 1024
        patches = self.patch_size**3
        compact = x.new_empty(len(x), self.compact_proj.out_features)
        for start in range(0, len(x), chunk_size):
            part = slice(start, start + chunk_size)
            scale_shift = self.adaLN_modulation(y[part]).reshape(-1, patches, 6, self.channels)
            shift, scale = scale_shift[:, :, 0], scale_shift[:, :, 1]
            normalized = (1 + scale) * self.norm1(x[part]) + shift
            compact[part] = self.compact_proj(normalized.flatten(1))

        attended = self.attn1(compact, index, window_size=window_size, window_cache=window_cache)
        for start in range(0, len(x), chunk_size):
            part = slice(start, start + chunk_size)
            modulation = self.adaLN_modulation(y[part]).reshape(-1, patches, 6, self.channels)
            gate, shift, scale, mlp_gate = modulation[:, :, 2:].unbind(dim=2)
            residual = x[part] + gate * self.compact_unproj(attended[part]).reshape(
                -1, patches, self.channels
            )
            x[part] = residual + mlp_gate * self.mlp((1 + scale) * self.norm2(residual) + shift)
        return x


class PixelAttentionDecoder(nn.Module):
    def __init__(
        self,
        in_channels,
        model_channels,
        out_channels,
        z_channels,
        num_res_blocks,
        patch_size,
        num_heads,
        norm_layer=nn.LayerNorm,
        qkv_bias=True,
        qk_norm=False,
        qk_norm_layer=nn.RMSNorm,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.patch_size = patch_size

        self.input_proj = nn.Linear(in_channels, model_channels)

        self.res_blocks = nn.ModuleList(
            [
                PixelAttentionBlock(
                    model_channels,
                    z_channels,
                    patch_size,
                    num_heads=num_heads,
                    norm_layer=norm_layer,
                    qkv_bias=qkv_bias,
                    qk_norm=qk_norm,
                    qk_norm_layer=qk_norm_layer,
                )
                for _ in range(num_res_blocks)
            ]
        )
        self.final_layer = DecoderFinalLayer(model_channels, out_channels, norm_layer=norm_layer)

    def forward(self, x, c, index, *, window_cache, window_size):
        """
        :param x: [L, patch_size**3, in_channels]
        :param c: [L, z_channels]
        :param index: [L, 4]
        """
        x = self.input_proj(x)  # [L, patch_size**3, model_channels]

        for block in self.res_blocks:
            x = block(x, c, index, window_cache=window_cache, window_size=window_size)
        x = self.final_layer(x)
        return x


# --- sparse_dit.py



class LayerNorm(nn.LayerNorm):
    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        weight = self.weight.float() if self.weight is not None else None
        bias = self.bias.float() if self.bias is not None else None
        return F.layer_norm(x.float(), self.normalized_shape, weight, bias, self.eps).type_as(x)


class RMSNorm(nn.RMSNorm):
    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, x):
        weight = self.weight.float() if self.weight is not None else None
        return F.rms_norm(x.float(), self.normalized_shape, weight, self.eps).type_as(x)


class Timesteps(nn.Module):
    def __init__(
        self, num_channels: int, downscale_freq_shift: float = 0.0, scale: int = 1, max_period: int = 10000
    ):
        super().__init__()
        self.num_channels = num_channels
        self.downscale_freq_shift = downscale_freq_shift
        self.scale = scale
        self.max_period = max_period

    def forward(self, timesteps):
        assert len(timesteps.shape) == 1, "Timesteps should be a 1d-array"
        embedding_dim = self.num_channels
        half_dim = embedding_dim // 2
        exponent = -math.log(self.max_period) * torch.arange(
            start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
        )
        exponent = exponent / (half_dim - self.downscale_freq_shift)
        emb = torch.exp(exponent)
        emb = timesteps[:, None].float() * emb[None, :]
        emb = self.scale * emb
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if embedding_dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
        return emb


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, frequency_embedding_size, bias=True),
            nn.GELU(),
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
        )
        self.time_embed = Timesteps(hidden_size)

    def forward(self, t):
        t_freq = self.time_embed(t).type(self.mlp[0].weight.dtype)

        t = self.mlp(t_freq)
        t = t.unsqueeze(dim=1)
        return t


class SparseDiTBlock(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads,
        text_states_dim=1024,
        qk_norm=False,
        norm_layer=nn.LayerNorm,
        qk_norm_layer=nn.RMSNorm,
        qkv_bias=True,
        skip_connection=False,
    ):
        super().__init__()

        self.norm1 = norm_layer(hidden_size, elementwise_affine=True, eps=1e-6)
        self.attn1 = Attention(
            hidden_size, num_heads=num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm, norm_layer=qk_norm_layer
        )

        self.norm2 = norm_layer(hidden_size, elementwise_affine=True, eps=1e-6)

        self.attn2 = CrossAttention(
            hidden_size,
            text_states_dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            norm_layer=qk_norm_layer,
        )
        self.norm3 = norm_layer(hidden_size, elementwise_affine=True, eps=1e-6)

        if skip_connection:
            self.skip_norm = norm_layer(hidden_size, elementwise_affine=True, eps=1e-6)
            self.skip_linear = nn.Linear(2 * hidden_size, hidden_size)
        else:
            self.skip_linear = None

        self.mlp = MLP(width=hidden_size)

        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))

    def forward(
        self,
        x,
        c=None,
        text_states=None,
        index=None,
        layout=None,
        skip_value=None,
        window_size=None,
        window_cache=None,
    ):
        if self.skip_linear is not None:
            cat = torch.cat([skip_value, x], dim=-1)
            x = self.skip_linear(cat)
            x = self.skip_norm(x)

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).squeeze(1).chunk(6, dim=1)
        )
        # Self-Attention
        x_norm = self.norm1(x)
        new_x_norm = []
        for i in range(len(layout)):
            new_x_norm.append(x_norm[layout[i]] * (1 + scale_msa[i : i + 1]) + shift_msa[i : i + 1])
        new_x_norm = torch.cat(new_x_norm, dim=0)

        attn_out = self.attn1(new_x_norm, index, window_size=window_size, window_cache=window_cache)
        new_attn_out = []
        for i in range(len(layout)):
            new_attn_out.append(attn_out[layout[i]] * gate_msa[i : i + 1])
        new_attn_out = torch.cat(new_attn_out, dim=0)
        x = x + new_attn_out

        # Cross-Attention
        x = x + self.attn2(self.norm2(x), text_states, layout)

        # FFN Layer
        mlp_inputs = self.norm3(x)

        new_mlp_inputs = []
        for i in range(len(layout)):
            new_mlp_inputs.append(mlp_inputs[layout[i]] * (1 + scale_mlp[i : i + 1]) + shift_mlp[i : i + 1])
        new_mlp_inputs = torch.cat(new_mlp_inputs, dim=0)

        mlp_out = self.mlp(new_mlp_inputs)

        new_mlp_out = []
        for i in range(len(layout)):
            new_mlp_out.append(mlp_out[layout[i]] * gate_mlp[i : i + 1])
        new_mlp_out = torch.cat(new_mlp_out, dim=0)

        x = x + new_mlp_out
        return x


class CamDecoder(nn.Module):
    """Predict camera parameters from the sparse geometry and reference image tokens."""

    def __init__(self, hidden_size, out_channels, context_dim, num_heads, qk_norm, qkv_bias):
        super().__init__()
        attn_options = dict(num_heads=num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm, norm_layer=RMSNorm)
        self.cam_linear = nn.Linear(hidden_size, hidden_size)
        self.norm1 = LayerNorm(hidden_size, elementwise_affine=True)
        self.attn1 = CrossAttention(hidden_size, hidden_size, **attn_options)
        self.norm2 = LayerNorm(hidden_size, elementwise_affine=True)
        self.attn2 = CrossAttention(hidden_size, context_dim, **attn_options)
        self.norm3 = LayerNorm(hidden_size, elementwise_affine=True)
        self.out_linear = DecoderFinalLayer(hidden_size, out_channels, elementwise_affine=True)

    def forward(self, cam_token, geometry, cond, layout):
        batch_size = cond.shape[0]
        cam = self.cam_linear(cam_token.expand(batch_size, -1))
        cam_layout = [slice(i, i + 1) for i in range(batch_size)]
        cam = cam + self.attn1(self.norm1(cam), geometry, cam_layout, layout_y=layout)
        cam = cam + self.attn2(self.norm2(cam), cond, cam_layout)
        return self.out_linear(self.norm3(cam))


class SparseDiT(nn.Module):
    def __init__(
        self,
        *,
        in_channels,
        hidden_size,
        context_dim,
        depth,
        num_heads,
        patch_size,
        decoder_hidden_size,
        num_decoder_blocks,
        window_size,
        shift_window,
        time_factor,
        qk_norm,
        qkv_bias,
        cam_channels=0,
    ):
        super().__init__()
        self.depth = depth
        self.out_channels = in_channels
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.window_size = window_size
        self.shift_window = shift_window
        self.time_factor = time_factor
        self.cam_decoder = None
        if cam_channels:
            self.cam_token = nn.Parameter(torch.randn(1, hidden_size))
            self.cam_decoder = CamDecoder(hidden_size, cam_channels, context_dim, num_heads, qk_norm, qkv_bias)
        self.x_embedder = nn.Linear(in_channels * patch_size**3, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size, hidden_size * 4)
        self.blocks = nn.ModuleList(
            [
                SparseDiTBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    text_states_dim=context_dim,
                    qk_norm=qk_norm,
                    norm_layer=LayerNorm,
                    qk_norm_layer=RMSNorm,
                    qkv_bias=qkv_bias,
                    skip_connection=layer > depth // 2,
                )
                for layer in range(depth)
            ]
        )
        self.decoder = PixelAttentionDecoder(
            in_channels=in_channels,
            model_channels=decoder_hidden_size,
            out_channels=in_channels,
            z_channels=hidden_size,
            num_res_blocks=num_decoder_blocks,
            patch_size=patch_size,
            num_heads=num_heads,
            norm_layer=LayerNorm,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            qk_norm_layer=RMSNorm,
        )

    def forward(self, x, index, layout, t, cond: torch.Tensor, *, return_camera=False):
        if return_camera and self.cam_decoder is None:
            raise ValueError("Camera prediction requires a checkpoint with a configured camera head.")
        x, t = x.to(cond.dtype), t.to(cond.dtype)

        t = self.t_embedder(t * self.time_factor)
        s = self.x_embedder(x)
        c = t
        window0 = calc_window_partition(index, self.window_size, 0)
        window1 = calc_window_partition(index, self.window_size, self.shift_window)
        skip_value_list = []
        for layer, block in enumerate(self.blocks):
            skip_value = None if layer <= self.depth // 2 else skip_value_list.pop()
            s = block(
                s,
                c,
                cond,
                index,
                layout,
                skip_value=skip_value,
                window_size=self.window_size,
                window_cache=(window0, window1),
            )
            if layer < self.depth // 2:
                skip_value_list.append(s)
        x = x.reshape(-1, self.patch_size**3, self.in_channels)
        x = self.decoder(x, s, index, window_cache=(window0, window1), window_size=self.window_size).squeeze(
            -1
        )
        sdf = x.clamp(-1.0, 1.0)
        if return_camera:
            return sdf, self.cam_decoder(self.cam_token, s, cond, layout)
        return sdf
