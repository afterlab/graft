# Copyright 2026 OpenSenseNova. Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
#
# A trimmed copy of the SenseNova U1.6 release code (OpenSenseNova/SenseNova-U1 at 79389c582e6afa887207f0a377762b31c305c5de,
# src/sensenova_u1/models/neo_unify/: modeling_qwen3.py, modeling_neo_vit.py, modeling_fm_modules.py, modeling_neo_chat.py,
# conversation.py), the yardstick of test_sensenova_u16.py. Kept as released: the layer maths, the rope tables, the masks, the
# cache handling, the prefix / step / guidance / interleave code paths. Changed only where the release needs what a test does
# not have: transformers' PreTrainedModel, configs and DynamicCache (a small cache with the same `update` / `layers` use),
# the flash kernels (the eager path), CFG batching (the serial path, which it falls back to), load_image_native (the test
# passes patches), `torch.randn(generator=...)` (the test passes the noise), and greedy decoding goes through `greedy` so a
# test can script the tokens.

import copy
import math
from types import SimpleNamespace

import torch
from torch import nn

SYSTEM_MESSAGE_FOR_GEN = None  # set by the test from graft's config (the same text; test_sensenova_u16 compares the two)


def greedy(logits):
    return torch.argmax(logits[:, -1, :], dim=-1)


# -- conversation.py (neo1_0, SeparatorStyle.MPT) --------------------------------------------------------------

class Template:
    system_template = "<|im_start|>system\n{system_message}"
    roles = ("<|im_start|>user\n", "<|im_start|>assistant\n")
    sep = "<|im_end|>\n"

    def __init__(self):
        self.system_message = ""
        self.messages = []

    def append_message(self, role, message):
        self.messages.append([role, message])

    def get_prompt(self):
        if self.system_message is not None and self.system_message != "":
            system_prompt = self.system_template.format(system_message=self.system_message)
        else:
            system_prompt = ""
        ret = "" if system_prompt == "" else system_prompt + self.sep
        for i, (role, message) in enumerate(self.messages):
            if message:
                ret += role + message + self.sep
            else:
                if i != len(self.messages) and message is not None:
                    ret += role + self.sep
                else:
                    ret += role
        return ret


# -- modeling_qwen3.py -------------------------------------------------------------------------------------------

def create_block_causal_mask(index):
    L = index.size(0)
    idx_i = index.unsqueeze(1).expand(L, L)
    idx_j = index.unsqueeze(0).expand(L, L)
    arange = torch.arange(L, device=index.device)
    mask = (idx_j == idx_i) | (arange.unsqueeze(0) <= arange.unsqueeze(1))
    return torch.where(mask[None, None, :, :] > 0, torch.tensor(0.0), torch.tensor(float("-inf")))


class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def repeat_kv(hidden_states, n_rep):
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(module, query, key, value, attention_mask, scaling):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask[:, :, :, : key_states.shape[-2]]
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    return torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous()


def _compute_default_rope_parameters(config):
    dim = int(config.head_dim)
    return 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim)), 1.0


class Qwen3RotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()

        def _rope_init_fn_keep_freq_range(cfg):
            inv_freq, attention_scaling = _compute_default_rope_parameters(cfg)
            cfg2 = copy.deepcopy(cfg)
            cfg2.head_dim = int(cfg2.head_dim) * 2
            inv_freq_full, _ = _compute_default_rope_parameters(cfg2)
            return inv_freq_full[::2], attention_scaling

        inv_freq, self.attention_scaling = _rope_init_fn_keep_freq_range(config)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return (emb.cos() * self.attention_scaling).to(dtype=x.dtype), (emb.sin() * self.attention_scaling).to(dtype=x.dtype)


class Cache:
    """DynamicCache's part the release uses: per-layer keys / values [B, H, S, D], update, get_seq_length."""

    def __init__(self, n):
        self.layers = [SimpleNamespace(keys=None, values=None) for _ in range(n)]

    def update(self, k, v, layer_idx, cache_kwargs=None):
        layer = self.layers[layer_idx]
        layer.keys = k if layer.keys is None else torch.cat([layer.keys, k], dim=2)
        layer.values = v if layer.values is None else torch.cat([layer.values, v], dim=2)
        return layer.keys, layer.values

    def get_seq_length(self):
        return 0 if self.layers[0].keys is None else self.layers[0].keys.shape[2]


class Qwen3Attention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        h, q, kv = config.hidden_size, config.num_attention_heads * self.head_dim, config.num_key_value_heads * self.head_dim
        self.q_proj, self.q_proj_mot_gen = nn.Linear(h, q, bias=False), nn.Linear(h, q, bias=False)
        self.k_proj, self.k_proj_mot_gen = nn.Linear(h, kv, bias=False), nn.Linear(h, kv, bias=False)
        self.v_proj, self.v_proj_mot_gen = nn.Linear(h, kv, bias=False), nn.Linear(h, kv, bias=False)
        self.o_proj, self.o_proj_mot_gen = nn.Linear(q, h, bias=False), nn.Linear(q, h, bias=False)
        eps = config.rms_norm_eps
        self.q_norm = Qwen3RMSNorm(self.head_dim // 2, eps)
        self.q_norm_mot_gen = Qwen3RMSNorm(self.head_dim // 2, eps)
        self.q_norm_hw = Qwen3RMSNorm(self.head_dim // 2, eps)
        self.q_norm_hw_mot_gen = Qwen3RMSNorm(self.head_dim // 2, eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim // 2, eps)
        self.k_norm_mot_gen = Qwen3RMSNorm(self.head_dim // 2, eps)
        self.k_norm_hw = Qwen3RMSNorm(self.head_dim // 2, eps)
        self.k_norm_hw_mot_gen = Qwen3RMSNorm(self.head_dim // 2, eps)
        t_config = copy.deepcopy(config)
        t_config.head_dim = config.head_dim // 2
        self.rotary_emb = Qwen3RotaryEmbedding(config=t_config)
        hw_config = copy.deepcopy(config)
        hw_config.head_dim = config.head_dim // 4
        hw_config.rope_theta = config.rope_theta_hw
        self.rotary_emb_hw = Qwen3RotaryEmbedding(config=hw_config)

    def _qkv(self, hidden_states, indexes, sfx):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states = getattr(self, "q_proj" + sfx)(hidden_states).view(hidden_shape)
        query_states_t, query_states_hw = query_states.chunk(2, dim=-1)
        query_states_t = getattr(self, "q_norm" + sfx)(query_states_t).transpose(1, 2)
        query_states_hw = getattr(self, "q_norm_hw" + sfx)(query_states_hw).transpose(1, 2)
        query_states_h, query_states_w = query_states_hw.chunk(2, dim=-1)
        key_states = getattr(self, "k_proj" + sfx)(hidden_states).view(hidden_shape)
        key_states_t, key_states_hw = key_states.chunk(2, dim=-1)
        key_states_t = getattr(self, "k_norm" + sfx)(key_states_t).transpose(1, 2)
        key_states_hw = getattr(self, "k_norm_hw" + sfx)(key_states_hw).transpose(1, 2)
        key_states_h, key_states_w = key_states_hw.chunk(2, dim=-1)
        value_states = getattr(self, "v_proj" + sfx)(hidden_states).view(hidden_shape).transpose(1, 2)
        if sfx:  # forward_gen: indexes [3, S] or [3, B, S]
            if indexes.ndim == 2:
                indexes = indexes.unsqueeze(1)
            t_ids, h_ids, w_ids = indexes[0], indexes[1], indexes[2]
        else:  # forward_und
            t_ids, h_ids, w_ids = indexes[0].unsqueeze(0), indexes[1].unsqueeze(0), indexes[2].unsqueeze(0)
        cos_t, sin_t = self.rotary_emb(hidden_states, t_ids)
        query_states_t, key_states_t = apply_rotary_pos_emb(query_states_t, key_states_t, cos_t, sin_t)
        cos_h, sin_h = self.rotary_emb_hw(hidden_states, h_ids)
        query_states_h, key_states_h = apply_rotary_pos_emb(query_states_h, key_states_h, cos_h, sin_h)
        cos_w, sin_w = self.rotary_emb_hw(hidden_states, w_ids)
        query_states_w, key_states_w = apply_rotary_pos_emb(query_states_w, key_states_w, cos_w, sin_w)
        query_states = torch.cat([query_states_t, query_states_h, query_states_w], dim=-1)
        key_states = torch.cat([key_states_t, key_states_h, key_states_w], dim=-1)
        return input_shape, query_states, key_states, value_states

    def forward(self, hidden_states, gen, indexes, attention_mask, past_key_values=None, update_cache=True):
        sfx = "_mot_gen" if gen else ""
        input_shape, query_states, key_states, value_states = self._qkv(hidden_states, indexes, sfx)
        if past_key_values is not None:
            if update_cache:
                key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
            else:
                layer = past_key_values.layers[self.layer_idx]
                if layer.keys is not None:
                    key_states = torch.cat([layer.keys, key_states], dim=2)
                    value_states = torch.cat([layer.values, value_states], dim=2)
        attn_output = eager_attention_forward(self, query_states, key_states, value_states, attention_mask, self.scaling)
        return getattr(self, "o_proj" + sfx)(attn_output.reshape(*input_shape, -1).contiguous())


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = Qwen3Attention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.mlp_mot_gen = Qwen3MLP(config)
        eps = config.rms_norm_eps
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps)
        self.input_layernorm_mot_gen = Qwen3RMSNorm(config.hidden_size, eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps)
        self.post_attention_layernorm_mot_gen = Qwen3RMSNorm(config.hidden_size, eps)

    def forward(self, hidden_states, gen, indexes, attention_mask, past_key_values, update_cache):
        sfx = "_mot_gen" if gen else ""
        residual = hidden_states
        hidden_states = getattr(self, "input_layernorm" + sfx)(hidden_states)
        hidden_states = residual + self.self_attn(hidden_states, gen, indexes, attention_mask, past_key_values, update_cache)
        residual = hidden_states
        return residual + getattr(self, "mlp" + sfx)(getattr(self, "post_attention_layernorm" + sfx)(hidden_states))


class Qwen3Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Qwen3DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.norm_mot_gen = Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.current_index = 0

    def forward(self, input_ids=None, image_gen_indicators=None, indexes=None, attention_mask=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, update_cache=True):
        gen = image_gen_indicators is not None and bool(image_gen_indicators.any().item())
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = Cache(len(self.layers))
        if not isinstance(attention_mask, dict):
            if input_ids is not None:
                mask = None  # create_causal_mask of one new token after the cache: nothing masked
                self.current_index += 1
                indexes = torch.LongTensor([[self.current_index], [0], [0]]).to(input_ids.device)
            else:
                mask = create_block_causal_mask(indexes[0])
                self.current_index = indexes[0].max()
        else:
            mask = attention_mask["full_attention"]
            self.current_index = indexes[0].max()
        hidden_states = inputs_embeds
        for layer in self.layers:
            hidden_states = layer(hidden_states, gen, indexes, mask, past_key_values, update_cache)
        hidden_states = (self.norm_mot_gen if gen else self.norm)(hidden_states)
        return SimpleNamespace(last_hidden_state=hidden_states, past_key_values=past_key_values if use_cache else None)


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def forward(self, **kwargs):
        out = self.model(**kwargs)
        return SimpleNamespace(logits=self.lm_head(out.last_hidden_state), past_key_values=out.past_key_values)


# -- modeling_neo_vit.py -----------------------------------------------------------------------------------------

def precompute_rope_freqs_sincos(dim, max_position, base=10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(max_position, device=device).type_as(inv_freq)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def build_abs_positions_from_grid_hw(grid_hw, device=None):
    device = grid_hw.device
    B = grid_hw.shape[0]
    H, W = grid_hw[:, 0], grid_hw[:, 1]
    N = H * W
    patch_to_sample = torch.repeat_interleave(torch.arange(B, device=device), N)
    patch_id_within_image = torch.arange(N.sum(), device=device)
    patch_id_within_image = patch_id_within_image - torch.cumsum(torch.cat([torch.tensor([0], device=device), N[:-1]]), dim=0)[patch_to_sample]
    W_per_patch = W[patch_to_sample]
    return patch_id_within_image % W_per_patch, patch_id_within_image // W_per_patch


def apply_rotary_emb_1d(x, cos_cached, sin_cached, positions):
    cos, sin = cos_cached[positions], sin_cached[positions]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    x_rotated = torch.empty_like(x)
    x_rotated[..., 0::2] = x1 * cos - x2 * sin
    x_rotated[..., 1::2] = x1 * sin + x2 * cos
    return x_rotated


def apply_2d_rotary_pos_emb(x, cos_x, sin_x, cos_y, sin_y, pos_x, pos_y):
    dim_half = x.shape[-1] // 2
    return torch.cat((apply_rotary_emb_1d(x[..., :dim_half], cos_x, sin_x, pos_x), apply_rotary_emb_1d(x[..., dim_half:], cos_y, sin_y, pos_y)), dim=-1)


class NEOVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_dim = config.vision_hidden
        self.patch_size = 16
        self.patch_embedding = nn.Conv2d(3, self.embed_dim, kernel_size=16, stride=16)
        self.dense_embedding = nn.Conv2d(self.embed_dim, config.hidden_size, kernel_size=2, stride=2)
        self.gelu = nn.GELU()
        cos, sin = precompute_rope_freqs_sincos(self.embed_dim // 2, 10000, base=10000.0, device="cpu")
        self.register_buffer("cos_cached_x", cos, persistent=False)
        self.register_buffer("sin_cached_x", sin, persistent=False)
        self.register_buffer("cos_cached_y", cos.clone(), persistent=False)
        self.register_buffer("sin_cached_y", sin.clone(), persistent=False)

    def forward(self, pixel_values, grid_hw=None):
        pixel_values = pixel_values.view(-1, 3, self.patch_size, self.patch_size)
        patch_embeds = self.gelu(self.patch_embedding(pixel_values)).view(-1, self.embed_dim)
        abs_pos_x, abs_pos_y = build_abs_positions_from_grid_hw(grid_hw)
        patch_embeds = apply_2d_rotary_pos_emb(patch_embeds.to(torch.float32), self.cos_cached_x, self.sin_cached_x, self.cos_cached_y,
                                               self.sin_cached_y, abs_pos_x, abs_pos_y).to(self.patch_embedding.weight.dtype)
        patches_list, cur_position = [], 0
        for i in range(grid_hw.shape[0]):
            h, w = grid_hw[i]
            p = patch_embeds[cur_position: cur_position + h * w].view(h, w, -1).unsqueeze(0)
            p = self.dense_embedding(p.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            patches_list.append(p.reshape(-1, p.shape[-1]))
            cur_position += h * w
        return torch.cat(patches_list, dim=0)


class NEOVisionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = NEOVisionEmbeddings(config)

    def forward(self, pixel_values=None, grid_hw=None):
        return SimpleNamespace(last_hidden_state=self.embeddings(pixel_values, grid_hw=grid_hw))


# -- modeling_fm_modules.py --------------------------------------------------------------------------------------

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, hidden_size, bias=True), nn.SiLU(), nn.Linear(hidden_size, hidden_size, bias=True))
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000.0):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size).to(self.mlp[0].weight.dtype))


class ConvDecoder(nn.Module):
    def __init__(self, input_dim=4096, hidden_dim=1024):
        super().__init__()
        self.ps1 = nn.PixelShuffle(2)
        self.conv1 = nn.Conv2d(input_dim // 4, hidden_dim, kernel_size=3, padding=1)
        self.act1 = nn.GELU()
        self.ps2 = nn.PixelShuffle(2)
        self.conv2 = nn.Conv2d(hidden_dim // 4, 192, kernel_size=3, padding=1)
        self.ps3 = nn.PixelShuffle(8)

    def forward(self, x):
        x = self.act1(self.conv1(self.ps1(x)))
        return self.ps3(self.conv2(self.ps2(x)))


# -- modeling_neo_chat.py ----------------------------------------------------------------------------------------

class NEOChatModel(nn.Module):
    patch_size = 16
    downsample_ratio = 0.5
    noise_scale = 1.0
    noise_scale_mode = "resolution"
    noise_scale_base_image_seq_len = 64
    noise_scale_max_value = 16.0
    add_noise_scale_embedding = True
    use_pixel_head = True
    system_message = ""

    def __init__(self, config):
        super().__init__()
        self.config = SimpleNamespace(t_eps=0.05)
        self.language_model = Qwen3ForCausalLM(config)
        self.vision_model = NEOVisionModel(config)
        self.fm_modules = nn.ModuleDict({
            "vision_model_mot_gen": NEOVisionModel(config),
            "timestep_embedder": TimestepEmbedder(config.hidden_size),
            "noise_scale_embedder": TimestepEmbedder(config.hidden_size),
            "fm_head": ConvDecoder(config.hidden_size, config.pixel_hidden),
        })
        self.device = torch.device("cpu")

    def extract_feature(self, pixel_values, gen_model=False, grid_hw=None):
        vision = self.fm_modules["vision_model_mot_gen"] if gen_model else self.vision_model
        return vision(pixel_values=pixel_values, grid_hw=grid_hw).last_hidden_state

    def patchify(self, images, patch_size, channel_first=False):
        h, w = images.shape[2] // patch_size, images.shape[3] // patch_size
        x = images.reshape(shape=(images.shape[0], 3, h, patch_size, w, patch_size))
        x = torch.einsum("nchpwq->nhwcpq", x) if channel_first else torch.einsum("nchpwq->nhwpqc", x)
        return x.reshape(shape=(images.shape[0], h * w, patch_size ** 2 * 3))

    def unpatchify(self, x, patch_size, h=None, w=None):
        h, w = h // patch_size, w // patch_size
        x = x.reshape(shape=(x.shape[0], h, w, patch_size, patch_size, 3))
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(shape=(x.shape[0], 3, h * patch_size, w * patch_size))

    def _apply_time_schedule(self, t, image_seq_len, timestep_shift):
        sigma = 1 - t
        shift = timestep_shift
        sigma = shift * sigma / (1 + (shift - 1) * sigma)
        return 1 - sigma

    def _build_t2i_query(self, prompt_text, system_message=None, append_text=None):
        template = Template()
        template.system_message = self.system_message if system_message is None else system_message
        template.append_message(template.roles[0], prompt_text)
        template.append_message(template.roles[1], None)
        if append_text is not None:
            return template.get_prompt() + append_text
        return template.get_prompt()

    def _build_t2i_text_inputs(self, tokenizer, query):
        input_ids = tokenizer(query, return_tensors="pt")["input_ids"].to(self.device)
        t_idx = torch.arange(0, input_ids.shape[1], dtype=torch.long)
        indexes = torch.stack([t_idx, torch.zeros_like(t_idx), torch.zeros_like(t_idx)], dim=0)
        return input_ids, indexes, {"full_attention": create_block_causal_mask(indexes[0])}

    def _build_t2i_image_indexes(self, token_h, token_w, text_len, device):
        t_image = torch.full((token_h * token_w,), text_len, dtype=torch.long, device=device)
        idx = torch.arange(token_h * token_w, device=device, dtype=torch.long)
        return torch.stack([t_image, idx // token_w, idx % token_w], dim=0)

    def _t2i_prefix_forward(self, input_ids, indexes, attention_mask):
        out = self.language_model.model(input_ids=input_ids, indexes=indexes, attention_mask=attention_mask, use_cache=True)
        return out.past_key_values, out.last_hidden_state

    def _it2i_prefix_forward(self, input_imbeds, indexes, attention_mask):
        out = self.language_model.model(inputs_embeds=input_imbeds, indexes=indexes, attention_mask=attention_mask, use_cache=True)
        return out.past_key_values, out.last_hidden_state

    def _t2i_predict_v(self, input_embeds, indexes_image, attn_mask, past_key_values, t, z, image_token_num, image_size=None):
        B, L = z.shape[0], z.shape[1]
        outputs = self.language_model.model(inputs_embeds=input_embeds, image_gen_indicators=torch.ones(input_embeds.shape[:2], dtype=torch.bool),
                                            indexes=indexes_image, attention_mask=attn_mask, past_key_values=past_key_values, update_cache=False,
                                            use_cache=True)
        merge_size = int(1 / self.downsample_ratio)
        token_h = image_size[1] // (self.patch_size * merge_size)
        token_w = image_size[0] // (self.patch_size * merge_size)
        img_reshaped = outputs.last_hidden_state[:, -image_token_num:].view(B, token_h, token_w, -1)
        img_2d = torch.einsum("b h w c -> b c h w", img_reshaped).contiguous().view(B, -1, token_h, token_w)
        smoothed = self.fm_modules["fm_head"](img_2d)
        smoothed = smoothed.view(B, 3, token_h, self.patch_size * merge_size, token_w, self.patch_size * merge_size)
        smoothed = torch.einsum("b c h p w q -> b h w p q c", smoothed)
        x_pred = smoothed.contiguous().view(B, L, (self.patch_size * merge_size) ** 2 * 3)
        return (x_pred - z) / (1 - t).clamp_min(self.config.t_eps)

    def get_thw_indexes(self, input_ids, grid_hw=None):
        img_start_shift = torch.cat([torch.zeros(1, dtype=torch.long), (input_ids == self.img_start_token_id).long()], dim=0)[:-1]
        not_img_token = (input_ids != self.img_context_token_id).long()
        t_indexes = (img_start_shift + not_img_token).cumsum(0) - 1
        h_indexes = torch.zeros_like(t_indexes)
        w_indexes = torch.zeros_like(t_indexes)
        if grid_hw is not None:
            selected = input_ids == self.img_context_token_id
            if selected.long().sum() > 0:
                abs_pos_w, abs_pos_h = build_abs_positions_from_grid_hw(grid_hw // int(1 / self.downsample_ratio))
                h_indexes[selected] = abs_pos_h
                w_indexes[selected] = abs_pos_w
        return torch.stack([t_indexes, h_indexes, w_indexes], dim=0)

    def _build_it2i_inputs(self, tokenizer, query, pixel_values=None, grid_hw=None):
        input_ids = tokenizer(query, return_tensors="pt")["input_ids"]
        indexes = self.get_thw_indexes(input_ids[0], grid_hw)
        attention_mask = {"full_attention": create_block_causal_mask(indexes[0])}
        input_embeds = self.language_model.get_input_embeddings()(input_ids)
        B, N, C = input_embeds.shape
        if pixel_values is not None:
            vit_embeds = self.extract_feature(pixel_values, grid_hw=grid_hw)
            input_embeds = input_embeds.reshape(B * N, C)
            selected = input_ids.reshape(B * N) == self.img_context_token_id
            input_embeds[selected] = vit_embeds.reshape(-1, C)
            input_embeds = input_embeds.reshape(B, N, C)
        return input_embeds, indexes, attention_mask

    def _step_embeds(self, image_prediction, grid_h, grid_w, token_h, token_w, grid_hw, t, noise_scale, batch_size=1):
        z = self.patchify(image_prediction, 32)
        image_input = self.patchify(image_prediction, self.patch_size, channel_first=True)
        image_embeds = self.extract_feature(image_input.view(batch_size * grid_h * grid_w, -1), gen_model=True, grid_hw=grid_hw).view(batch_size, token_h * token_w, -1)
        t_expanded = t.expand(batch_size * token_h * token_w)
        timestep_embeddings = self.fm_modules["timestep_embedder"](t_expanded).view(batch_size, token_h * token_w, -1)
        noise_scale_tensor = torch.full_like(t_expanded, noise_scale / self.noise_scale_max_value)
        timestep_embeddings += self.fm_modules["noise_scale_embedder"](noise_scale_tensor).view(batch_size, token_h * token_w, -1)
        return z, image_embeds + timestep_embeddings

    def _noise_scale(self, grid_h, grid_w):
        merge_size = int(1 / self.downsample_ratio)
        scale = math.sqrt((grid_h * grid_w) / (merge_size ** 2) / float(self.noise_scale_base_image_seq_len))
        return min(scale * float(self.noise_scale), self.noise_scale_max_value)

    @torch.no_grad()
    def t2i_generate(self, tokenizer, prompt, noise, cfg_scale=1, timestep_shift=1, image_size=(256, 256), num_steps=30, t_eps=0.02):
        IMG_START_TOKEN = "<img>"
        self.config.t_eps = t_eps
        needs_cfg = cfg_scale > 1
        query_condition = self._build_t2i_query(prompt, system_message=SYSTEM_MESSAGE_FOR_GEN, append_text="<think>\n\n</think>\n\n" + IMG_START_TOKEN)
        query_uncondition = self._build_t2i_query("", append_text=IMG_START_TOKEN) if needs_cfg else None
        ids_c, idx_c, mask_c = self._build_t2i_text_inputs(tokenizer, query_condition)
        token_h, token_w = image_size[1] // 32, image_size[0] // 32
        image_idx_c = self._build_t2i_image_indexes(token_h, token_w, idx_c.shape[1], device=self.device)
        cache_c, _ = self._t2i_prefix_forward(ids_c, idx_c, mask_c)
        cache_u = image_idx_u = None
        if needs_cfg:
            ids_u, idx_u, mask_u = self._build_t2i_text_inputs(tokenizer, query_uncondition)
            image_idx_u = self._build_t2i_image_indexes(token_h, token_w, idx_u.shape[1], device=self.device)
            cache_u, _ = self._t2i_prefix_forward(ids_u, idx_u, mask_u)
        grid_h, grid_w = image_size[1] // self.patch_size, image_size[0] // self.patch_size
        grid_hw = torch.tensor([[grid_h, grid_w]])
        noise_scale = self._noise_scale(grid_h, grid_w)
        image_prediction = noise_scale * noise
        timesteps = self._apply_time_schedule(torch.linspace(0.0, 1.0, num_steps + 1), token_h * token_w, timestep_shift)
        for step_i in range(num_steps):
            t, t_next = timesteps[step_i], timesteps[step_i + 1]
            z, image_embeds = self._step_embeds(image_prediction, grid_h, grid_w, token_h, token_w, grid_hw, t, noise_scale)
            if cfg_scale > 1:
                v_c = self._t2i_predict_v(image_embeds, image_idx_c, {"full_attention": None}, cache_c, t, z, token_h * token_w, image_size)
                v_u = self._t2i_predict_v(image_embeds, image_idx_u, {"full_attention": None}, cache_u, t, z, token_h * token_w, image_size)
                v_pred = v_u + cfg_scale * (v_c - v_u)
            else:
                v_pred = self._t2i_predict_v(image_embeds, image_idx_c, {"full_attention": None}, cache_c, t, z, token_h * token_w, image_size)
            z = z + (t_next - t) * v_pred
            image_prediction = self.unpatchify(z, 32, image_size[1], image_size[0])
        return image_prediction

    @torch.no_grad()
    def it2i_generate(self, tokenizer, prompt, pixel_values, grid_hw, noise, cfg_scale=1, img_cfg_scale=1, timestep_shift=1, image_size=(256, 256),
                      num_steps=30, t_eps=0.02):
        IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN = "<img>", "</img>", "<IMG_CONTEXT>"
        self.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.img_start_token_id = tokenizer.convert_tokens_to_ids(IMG_START_TOKEN)
        self.config.t_eps = t_eps
        n_images = grid_hw.shape[0]
        image_token_count = prompt.count("<image>")
        if n_images > image_token_count:
            if image_token_count == 0 and n_images > 1:
                prompt = "".join(f"Image-{i + 1}:<image>\n" for i in range(n_images)) + prompt
            else:
                prompt = "<image>\n" * (n_images - image_token_count) + prompt
        needs_cfg = not (cfg_scale == 1 and img_cfg_scale == 1)
        needs_img_condition = needs_cfg and (img_cfg_scale == 1 or cfg_scale != img_cfg_scale)
        needs_uncondition = needs_cfg and img_cfg_scale != 1
        query_condition = self._build_t2i_query(prompt, system_message=SYSTEM_MESSAGE_FOR_GEN, append_text="<think>\n\n</think>\n\n" + IMG_START_TOKEN)
        query_img_condition = self._build_t2i_query("<image>" * n_images, append_text=IMG_START_TOKEN) if needs_img_condition else None
        query_uncondition = self._build_t2i_query("", append_text=IMG_START_TOKEN) if needs_uncondition else None
        for i in range(n_images):
            num_patch_token = int(grid_hw[i, 0] * grid_hw[i, 1] * self.downsample_ratio ** 2)
            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * num_patch_token + IMG_END_TOKEN
            query_condition = query_condition.replace("<image>", image_tokens, 1)
            if query_img_condition is not None:
                query_img_condition = query_img_condition.replace("<image>", image_tokens, 1)
        token_h, token_w = image_size[1] // 32, image_size[0] // 32
        branches = {}
        emb, idx, mask = self._build_it2i_inputs(tokenizer, query_condition, pixel_values, grid_hw)
        branches["cond"] = (self._it2i_prefix_forward(emb, idx, mask)[0], self._build_t2i_image_indexes(token_h, token_w, idx[0].max() + 1, self.device))
        if query_img_condition is not None:
            emb, idx, mask = self._build_it2i_inputs(tokenizer, query_img_condition, pixel_values, grid_hw)
            branches["img"] = (self._it2i_prefix_forward(emb, idx, mask)[0], self._build_t2i_image_indexes(token_h, token_w, idx[0].max() + 1, self.device))
        if query_uncondition is not None:
            emb, idx, mask = self._build_it2i_inputs(tokenizer, query_uncondition)
            branches["uncond"] = (self._it2i_prefix_forward(emb, idx, mask)[0], self._build_t2i_image_indexes(token_h, token_w, idx[0].max() + 1, self.device))
        grid_h, grid_w = image_size[1] // self.patch_size, image_size[0] // self.patch_size
        gen_grid_hw = torch.tensor([[grid_h, grid_w]])
        noise_scale = self._noise_scale(grid_h, grid_w)
        image_prediction = noise_scale * noise
        timesteps = self._apply_time_schedule(torch.linspace(0.0, 1.0, num_steps + 1), token_h * token_w, timestep_shift)

        def predict(name, t, z, image_embeds):
            cache, image_idx = branches[name]
            return self._t2i_predict_v(image_embeds, image_idx, {"full_attention": None}, cache, t, z, token_h * token_w, image_size)

        for step_i in range(num_steps):
            t, t_next = timesteps[step_i], timesteps[step_i + 1]
            z, image_embeds = self._step_embeds(image_prediction, grid_h, grid_w, token_h, token_w, gen_grid_hw, t, noise_scale)
            out_cond = predict("cond", t, z, image_embeds)
            if cfg_scale == 1 and img_cfg_scale == 1:
                v_pred = out_cond
            elif img_cfg_scale == 1:
                out_img_cond = predict("img", t, z, image_embeds)
                v_pred = out_img_cond + cfg_scale * (out_cond - out_img_cond)
            elif cfg_scale == img_cfg_scale:
                out_uncond = predict("uncond", t, z, image_embeds)
                v_pred = out_uncond + cfg_scale * (out_cond - out_uncond)
            else:
                out_img_cond = predict("img", t, z, image_embeds)
                out_uncond = predict("uncond", t, z, image_embeds)
                v_pred = out_uncond + cfg_scale * (out_cond - out_img_cond) + img_cfg_scale * (out_img_cond - out_uncond)
            z = z + (t_next - t) * v_pred
            image_prediction = self.unpatchify(z, 32, image_size[1], image_size[0])
        return image_prediction

    @torch.no_grad()
    def interleave_gen(self, tokenizer, prompt, pixel_values, grid_hw, noises, cfg_scale=1.0, img_cfg_scale=1.0, max_images=10, timestep_shift=1.0,
                       image_size=(256, 256), num_steps=30, t_eps=0.02, system_message="", max_new_tokens=8192, dtype=torch.float32):
        IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN = "<img>", "</img>", "<IMG_CONTEXT>"
        self.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.img_start_token_id = tokenizer.convert_tokens_to_ids(IMG_START_TOKEN)
        self.config.t_eps = t_eps
        current_generated_tokens = 0
        eos_token_id = tokenizer.convert_tokens_to_ids(Template.sep.strip())
        n_images = 0 if grid_hw is None else grid_hw.shape[0]
        image_token_count = prompt.count("<image>")
        if n_images > image_token_count:
            prompt = "<image>\n" * (n_images - image_token_count) + prompt
        grids = [] if grid_hw is None else [grid_hw[i:i + 1] for i in range(n_images)]

        def replace_image_tokens(query):
            for g in grids:
                num_patch_token = int(g[0, 0] * g[0, 1] * self.downsample_ratio ** 2)
                query = query.replace("<image>", IMG_START_TOKEN + IMG_CONTEXT_TOKEN * num_patch_token + IMG_END_TOKEN, 1)
            return query

        template_cond = Template()
        template_cond.system_message = system_message
        template_cond.append_message(template_cond.roles[0], prompt)
        template_cond.append_message(template_cond.roles[1], None)
        query_cond = replace_image_tokens(template_cond.get_prompt() + "<think>\n\n</think>\n\n")
        emb, indexes_cond, mask = self._build_it2i_inputs(tokenizer, query_cond, pixel_values, grid_hw)
        outputs_cond = self.language_model(inputs_embeds=emb, indexes=indexes_cond, attention_mask=mask, use_cache=True)
        past_key_values_cond = outputs_cond.past_key_values
        t_index_cond = indexes_cond[0].max().item()
        template_tu = Template()
        template_tu.system_message = self.system_message
        template_tu.append_message(template_tu.roles[0], "<image>" * n_images)
        template_tu.append_message(template_tu.roles[1], None)
        emb, indexes_tu, mask = self._build_it2i_inputs(tokenizer, replace_image_tokens(template_tu.get_prompt()), pixel_values, grid_hw)
        outputs_tu = self.language_model(inputs_embeds=emb, indexes=indexes_tu, attention_mask=mask, use_cache=True)
        past_key_values_tu = outputs_tu.past_key_values
        t_index_tu = indexes_tu[0].max().item()
        emb, indexes_iu, mask = self._build_it2i_inputs(tokenizer, self._build_t2i_query("", append_text=IMG_START_TOKEN))
        past_key_values_iu = self.language_model(inputs_embeds=emb, indexes=indexes_iu, attention_mask=mask, use_cache=True).past_key_values

        generated_text, generated_images, img_count = "", [], 0
        next_token = greedy(outputs_cond.logits)
        while True:
            gen_tokens, hit_max_tokens = [], False
            while True:
                token_item = next_token.item()
                if token_item == eos_token_id or token_item == self.img_start_token_id:
                    break
                gen_tokens.append(token_item)
                current_generated_tokens += 1
                self.language_model.model.current_index = t_index_cond
                outputs_cond = self.language_model(input_ids=next_token.unsqueeze(0), past_key_values=past_key_values_cond, use_cache=True)
                t_index_cond += 1
                next_token = greedy(outputs_cond.logits)
                if current_generated_tokens >= max_new_tokens:
                    hit_max_tokens = True
                    break
            if gen_tokens:
                generated_text += tokenizer.decode(gen_tokens, skip_special_tokens=True)
            if next_token.item() == eos_token_id or hit_max_tokens:
                break
            if next_token.item() == self.img_start_token_id:
                if img_count >= max_images:
                    break
                generated_text += "<image>"
                self.language_model.model.current_index = t_index_cond
                self.language_model(input_ids=next_token.unsqueeze(0), past_key_values=past_key_values_cond, use_cache=True)
                t_index_cond += 1
                self.language_model.model.current_index = t_index_tu
                self.language_model(input_ids=next_token.unsqueeze(0), past_key_values=past_key_values_tu, use_cache=True)
                t_index_tu += 1
                token_h, token_w = image_size[1] // 32, image_size[0] // 32
                idx_c = self._build_t2i_image_indexes(token_h, token_w, t_index_cond + 1, self.device)
                idx_tu = self._build_t2i_image_indexes(token_h, token_w, t_index_tu + 1, self.device)
                idx_iu = self._build_t2i_image_indexes(token_h, token_w, indexes_iu[0].max() + 1, self.device)
                grid_h, grid_w = image_size[1] // self.patch_size, image_size[0] // self.patch_size
                gen_grid_hw = torch.tensor([[grid_h, grid_w]])
                noise_scale = self._noise_scale(grid_h, grid_w)
                image_prediction = noise_scale * noises[img_count]
                timesteps = self._apply_time_schedule(torch.linspace(0.0, 1.0, num_steps + 1), token_h * token_w, timestep_shift)
                none = {"full_attention": None}
                for step_i in range(num_steps):
                    t, t_next = timesteps[step_i], timesteps[step_i + 1]
                    z, image_embeds = self._step_embeds(image_prediction, grid_h, grid_w, token_h, token_w, gen_grid_hw, t, noise_scale)
                    out_cond = self._t2i_predict_v(image_embeds, idx_c, none, past_key_values_cond, t, z, token_h * token_w, image_size)
                    if cfg_scale == 1 and img_cfg_scale == 1:
                        v_pred = out_cond
                    elif img_cfg_scale == 1:
                        out_img_cond = self._t2i_predict_v(image_embeds, idx_tu, none, past_key_values_tu, t, z, token_h * token_w, image_size)
                        v_pred = out_img_cond + cfg_scale * (out_cond - out_img_cond)
                    elif cfg_scale == img_cfg_scale:
                        out_uncond = self._t2i_predict_v(image_embeds, idx_iu, none, past_key_values_iu, t, z, token_h * token_w, image_size)
                        v_pred = out_uncond + cfg_scale * (out_cond - out_uncond)
                    else:
                        out_img_cond = self._t2i_predict_v(image_embeds, idx_tu, none, past_key_values_tu, t, z, token_h * token_w, image_size)
                        out_uncond = self._t2i_predict_v(image_embeds, idx_iu, none, past_key_values_iu, t, z, token_h * token_w, image_size)
                        v_pred = out_uncond + cfg_scale * (out_cond - out_img_cond) + img_cfg_scale * (out_img_cond - out_uncond)
                    z = z + (t_next - t) * v_pred
                    image_prediction = self.unpatchify(z, 32, image_size[1], image_size[0])
                generated_images.append(image_prediction)
                img_count += 1
                raw_img = image_prediction[0].unsqueeze(0).to(dtype) * 0.5 + 0.5
                img_mean = torch.tensor([0.485, 0.456, 0.406], dtype=raw_img.dtype).view(1, 3, 1, 1)
                img_std = torch.tensor([0.229, 0.224, 0.225], dtype=raw_img.dtype).view(1, 3, 1, 1)
                und_img = (raw_img - img_mean) / img_std
                c, h, w = und_img[0].shape
                ps = self.patch_size
                flatten_pixel_values = und_img[0].view(c, h // ps, ps, w // ps, ps).permute(1, 3, 0, 2, 4).reshape((h // ps) * (w // ps), c * ps ** 2)
                vit_embeds = self.extract_feature(flatten_pixel_values, grid_hw=gen_grid_hw[:1]).unsqueeze(0)
                img_end_embed = self.language_model.get_input_embeddings()(torch.tensor([[tokenizer.convert_tokens_to_ids(IMG_END_TOKEN)]]))
                inputs_embeds_img = torch.cat([vit_embeds, img_end_embed], dim=1)
                N_img_tokens = vit_embeds.shape[1]
                abs_pos_w, abs_pos_h = build_abs_positions_from_grid_hw(gen_grid_hw[:1] // 2)

                def append_image_to_cache(cache, t_idx):
                    past_len = cache.get_seq_length()
                    tgt_len = N_img_tokens + 1
                    t_indexes = torch.zeros(tgt_len, dtype=torch.long)
                    t_indexes[:N_img_tokens] = t_idx + 1
                    t_indexes[N_img_tokens] = t_idx + 2
                    h_indexes = torch.zeros(tgt_len, dtype=torch.long)
                    w_indexes = torch.zeros(tgt_len, dtype=torch.long)
                    h_indexes[:N_img_tokens] = abs_pos_h
                    w_indexes[:N_img_tokens] = abs_pos_w
                    mask = torch.zeros(1, 1, tgt_len, past_len + tgt_len)
                    mask[0, 0, :N_img_tokens, past_len + N_img_tokens] = float("-inf")
                    outputs = self.language_model(inputs_embeds=inputs_embeds_img, indexes=torch.stack([t_indexes, h_indexes, w_indexes], dim=0),
                                                  attention_mask={"full_attention": mask}, past_key_values=cache, use_cache=True)
                    return outputs, t_idx + 2

                outputs_cond, t_index_cond = append_image_to_cache(past_key_values_cond, t_index_cond)
                outputs_tu, t_index_tu = append_image_to_cache(past_key_values_tu, t_index_tu)
                next_token = greedy(outputs_cond.logits)
        return generated_text, generated_images
