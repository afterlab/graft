"""Writes tests/data/loxi_release_tiny.json from the release's own code (Soul-AILab/Loxi-Edit at 94e91ee5, Apache-2.0):
its WanModel of `wan/modules/model_loxiedit.py` with the tiny weights of loxi_tiny.py, run through the chunk loop of
`eval_loxi_edit.py` (its lines, the VAE left out: the driving and reference latents are given) for CHUNKS chunks on the CPU.

The release casts to bfloat16 by name inside its blocks and attention; this script reads those two files with `torch.bfloat16`
as `torch.float32`, so the reference runs in float32 and the comparison is exact to rounding. Nothing else is changed.

    python -I loxi_make_fixture.py <Loxi-Edit checkout> <output .json>
"""

import importlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

src, target = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

import loxi_tiny as tiny  # noqa: E402

work = Path(tempfile.mkdtemp())
pkg = work / "wan" / "modules"
pkg.mkdir(parents=True)
(work / "wan" / "__init__.py").write_text("")
(pkg / "__init__.py").write_text("")
shutil.copytree(src / "wan/modules/sla", pkg / "sla")
for name in ("model_loxiedit.py", "attention.py", "sla_attn.py"):
    text = (src / "wan/modules" / name).read_text()
    (pkg / name).write_text(text.replace("torch.bfloat16", "torch.float32") if name != "sla_attn.py" else text)
sys.path.insert(0, str(work))
release = importlib.import_module("wan.modules.model_loxiedit")

models = {}
for expert in tiny.EXPERTS:
    m = release.WanModel(model_type="t2v", **tiny.CONFIG).eval()
    m.load_state_dict(tiny.state(expert, m))
    models[expert] = m
wan_i2v_model_highnoise, wan_i2v_model_lownoise = models["high"], models["low"]
given = tiny.inputs()
context, ref_latent = given["context"], given["reference"]
height, width = tiny.HEIGHT, tiny.WIDTH
heads, head_dim, layers = tiny.CONFIG["num_heads"], tiny.CONFIG["dim"] // tiny.CONFIG["num_heads"], tiny.CONFIG["num_layers"]

# --- eval_loxi_edit.py, from `timesteps = ...` to the end of the chunk loop; 'cuda' read as the CPU, the cache sized by the tiny
# network (the release's 12 heads x 128 and 30 layers), get_cond_latent_chunk reading the given driving latents.
torch.manual_seed(tiny.SEED)
timesteps = [torch.tensor([_]).to('cpu', dtype=torch.float32) for _ in [1000.0000, 937.5000, 833.3333, 625.0000, 0.0]]
kv_cache = {
    i: {
        layer_id: {
            'k': torch.zeros([1, (height // 16) * (width // 16) * 8, heads, head_dim], dtype=torch.float32),
            'v': torch.zeros([1, (height // 16) * (width // 16) * 8, heads, head_dim], dtype=torch.float32),
        }
        for layer_id in range(layers)
    } for i in range(len(timesteps) - 1)
}
h, w = height // 16, width // 16
frame_len = h * w
c = head_dim // 2
visual_id_freqs = wan_i2v_model_lownoise.visual_id_freqs.clone().detach()
freqs = wan_i2v_model_lownoise.freqs.clone().detach()
freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
freqs = torch.cat([
    freqs[0][:6].view(6, 1, 1, -1).expand(6, h, w, -1),
    freqs[1][:h].view(1, h, 1, -1).expand(6, h, w, -1),
    freqs[2][:w].view(1, 1, w, -1).expand(6, h, w, -1)
], dim=-1).reshape(6 * h * w, 1, -1)
freqs_ref = freqs * visual_id_freqs[1:2].view(1, 1, -1)
freqs_img = freqs[:frame_len] * visual_id_freqs[2:3].view(1, 1, -1)


def get_cond_latent_chunk(start_idx, f):
    return given["driving"][:, start_idx:start_idx + f]


out = {}
for chunk_id in range(tiny.CHUNKS):
    with torch.no_grad():
        start_idx = 0 if chunk_id == 0 else chunk_id + 1
        f = 2 if start_idx == 0 else 1
        noise = torch.randn(16, f, height // 8, width // 8, dtype=torch.float32)
        latent = noise
        if start_idx == 0:
            cond_latent_chunk = get_cond_latent_chunk(start_idx, f)
            input_tensor = torch.concat([ref_latent, noise, cond_latent_chunk], dim=1)
            freqs_k = torch.cat([
                freqs_img,
                freqs[start_idx * frame_len: (start_idx + f) * frame_len],
                freqs_ref[start_idx * frame_len: (start_idx + f) * frame_len],
            ], dim=0)
            qk_freqs = {'q': freqs_k, 'k': freqs_k}
        else:
            cond_latent_chunk = get_cond_latent_chunk(start_idx, f)
            input_tensor = torch.concat([noise, cond_latent_chunk], dim=1)
            if start_idx <= 5:
                rope_idx = min(start_idx, 5)
                freqs_q = torch.cat([
                    freqs[rope_idx * frame_len: (rope_idx + f) * frame_len],
                    freqs_ref[rope_idx * frame_len: (rope_idx + f) * frame_len],
                ], dim=0)
                freqs_k = torch.cat([
                    freqs_img,
                    freqs[: (rope_idx + f) * frame_len],
                    freqs_ref[rope_idx * frame_len: (rope_idx + f) * frame_len],
                ], dim=0)
                qk_freqs = {'q': freqs_q, 'k': freqs_k}

        for i in range(len(timesteps) - 1):
            timestep = timesteps[i]
            wan_i2v_model = wan_i2v_model_highnoise if timestep[0] >= 834 else wan_i2v_model_lownoise
            if chunk_id == 0:
                input_tensor[:, 1: 1 + latent.size(1)].copy_(latent)
            else:
                input_tensor[:, : latent.size(1)].copy_(latent)
            noise_pred = \
            wan_i2v_model(x=input_tensor.unsqueeze(0), t=timestep, context=context, start_idx=min(start_idx, 6),
                          qk_freqs=qk_freqs, kv_cache=kv_cache[i])[0]
            if i in [1, 3]:
                start = (height // 16) * (width // 16) * 2
                for layer_id, cache in kv_cache[i].items():
                    for key in ('k', 'v'):
                        kv_cache[i-1][layer_id][key][:, start:].copy_(cache[key][:, start:])

            noise_pred = noise_pred[:, 1: 1 + latent.size(1)] if start_idx == 0 else noise_pred[:, : latent.size(1)]

            x0_pred = latent + (-noise_pred) * (timesteps[i][0] / 1000 - 0.0)
            latent = (1 - timesteps[i + 1][0] / 1000) * x0_pred + torch.randn_like(x0_pred) * (
                        timesteps[i + 1][0] / 1000)
        out[f"latent.{chunk_id}"] = latent.tolist()
# --- end of the release's lines
for step in range(len(timesteps) - 1):
    out[f"cache.{step}.k"] = tiny.summary(torch.stack([kv_cache[step][layer]["k"] for layer in range(layers)]))
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
shutil.rmtree(work)
print("wrote", target, sorted(out))
