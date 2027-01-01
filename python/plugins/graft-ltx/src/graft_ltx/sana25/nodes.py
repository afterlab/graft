"""SANA-Video 2.5 nodes: Load SANA-Video 2.5 model, Load SANA-Video 2.5 text encoder (the release's Qwen3-VL-4B folder), Text encode
(SANA-Video 2.5), Empty SANA-Video latent, SANA-Video prompt (the three sections from shots, speakers, lines, soundscape and
music) and Write SANA-Video prompt (the release's rewriter on an instruct model). Load VAE (family sana_video25) takes the LTX-2.5
video VAE and the MiniMax H3 audio VAE; the joint latent samples with the shared Sampler and splits with Split audio-video latent."""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit.descriptors import component, file_identity, handle
from graft_core.toolkit.sampling import with_hook
from graft_core.toolkit.text import generate_text, load_text_encoder, schedulable
from graft_core.toolkit.weights import WeightsFormatError, estimate_bytes, storage_dtype

from graft_ltx.sana25 import family as F
from graft_ltx.sana25 import loaders as L
from graft_ltx.sana25 import prompt as P
from graft_ltx.sana25 import sampler as S
from graft_ltx.sana25 import text as T

MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
TE_DTYPES = ["auto", "bf16", "fp16", "fp8_e4m3fn"]
TE_DEVICES = ["auto", "gpu", "stream", "cpu"]
_LICENCE = ("The few-step files (NVIDIA's and the ComfyUI repacks) are labelled with the MiniMax H3 Community License, which NVIDIA's docs "
            "name for the few-step model (not for the EU, the UK, South Korea or the US; permission needed above 20 million USD yearly revenue); "
            "the base file with Apache-2.0: docs/families/sana-video-2.5.md says why.")


@g.node(
    id="LoadSanaVideo25Model",
    version="1.0",
    title="Load SANA-Video 2.5 model",
    category="loaders/diffusion-model",
    keywords=["UNETLoader", "sana", "sana video", "sana-video 2.5", "nvidia", "video with sound", "text to video", "load diffusion model",
              "diffusion model loader", "load unet", "unet"],
    description="Load the SANA-Video 2.5 transformer (14.3B video and 2.6B audio towers) from its single file, as stored: NVIDIA's bf16 "
                "base and few-step files, and the ComfyUI repacks (int8, fp8 and the other quantised layouts Graft reads). The few-step "
                "model is told by its tensors and samples 8 or 4 steps without guidance; the base model 30 steps with its two-part "
                "guidance (Sampler cfg 6 for the video, audio 7). The node says which in its variant output. " + _LICENCE,
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", F.ARCH)),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the plain linear weights (auto: as the file; quantised files stay quantised). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>"), Out("variant", "String")],
    device="cpu",
    cache="memory",
)
def load_sana_video25(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    if weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"weight_dtype must be one of {WEIGHT_DTYPES} and memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = L.inspect(path)
    except (L.NotSanaVideo25, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    if info.disagrees:
        ctx.log.warning("%s: %s", name, info.disagrees)
    nbytes = estimate_bytes(path, storage_dtype(weight_dtype)) if not info.quant else path.stat().st_size
    desc = component(L.LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=F.ARCH,
                     nbytes=nbytes, variant=info.variant, sampling=F.sampling_block(info.variant), compute_dtype="bf16",
                     weight_dtype=weight_dtype, storage=info.storage, memory_mode=memory_mode)
    if info.variant == "base":
        desc = with_hook(desc, S.HOOK)
    desc = g.with_residency(desc, residency)
    cfg = info.config
    ctx.log.info("transformer %s: %s %s (by its tensors%s), video %d x %d, audio %d x %d, file storage %s%s, about %.2f GB", name, F.TITLE,
                 info.variant, f" and its {info.told}" if info.told else "", cfg.depth, cfg.hidden_size, cfg.audio.depth, cfg.audio.hidden_size,
                 info.storage, f" ({info.quant})" if info.quant else "", nbytes / 1e9)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(L.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=F.ARCH,
                   residency=residency)
    return {"model": handle(desc), "variant": info.variant}


@g.node(
    id="LoadSanaVideo25TextEncoder",
    version="1.0",
    title="Load SANA-Video 2.5 text encoder",
    category="loaders/text-encoders",
    keywords=["CLIPLoader", "sana", "sana video", "qwen3-vl", "qwen3-vl-4b", "text encoder folder"],
    description="Load SANA's Qwen3-VL-4B-Instruct as released: its Hugging Face folder (two safetensors shards, tokenizer and config). "
                "The language model only; six of its layers condition the video. A single-file Qwen3-VL-4B goes through Load text "
                "encoder with family sana_video25. weight_dtype fp8 halves its memory; residency unload_after_use frees it before "
                "the transformer loads.",
    inputs=[
        In("encoder", "ModelDir<text_encoder>", label="Text encoder", widget=g.w.model("text_encoder", T.SUBTYPE)),
        In("weight_dtype", "String", default="auto", choices=TE_DTYPES, advanced=True,
           description="Storage of the linear weights (auto: as the files, bf16). Compute is bf16."),
        In("device", "String", default="auto", choices=TE_DEVICES, advanced=True,
           description="auto: the accelerator when it fits the free memory, else the CPU; stream: offloaded layer by layer; cpu: never on the card."),
        g.residency_input(),
    ],
    outputs=[Out("clip", f"Clip<{F.ARCH}>", label="Text encoder")],
    device="cpu",
    cache="memory",
)
def load_sana_text_encoder(ctx: g.Context, *, encoder: g.ModelDirRef, weight_dtype: str, device: str, residency: str = "auto") -> dict:
    return {"clip": load_text_encoder(ctx, encoder, arch=F.ARCH, weight_dtype=weight_dtype, device=device, residency=residency, vision="off")}


@g.node(
    id="TextEncodeSanaVideo25",
    version="1.0",
    title="Text encode (SANA-Video 2.5)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "prompt", "positive prompt", "negative prompt", "sana", "sana video", "video with sound"],
    description="Encode a prompt for SANA-Video 2.5 with SANA's Qwen3-VL-4B (the release's template; six layers, 15360 features a token). "
                "The model reads three sections (integrated_multimodal_description, overall_soundscape, non_diegetic_music: SANA-Video "
                "prompt writes them); plain text becomes the description. At most 1024 tokens. The base model's negative is the empty "
                "prompt; the few-step model reads none.",
    type_params={"A": g.arch(bound=F.ARCH)},
    inputs=[
        In("clip", "Clip<A>", label="Text encoder"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
    ],
    outputs=[Out("conditioning", "Conditioning<A>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
@schedulable("text")
def text_encode_sana_video25(ctx: g.Context, *, clip: g.ModelHandle, text: str) -> dict:
    cond, _ = T.conditioning(ctx, clip, text, F.ARCH)
    return {"conditioning": cond}


@g.node(
    id="EmptySanaVideo25Latent",
    version="1.0",
    title="Empty SANA-Video latent",
    category="latent/empty",
    keywords=["empty latent", "sana", "sana video", "video with sound", "text to video", "EmptyLatentVideo"],
    description="A zero joint latent for SANA-Video 2.5: video of width x height (multiples of 32; 1344x768 or 768x1344 as released) "
                "for seconds x 24 + 1 frames (8n+1; the decoder drops the last), and 40 audio latents a second (stereo, 64 values). "
                "The release makes 5, 10 and 15 s.",
    type_params={"A": g.arch(bound=F.ARCH)},
    inputs=[
        In("width", "Int", default=F.WIDTH, min=32, max=4096, step=32),
        In("height", "Int", default=F.HEIGHT, min=32, max=4096, step=32),
        In("seconds", "Int", default=5, min=1, max=15, description="Clip length: 5, 10 or 15 as released."),
        In("batch", "Int", default=1, min=1, max=16),
    ],
    outputs=[Out("latent", f"Latent<{F.ARCH}>")],
    device="cpu",
)
def empty_sana_latent(ctx: g.Context, *, width: int, height: int, seconds: int, batch: int) -> dict:
    shapes = latent_shapes(int(width), int(height), int(seconds), int(batch))
    parts = {k: torch.zeros(s) for k, s in shapes.items()}
    ctx.log.info("SANA-Video 2.5: %dx%d, %d s: %d frames in %d latent frames, %d audio latents", width, height, seconds,
                 int(seconds) * F.FPS + 1, shapes["video"][2], shapes["audio"][2])
    return {"latent": g.LatentValue(samples=parts["video"], arch=F.ARCH, parts=parts, fps=float(F.FPS), sample_rate=F.SAMPLE_RATE)}


def latent_shapes(width: int, height: int, seconds: int, batch: int = 1) -> dict[str, tuple[int, ...]]:
    """The release's shapes: video `[B, 128, seconds * 24 / 8 + 1, H / 32, W / 32]`, audio `[B, 64, seconds * 40]`."""
    if width % F.SPATIAL or height % F.SPATIAL:
        raise g.UserError(f"SANA-Video 2.5 takes sides that are multiples of {F.SPATIAL}, not {width}x{height}")
    if seconds < 1:
        raise g.UserError("a SANA-Video 2.5 clip lasts at least 1 second")
    frames = seconds * F.FPS // F.TEMPORAL + 1
    return {"video": (batch, 128, frames, height // F.SPATIAL, width // F.SPATIAL),
            "audio": (batch, F.AUDIO_CHANNELS, int(seconds * F.AUDIO_RATE))}


def _lines(text: str, shots: int) -> list[list[P.Line]]:
    """`[shot] S<k>[ (Language)]: words` per line (shot defaults to 1)."""
    import re

    out: list[list[P.Line]] = [[] for _ in range(shots)]
    for raw in text.splitlines():
        if not raw.strip():
            continue
        m = re.fullmatch(r"\s*(?:(\d+)\s+)?S(\d+)\s*(?:\(([^)]*)\))?\s*:\s*(.+)", raw)
        if m is None:
            raise g.UserError(f"a line is written '[shot] S<n>[ (Language)]: words', e.g. '2 S1 (English): Hello.'; got {raw.strip()!r}")
        shot = int(m.group(1) or 1)
        if not 1 <= shot <= shots:
            raise g.UserError(f"a line of shot {shot}: there are {shots} shot(s)")
        out[shot - 1].append(P.Line(int(m.group(2)), m.group(4), m.group(3) or "English"))
    return out


@g.node(
    id="SanaVideoPrompt",
    version="1.0",
    title="SANA-Video prompt",
    category="text/combine",
    keywords=["sana", "sana video", "prompt", "dialogue", "speech", "soundscape", "music", "shots"],
    description="Write SANA-Video 2.5's three sections from parts: shots (one paragraph each: style, framing, subjects, action, camera; "
                "cuts at even times over the clip), the speakers' voices (one a line: S1, S2, ...), the spoken lines ('[shot] S<n>[ "
                "(Language)]: words'), the soundscape and the music (empty: N/A). Wire it into Text encode (SANA-Video 2.5).",
    inputs=[
        In("shots", "String", default="", multiline=True, widget=g.w.prompt(), description="One shot a paragraph (a blank line between)."),
        In("speakers", "String", default="", multiline=True, description="The voice of S1 on the first line, S2 on the second, ..."),
        In("lines", "String", default="", multiline=True, description="Spoken lines: '[shot] S<n>[ (Language)]: words'."),
        In("soundscape", "String", default="", multiline=True, description="Ambient and physical sounds."),
        In("music", "String", default="", multiline=True, description="Background score the characters cannot hear (empty: none)."),
        In("seconds", "Int", default=5, min=1, max=15, description="The clip's length (the times of the cuts)."),
    ],
    names_in=[],
    outputs=[Out("text", "String")],
    device="cpu",
)
def sana_video_prompt(ctx: g.Context, *, shots: str, speakers: str, lines: str, soundscape: str, music: str, seconds: int) -> dict:
    import re

    parts = [s.strip() for s in re.split(r"\n\s*\n", shots) if s.strip()]
    if not parts:
        raise g.UserError("describe at least one shot")
    voices = [v.strip() for v in speakers.splitlines() if v.strip()]
    cuts = [seconds * i / len(parts) for i in range(1, len(parts))]
    try:
        text = P.compose(parts, speakers=voices, lines=_lines(lines, len(parts)), cut_times=cuts, soundscape=soundscape, music=music)
    except ValueError as err:
        raise g.UserError(str(err)) from err
    return {"text": text}


@g.node(
    id="WriteSanaVideoPrompt",
    version="1.0",
    title="Write SANA-Video prompt",
    category="text/llm",
    keywords=["sana", "sana video", "prompt enhancer", "rewrite prompt", "expand prompt", "qwen3", "instruct"],
    description="Turn a short idea into SANA-Video 2.5's three sections with an instruct model, as the release's rewriter does (its "
                "instruction and example, greedy, at most 1024 new tokens). The release uses Qwen3-4B-Instruct-2507: load an instruct "
                "Qwen with Load LLM and wire it in. A prompt already in the three sections is only tidied.",
    inputs=[
        In("llm", "Opaque<graft.core.llm>", label="LLM", optional=True),
        In("idea", "String", default="", multiline=True, widget=g.w.prompt()),
        In("seconds", "Int", default=5, min=1, max=15, description="The clip's length, told to the model."),
    ],
    outputs=[Out("text", "String")],
    device="gpu",
    models=["llm"],
)
def write_sana_video_prompt(ctx: g.Context, *, idea: str, seconds: int, llm: g.ModelHandle | None = None) -> dict:
    if not idea.strip():
        raise g.UserError("write an idea")
    if P.parse(idea) is not None:
        return {"text": P.format_prompt(idea)}
    if llm is None:
        raise g.UserError("Write SANA-Video prompt needs an instruct model: load Qwen3-4B-Instruct-2507 (the release's rewriter) or another "
                          "instruct Qwen with Load LLM and wire it into llm")
    answer = generate_text(ctx, llm, user=P.rewrite_turn(idea, seconds), system=P.REWRITE_SYSTEM_PROMPT,
                           history=[(P.EXAMPLE_USER, P.EXAMPLE_ASSISTANT)], thinking=False,
                           sampling={"greedy": True, "max_new_tokens": P.MAX_NEW_TOKENS}, on_token=lambda t: ctx.stream("text", t))
    return {"text": P.read_answer(answer, idea)}
