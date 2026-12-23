"""MiniMax H3 Ref2VA (reference to video with sound): the reference list, its normalisation, the presentation the
Qwen3-VL conditioner reads and the packed layout of the transformer call.

A request conditions on up to 12 references in a semantic order: at most 9 pictures, 3 videos (each with its own
soundtrack, optional) and 3 audio clips (never alone). The order labels them in the prompt (`<Picture i>`, `<Video k>`,
`<Audio j>`, numbered per modality; a video's soundtrack is labelled `<Audio j>` just before its `<Video k>`) and
advances the shared audio/video rotary clock, so another order is another request.

Normalisation (diffusers `MiniMaxH3Ref2VASetupStep`): a picture is resized (Lanczos) to a short edge of 2048, both sides
rounded to 32, whatever the canvas (1:4 to 4:1), or, with `picture_area`, only shrunk to the clip's own pixel area: on a
canvas below the release's 768 a 2048 picture has several times the rows of the clip and takes over its first frames; a video goes onto 24 fps by dropping and repeating whole frames, is cut to
the generated frame count and put (Lanczos) on the H3 canvas of its own aspect; a soundtrack or audio clip is cut to the
generated duration at its own rate, made stereo and resampled to 32 kHz (Graft's windowed-sinc resampler, torchaudio's
default kernel; the reference uses torchaudio itself).

Presentation (`MiniMaxH3Ref2VATextEncoderStep`): per reference its label, then for a picture one vision block, for a
video one `"<t seconds>"` label and vision block per merged frame pair of the frames read at 2 fps; the prompt last;
vision blocks tagged video (0), the rest text (1). Pictures and videos go through Qwen3-VL's image and video processors
(the videos already sampled). Audio never reaches the conditioner.

Latents (`MiniMaxH3Ref2VAReferenceEncoderStep`): pictures and videos through the video VAE (sampled posterior, float16,
the keyframe recipe; a video cut down to 17n+5 frames), sound through the audio VAE (posterior mean, normalised). They ride
on the conditioning as references in packed order (`REF_*` descriptions).

Layout (`MiniMaxH3Ref2VAPrepareLayoutStep`, `MiniMaxH3SetTimestepsStep`): diffusers packs `[text | reference blocks |
target audio | target video]`; Graft's network takes `[text | reference video rows | reference audio rows, target audio |
target video]` (`minimax_dit.network`): the same rows with the same positions, tags and timesteps in another order
(full self-attention, so the outputs are the same up to summation order). Rotary time starts after the text; a picture
takes one unit, an audio clip its latent count, a video (with its soundtrack on the same origin) the larger of its
soundtrack's latent count and its frames' span; the generated audio and video start where the references end. Visual
reference rows are noised to t = 0.999 and held at max(t, 0.999), reference sound rows stay clean (t = 1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import graft as g
import numpy as np
import torch

from graft_core.families.h3 import config as C

KIND = "graft.core.h3_references"
KINDS = ("image", "video", "audio")
MAX_IMAGES, MAX_VIDEOS, MAX_AUDIOS, MAX_REFERENCES = 9, 3, 3, 12
IMAGE_SHORT_EDGE = 2048  # a picture's own encode size, whatever the canvas
VIDEO_SAMPLE_FPS = 2.0  # the rate the conditioner reads a reference video at
VIDEO_MIN_FRAMES = C.MIN_FRAMES  # 17n+5 with n = 1: the shortest video the VAE encodes without padding
VIDEO_SECONDS = (2.0, 15.0)  # what the release documents per video and in total (shorter ones run, unconfirmed)
# Reference descriptions on the conditioning, in packed order (a video's soundtrack right before its video).
REF_IMAGE, REF_VIDEO, REF_AUDIO, REF_SOUND = "ref image", "ref video", "ref audio", "ref video sound"
REF_DESCS = (REF_IMAGE, REF_VIDEO, REF_AUDIO, REF_SOUND)


@dataclass(frozen=True)
class Ref:
    """One reference of a Ref2VA prompt: a picture, a video (with its sound) or an audio clip."""

    kind: str  # image | video | audio
    pixels: torch.Tensor | None = None  # image [1, H, W, 3] / video [F, H, W, 3], float 0..1
    fps: float | None = None  # video only
    audio: torch.Tensor | None = None  # [C, S] float -1..1 (an audio clip, or a video's soundtrack)
    sample_rate: int | None = None

    @property
    def has_audio(self) -> bool:
        return self.audio is not None


@g.opaque(KIND)
@dataclass(frozen=True)
class H3References:
    """The ordered Ref2VA references; crosses processes as tensors plus JSON."""

    items: tuple[Ref, ...] = ()

    def add(self, ref: Ref) -> "H3References":
        if ref.kind not in KINDS:
            raise g.UserError(f"a MiniMax H3 reference is an image, a video or audio, got {ref.kind!r}")
        items = (*self.items, ref)
        kinds = [r.kind for r in items]
        for kind, limit in (("image", MAX_IMAGES), ("video", MAX_VIDEOS), ("audio", MAX_AUDIOS)):
            if kinds.count(kind) > limit:
                raise g.UserError(f"MiniMax H3 takes at most {limit} {kind} references, this would be {kinds.count(kind)}")
        if len(items) > MAX_REFERENCES:
            raise g.UserError(f"MiniMax H3 takes at most {MAX_REFERENCES} references in all, this would be {len(items)}")
        return H3References(items)

    def to_bundle(self) -> tuple[dict[str, Any], dict[str, Any]]:
        tensors: dict[str, Any] = {}
        meta = []
        for i, r in enumerate(self.items):
            if r.pixels is not None:
                tensors[f"pixels.{i}"] = r.pixels.contiguous()
            if r.audio is not None:
                tensors[f"audio.{i}"] = r.audio.contiguous()
            meta.append({"kind": r.kind, "fps": r.fps, "sample_rate": r.sample_rate})
        return tensors, {"items": meta}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "H3References":
        try:
            items = tuple(Ref(str(m["kind"]), tensors.get(f"pixels.{n}"), None if m.get("fps") is None else float(m["fps"]),
                              tensors.get(f"audio.{n}"), None if m.get("sample_rate") is None else int(m["sample_rate"]))
                          for n, m in enumerate(meta["items"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("MiniMax H3 references need items [{kind, fps, sample_rate}] with pixels.<n> / audio.<n> tensors") from exc
        return cls(items)


# -- normalisation (MiniMaxH3Ref2VASetupStep) -------------------------------------------------------------------------


def uint8_frames(pixels: torch.Tensor) -> np.ndarray:
    """[F, H, W, C] float 0..1 -> uint8 RGB (round half to even, as the reference's numpy rounding)."""
    arr = pixels[..., :3].detach().float().cpu().numpy()
    return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)


def image_size(width: int, height: int, short_edge: int = IMAGE_SHORT_EDGE, multiple: int = C.CANVAS_MULTIPLE,
               area: int | None = None) -> tuple[int, int]:
    """(width, height) a picture reference is encoded at: the release's short edge, or shrunk to `area` pixels."""
    if width > 4 * height or height > 4 * width:
        raise g.UserError(f"a MiniMax H3 picture reference is within 1:4 and 4:1, got {width}x{height}")
    scale = short_edge / min(width, height) if area is None else min(1.0, math.sqrt(area / (width * height)))
    return max(multiple, round(width * scale / multiple) * multiple), max(multiple, round(height * scale / multiple) * multiple)


def normalize_image(pixels: torch.Tensor, area: int | None = None) -> Any:
    """A picture [H, W, 3] (float 0..1) -> PIL RGB at its encode size (Lanczos)."""
    from PIL import Image

    pic = Image.fromarray(uint8_frames(pixels[None])[0])
    size = image_size(*pic.size, area=area)
    return pic if pic.size == size else pic.resize(size, Image.Resampling.LANCZOS)


def normalize_video(frames: np.ndarray, fps: float, num_frames: int) -> np.ndarray:
    """uint8 [F, H, W, 3] at `fps` -> 24 fps (whole frames held to the next slot), cut to `num_frames`, on the H3 canvas of
    its own aspect (Lanczos)."""
    from PIL import Image

    from graft_core.text.vision.resize import h3_canvas

    if fps <= 0:
        raise g.UserError(f"a reference video needs a positive frame rate, got {fps}")
    if fps != C.FPS:
        scale = C.FPS / fps
        slots = np.floor(np.arange(frames.shape[0]) * scale + 0.5).astype(np.int64)
        frames = np.repeat(frames, np.diff(slots, append=math.floor(frames.shape[0] * scale + 0.5)), axis=0)
    frames = frames[:num_frames]
    try:
        height, width = h3_canvas(frames.shape[2], frames.shape[1])
    except ValueError as err:
        raise g.UserError(str(err)) from err
    if frames.shape[1:3] == (height, width):
        return frames
    return np.stack([np.asarray(Image.fromarray(f).resize((width, height), Image.Resampling.LANCZOS)) for f in frames])


def normalize_audio(waveform: torch.Tensor, sample_rate: int, seconds: float) -> torch.Tensor:
    """[C, S] (mono or stereo) at `sample_rate` -> stereo [2, S'] at 32 kHz, cut to `seconds` first (at its own rate)."""
    from graft_core.audio.dsp import resample
    from graft_core.families.h3.audio_vae import SAMPLE_RATE

    wave = torch.as_tensor(waveform)
    if wave.ndim == 3:
        wave = wave[0]
    if wave.ndim != 2 or wave.shape[0] not in (1, 2):
        raise g.UserError(f"a MiniMax H3 sound reference is mono or stereo, got shape {tuple(wave.shape)}")
    wave = wave.to(torch.float32)[:, :int(seconds * sample_rate)]
    if wave.shape[0] != C.STEREO:
        wave = wave.expand(C.STEREO, -1).contiguous()
    return wave if int(sample_rate) == SAMPLE_RATE else resample(wave, int(sample_rate), SAMPLE_RATE)


@dataclass(frozen=True)
class Normalized:
    kind: str
    image: Any = None  # PIL (image)
    frames: np.ndarray | None = None  # uint8 [F, H, W, 3] at 24 fps (video)
    audio: torch.Tensor | None = None  # [2, S] at 32 kHz

    @property
    def has_audio(self) -> bool:
        return self.audio is not None


def normalize(refs: H3References, num_frames: int, log: Any = None, picture_area: int | None = None) -> list[Normalized]:
    """The references on H3's own rates and sizes for a clip of `num_frames` (17n+5) frames, in packed order."""
    items = list(refs.items)
    if not items:
        raise g.UserError("Ref2VA needs at least one reference (text only is T2VA: Text encode (MiniMax H3))")
    if {r.kind for r in items} == {"audio"}:
        raise g.UserError("an audio reference needs at least one picture or video reference beside it")
    seconds = num_frames / C.FPS
    out, video_seconds = [], 0.0
    for n, r in enumerate(items, start=1):
        audio = None if r.audio is None else normalize_audio(r.audio, int(r.sample_rate or 32000), seconds)
        if r.kind == "image":
            if r.pixels is None:
                raise g.UserError(f"reference {n} is a picture without pixels")
            out.append(Normalized("image", image=normalize_image(r.pixels[0], picture_area)))
        elif r.kind == "video":
            if r.pixels is None or r.pixels.ndim != 4:
                raise g.UserError(f"reference {n} is a video without frames [F, H, W, 3]")
            frames = normalize_video(uint8_frames(r.pixels), float(r.fps or C.FPS), num_frames)
            if frames.shape[0] < VIDEO_MIN_FRAMES:
                raise g.UserError(f"reference {n}: a MiniMax H3 reference video runs at least {VIDEO_MIN_FRAMES} frames at 24 fps "
                                  f"({VIDEO_MIN_FRAMES / C.FPS:.2f} s), got {frames.shape[0]}")
            video_seconds += frames.shape[0] / C.FPS
            if log is not None and frames.shape[0] / C.FPS < VIDEO_SECONDS[0]:
                log.warning("reference %d: %.2f s of video; MiniMax H3 documents 2 to 15 s per reference video", n, frames.shape[0] / C.FPS)
            out.append(Normalized("video", frames=frames, audio=audio))
        else:
            if audio is None:
                raise g.UserError(f"reference {n} is audio without a waveform")
            out.append(Normalized("audio", audio=audio))
    if log is not None and video_seconds > VIDEO_SECONDS[1]:
        log.warning("%.1f s of reference video in all (cut to the clip's length); MiniMax H3 documents up to 15 s in total", video_seconds)
    return out


# -- presentation (MiniMaxH3Ref2VATextEncoderStep) -------------------------------------------------------------------


def presentation(tok: Any, prompt: str, refs: list[Any], image_tokens: list[int], video_block_tokens: list[int],
                 video_stamps: list[list[float]], text_tag: int = 1, video_tag: int = 0) -> tuple[list[int], list[int]]:
    """Token ids and modality tags of the Ref2VA presentation (`refs` need `kind` and `has_audio`)."""
    ids: list[int] = []
    tags: list[int] = []

    def text(value: str) -> None:
        words = tok(value, add_special_tokens=False)["input_ids"]
        ids.extend(words)
        tags.extend([text_tag] * len(words))

    def vision(pad: str, n: int) -> None:
        block = [tok.convert_tokens_to_ids("<|vision_start|>")] + [tok.convert_tokens_to_ids(pad)] * n + [tok.convert_tokens_to_ids("<|vision_end|>")]
        ids.extend(block)
        tags.extend([video_tag] * len(block))

    counts = {"image": 0, "video": 0, "audio": 0}
    for r in refs:
        if r.has_audio:
            counts["audio"] += 1
            text(f"<Audio {counts['audio']}>: ")
        if r.kind == "image":
            counts["image"] += 1
            text(f"<Picture {counts['image']}>: ")
            vision("<|image_pad|>", image_tokens[counts["image"] - 1])
        elif r.kind == "video":
            counts["video"] += 1
            text(f"<Video {counts['video']}>: ")
            for stamp in video_stamps[counts["video"] - 1]:
                text(f"<{stamp:.1f} seconds>")  # "{:.1f}" rounds half to even, as the release
                vision("<|video_pad|>", video_block_tokens[counts["video"] - 1])
    text(prompt)
    return ids, tags


def vision_features(family: str, refs: list[Normalized]) -> tuple[dict[str, Any], list[int], list[int], list[list[float]]]:
    """The conditioner's vision tensors (pictures and videos batched per modality, in order), the tokens of every picture
    block, the tokens per block of every video and the block timestamps of every video."""
    from graft_core.text import api
    from graft_core.text.vision.processing import merge_size, video_processor
    from graft_core.text.vision.resize import h3_video_frames

    merge = merge_size(family) ** 2
    images = [r.image for r in refs if r.kind == "image"]
    videos = [r.frames for r in refs if r.kind == "video"]
    sampled, stamps = [], []
    if videos:
        patch = int(video_processor(family).temporal_patch_size)
        for frames in videos:
            try:
                picked, blocks = h3_video_frames(list(frames), float(C.FPS), VIDEO_SAMPLE_FPS, patch)
            except ValueError as err:
                raise g.UserError(str(err)) from err
            sampled.append(np.stack(picked))
            stamps.append(blocks)
    vision = api.vision_inputs(family, images=images or None, videos=sampled or None)
    image_tokens = [int(grid.prod()) // merge for grid in vision.get("image_grid_thw", [])]
    block_tokens = []
    for blocks, grid in zip(stamps, vision.get("video_grid_thw", [])):
        if int(grid[0]) != len(blocks):
            raise g.UserError(f"the vision processor merged a reference video into {int(grid[0])} blocks, H3 labels {len(blocks)}")
        block_tokens.append(int(grid[1]) * int(grid[2]) // merge)
    return vision, image_tokens, block_tokens, stamps


def video_encode_frames(n: int) -> int:
    """The 17n+5 frame count a reference video is cut down to for the VAE."""
    return max(1, (n - C.LATENTS_PER_CHUNK) // C.FRAMES_PER_CHUNK) * C.FRAMES_PER_CHUNK + C.LATENTS_PER_CHUNK


# -- layout (MiniMaxH3Ref2VAPrepareLayoutStep, MiniMaxH3SetTimestepsStep) --------------------------------------------


@dataclass(frozen=True)
class Block:
    kind: str  # image | video | audio (a clip of its own) | sound (the soundtrack of the next video block)
    frames: int = 0  # latent frames (image 1, video T)
    height: int = 0  # latent height / width
    width: int = 0
    latents: int = 0  # audio latents per channel (audio / sound)


def blocks_of(descs: list[str], latents: list[torch.Tensor]) -> list[Block]:
    """Layout blocks from the conditioning's references (desc, latent) in packed order."""
    out = []
    for i, (desc, lat) in enumerate(zip(descs, latents)):
        if desc in (REF_IMAGE, REF_VIDEO):
            v = lat.unsqueeze(2) if lat.ndim == 4 else lat
            if v.ndim != 5 or v.shape[1] != C.LATENT_CHANNELS or v.shape[-2] % C.PATCH or v.shape[-1] % C.PATCH:
                raise ValueError(f"a MiniMax H3 visual reference is a [1, 24, T, h, w] latent with even sides, got {tuple(lat.shape)}")
            out.append(Block("image" if desc == REF_IMAGE else "video", int(v.shape[2]), int(v.shape[-2]), int(v.shape[-1])))
        elif desc in (REF_AUDIO, REF_SOUND):
            if lat.ndim != 3 or lat.shape[1] != C.STEREO * C.AUDIO_CHANNELS:
                raise ValueError(f"a MiniMax H3 sound reference is a [1, 64, L] latent, got {tuple(lat.shape)}")
            if desc == REF_SOUND and (i + 1 >= len(descs) or descs[i + 1] != REF_VIDEO):
                raise ValueError("a reference video's soundtrack comes right before its video")
            out.append(Block("audio" if desc == REF_AUDIO else "sound", latents=int(lat.shape[-1])))
        else:
            raise ValueError(f"unknown MiniMax H3 reference {desc!r}")
    return out


def _audio_positions(n: int, origin: float, width: torch.Tensor) -> torch.Tensor:
    p = torch.zeros(C.STEREO * n, 3, dtype=torch.float64)
    p[:, 0] = (origin + torch.arange(n, dtype=torch.float64)).repeat(C.STEREO)
    p[:n, 2], p[n:, 2] = float(width[0]), float(width[-1])
    return p


def _video_positions(frames: int, h: int, w: int, origin: float) -> torch.Tensor:
    from graft_core.families.h3.adapter import frame_grid, frame_times

    grid, _ = frame_grid(h, w)
    p = torch.empty(frames, grid.shape[0], 3, dtype=torch.float64)
    p[:, :, 0] = frame_times(frames, origin)[:, None]
    p[:, :, 1:] = grid[None]
    return p.reshape(-1, 3)


def positions(text_len: int, blocks: list[Block], frames: int, h: int, w: int, n_audio: int,
              anchors: tuple[str, ...] = ()) -> tuple[torch.Tensor, int, int]:
    """[S, 3] float64 positions in Graft's order [text | keyframe rows | reference video rows | reference audio rows | 2 x n_audio
    target audio rows | target video rows], and the condition video rows (keyframes and references) and reference audio row
    counts. A keyframe (`anchors`: "first" / "last", frame guides) is one latent frame on the target's grid at the target clip's
    rotary time of its frame (the origin after the references, + 5/3 per pixel frame), as MiniMax H3's guides are placed."""
    from graft_core.families.h3.adapter import ANCHORS, frame_grid, last_anchor_time

    _, target_width = frame_grid(h, w)
    text = torch.zeros(text_len, 3, dtype=torch.float64)
    text[:, 0] = torch.arange(text_len, dtype=torch.float64)
    vis, snd = [], []
    clock = float(text_len)
    pending = 0
    for b in blocks:
        if b.kind == "image":
            grid, _ = frame_grid(b.height, b.width)
            p = torch.empty(grid.shape[0], 3, dtype=torch.float64)
            p[:, 0], p[:, 1:] = clock, grid
            vis.append(p)
            clock += 1.0  # a picture takes one integer rotary slot
        elif b.kind == "audio":
            snd.append(_audio_positions(b.latents, clock, target_width))
            clock += float(b.latents)
        elif b.kind == "sound":
            pending = b.latents
        else:  # video, its soundtrack (if any) on the same origin, pinned to the video's own width axis
            _, width = frame_grid(b.height, b.width)
            if pending:
                snd.append(_audio_positions(pending, clock, width))
            vis.append(_video_positions(b.frames, b.height, b.width, clock))
            span = sum(C.ROPE_FRAME_RESCALE * C.ROPE_FRAMES_PER_LATENT[i % len(C.ROPE_FRAMES_PER_LATENT)] for i in range(b.frames))
            clock += max(float(pending), span)  # summed sequentially in float64, as the release
            pending = 0
    keys = []
    for anchor in anchors:
        if anchor not in ANCHORS:
            raise ValueError(f"a MiniMax H3 keyframe is anchored 'first' or 'last', got {anchor!r}")
        grid, _ = frame_grid(h, w)
        p = torch.empty(grid.shape[0], 3, dtype=torch.float64)
        p[:, 0] = clock if anchor == "first" else clock + last_anchor_time(frames, 0)
        p[:, 1:] = grid
        keys.append(p)
    n_vis = sum(p.shape[0] for p in (*keys, *vis))
    n_snd = sum(p.shape[0] for p in snd)
    out = torch.cat([text, *keys, *vis, *snd, _audio_positions(n_audio, clock, target_width), _video_positions(frames, h, w, clock)])
    return out, n_vis, n_snd


def row_timesteps(text_len: int, n_ref_video: int, n_ref_audio: int, n_audio: int, n_video: int, t_video: float,
                  t_audio: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Distinct timesteps (sorted) and every row's index, in Graft's order: text and target video at t_video, reference
    video rows at max(t_video, 0.999), reference sound at 1 (clean), target audio at t_audio."""
    row_t = torch.full((text_len + n_ref_video + n_ref_audio + n_audio + n_video,), float(t_video), dtype=torch.float32)
    a = text_len + n_ref_video
    row_t[text_len:a] = max(float(t_video), C.KEYFRAME_T)
    row_t[a:a + n_ref_audio] = 1.0
    row_t[a + n_ref_audio:a + n_ref_audio + n_audio] = float(t_audio)
    return torch.unique(row_t, sorted=True, return_inverse=True)
