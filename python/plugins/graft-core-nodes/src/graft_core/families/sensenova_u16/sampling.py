"""The SenseNova U1.6 loops (the release's `t2i_generate`, `it2i_generate` and `interleave_gen`, modeling_neo_chat.py;
SOURCE.md): a prefix through the understanding weights fills a KV cache per guidance branch, then each step reads the
picture being made (the generation vision embedding plus the timestep and noise-scale embeddings) through the generation
weights against those caches, and the pixel head predicts the clean picture x. The update is euler on
v = (x - z) / max(1 - t, t_eps) at the times of core's `uniform` scheduler with the release's shift (t = 1 - sigma).

Guidance as released: text to image u + s (c - u) with u the empty user turn; editing and the interleaved loop with the
text and the image scales (`cfg`, `image_cfg`): c only at 1 / 1, i + s (c - i) at image 1, u + s (c - u) when equal, else
u + s (c - i) + s_img (i - u), where i holds the pictures without the instruction and u nothing.

The state is float32 (the release keeps it in bf16); the network runs in the model's compute dtype. The noise is Graft's
seeded noise (`noise(seed, shape)`), so a seed does not give the release's own picture.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from graft_core.families.sensenova_u16 import config as C
from graft_core.families.sensenova_u16 import conversation as T
from graft_core.families.sensenova_u16.network import Cache, SenseNovaU16, block_causal, grid_positions
from graft_core.sampling.cfg import cfg_mix

Noise = Callable[[int, tuple[int, ...]], torch.Tensor]  # (seed, shape) -> float32 standard normal
Step = Callable[[int, int, torch.Tensor], None]  # (step, steps, picture [1, 3, H, W] in -1..1) after every step


def times(steps: int, shift: float) -> torch.Tensor:
    """The model times t (0 noise -> 1 clean) of `steps` steps: 1 - sigma of core's `uniform` scheduler at the sigma shift."""
    from graft_core.sampling.model_sampling import FlowSchedule
    from graft_core.sampling.schedulers import make_sigmas

    return 1.0 - make_sigmas(FlowSchedule(None, shift=float(shift)), "uniform", int(steps)).double()


# -- pictures as the model reads them -------------------------------------------------------------------------

def patchify(images: torch.Tensor, p: int, channel_first: bool = False) -> torch.Tensor:
    """[N, 3, H, W] -> [N, (H / p)(W / p), p p 3] row-major, channels last in a patch (first with `channel_first`)."""
    n, _, h, w = images.shape
    x = images.reshape(n, 3, h // p, p, w // p, p)
    x = x.permute(0, 2, 4, 1, 3, 5) if channel_first else x.permute(0, 2, 4, 3, 5, 1)
    return x.reshape(n, (h // p) * (w // p), p * p * 3)


def unpatchify(x: torch.Tensor, p: int, height: int, width: int) -> torch.Tensor:
    n = x.shape[0]
    h, w = height // p, width // p
    return x.reshape(n, h, w, p, p, 3).permute(0, 5, 1, 3, 2, 4).reshape(n, 3, h * p, w * p)


def normalized(rgb: torch.Tensor) -> torch.Tensor:
    """[3, H, W] in 0..1 -> ImageNet-normalised (the understanding embedding's input)."""
    mean = torch.tensor(C.IMAGENET_MEAN, dtype=rgb.dtype, device=rgb.device).view(3, 1, 1)
    std = torch.tensor(C.IMAGENET_STD, dtype=rgb.dtype, device=rgb.device).view(3, 1, 1)
    return (rgb - mean) / std


@dataclass
class Picture:
    """An input picture: its ImageNet-normalised patches [gh gw, 3 x 16 x 16] and its 16-pixel grid."""

    patches: torch.Tensor
    grid: tuple[int, int]

    @property
    def tokens(self) -> int:
        return (self.grid[0] // C.MERGE) * (self.grid[1] // C.MERGE)

    @staticmethod
    def of(rgb: torch.Tensor) -> Picture:
        """`rgb` [3, H, W] in 0..1, sides multiples of 32 (normalised in its own dtype)."""
        h, w = rgb.shape[1:]
        x = normalized(rgb)
        gh, gw = h // C.PATCH, w // C.PATCH
        patches = x.view(3, gh, C.PATCH, gw, C.PATCH).permute(1, 3, 0, 2, 4).reshape(gh * gw, 3 * C.PATCH * C.PATCH)
        return Picture(patches, (gh, gw))


# -- prefixes ---------------------------------------------------------------------------------------------------

@dataclass
class Branch:
    """One guidance branch: its cache and the t index of its last token."""

    cache: Cache
    last: int
    logits: torch.Tensor | None = None


@dataclass
class Model:
    net: SenseNovaU16
    tokenizer: Any
    device: torch.device
    check: Callable[[], None] = field(default=lambda: None)

    def ids(self, text: str) -> torch.Tensor:
        return torch.tensor([self.tokenizer(text)["input_ids"]], dtype=torch.long, device=self.device)

    def token(self, name: str) -> int:
        return int(self.tokenizer.convert_tokens_to_ids(name))

    def positions(self, ids: torch.Tensor, pictures: list[Picture]) -> torch.Tensor:
        """The release's `get_thw_indexes`: [3, S] t, h, w; picture tokens share the t index after their `<img>` and take
        their row and column on the token grid."""
        row = ids[0]
        start = torch.cat((torch.zeros(1, dtype=torch.long, device=row.device), (row == self.token(C.IMG_START)).long()))[:-1]
        context = row == self.token(C.IMG_CONTEXT)
        t = (start + (~context).long()).cumsum(0) - 1
        h, w = torch.zeros_like(t), torch.zeros_like(t)
        if pictures:
            cols, rows = grid_positions([(p.grid[0] // C.MERGE, p.grid[1] // C.MERGE) for p in pictures], row.device)
            h[context], w[context] = rows, cols
        return torch.stack((t, h, w))

    def prefix(self, text: str, pictures: list[Picture] = (), *, logits: bool = False) -> Branch:
        """A query through the understanding weights into a new cache (block-causal); its pictures' tokens are their
        understanding embeddings."""
        ids = self.ids(text)
        x = self.net.embed(ids)
        context = ids[0] == self.token(C.IMG_CONTEXT)
        if pictures:
            seen = self.net.see(torch.cat([p.patches for p in pictures]).to(self.device), [p.grid for p in pictures])
            if int(context.sum()) != seen.shape[0]:
                raise ValueError(f"{int(context.sum())} picture tokens in the text, {seen.shape[0]} from the pictures")
            x = x.clone()
            x[0, context] = seen.to(x.dtype)
        idx = self.positions(ids, list(pictures))
        cache = Cache(self.net.cfg.layers)
        hidden = self.net.run(x, idx, gen=False, caches=[cache], update=True, mask=block_causal(idx[0]), check=self.check)
        return Branch(cache, int(idx[0].max()), self.net.logits(hidden[:, -1:]) if logits else None)

    def append(self, branch: Branch, x: torch.Tensor, idx: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """More understanding tokens [1, S, hidden] at `idx` into a branch's cache; the logits of the last one."""
        hidden = self.net.run(x, idx, gen=False, caches=[branch.cache], update=True, mask=mask, check=self.check)
        branch.logits = self.net.logits(hidden[:, -1:])
        branch.last = int(idx[0].max())
        return branch.logits

    def append_token(self, branch: Branch, token: int) -> torch.Tensor:
        """One text token after the cache (t = last + 1), as the release's decoding step."""
        ids = torch.tensor([[token]], dtype=torch.long, device=self.device)
        idx = torch.tensor([[branch.last + 1], [0], [0]], dtype=torch.long, device=self.device)
        return self.append(branch, self.net.embed(ids), idx, None)

    def append_picture(self, branch: Branch, picture: torch.Tensor) -> torch.Tensor:
        """A picture the model made ([1, 3, H, W] in -1..1), read back through the understanding embedding, and `</img>`:
        the picture's tokens at t = last + 1 see each other but not `</img>` (t = last + 2), as the release appends it."""
        pic = Picture.of(picture[0].to(self.net.dtype) * 0.5 + 0.5)
        seen = self.net.see(pic.patches.to(self.device), [pic.grid])
        end = self.net.embed(torch.tensor([[self.token(C.IMG_END)]], dtype=torch.long, device=self.device))
        x = torch.cat((seen[None].to(end.dtype), end), dim=1)
        n = seen.shape[0]
        cols, rows = grid_positions([(pic.grid[0] // C.MERGE, pic.grid[1] // C.MERGE)], self.device)
        t = torch.full((n + 1,), branch.last + 1, dtype=torch.long, device=self.device)
        t[n] = branch.last + 2
        h = torch.zeros(n + 1, dtype=torch.long, device=self.device)
        w = torch.zeros(n + 1, dtype=torch.long, device=self.device)
        h[:n], w[:n] = rows, cols
        past = branch.cache.length
        mask = torch.ones(n + 1, past + n + 1, dtype=torch.bool, device=self.device)
        mask[:n, past + n] = False
        return self.append(branch, x, torch.stack((t, h, w)), mask)


def greedy(logits: torch.Tensor) -> int:
    """The release's text decoding: the most likely next token."""
    return int(logits[0, -1].argmax())


# -- the denoising loop -----------------------------------------------------------------------------------------

def guide(out: dict[str, torch.Tensor], cfg: float, image_cfg: float) -> torch.Tensor:
    """The guided velocity (module docstring) of the branches' predictions by role: `cond`, `pictures` (the pictures without
    the instruction; with no pictures, the empty prompt) and `uncond` (nothing)."""
    c = out["cond"]
    if cfg == 1 and image_cfg == 1:
        return c
    if image_cfg == 1:
        return cfg_mix(c, out["pictures"], cfg)
    if cfg == image_cfg:
        return cfg_mix(c, out["uncond"], cfg)
    return out["uncond"] + cfg * (c - out["pictures"]) + image_cfg * (out["pictures"] - out["uncond"])


def roles(cfg: float, image_cfg: float) -> tuple[str, ...]:
    """The branches `guide` reads at these scales."""
    if cfg == 1 and image_cfg == 1:
        return ("cond",)
    if image_cfg == 1:
        return ("cond", "pictures")
    if cfg == image_cfg:
        return ("cond", "uncond")
    return ("cond", "pictures", "uncond")


def denoise(model: Model, branches: dict[str, Branch], *, width: int, height: int, steps: int, shift: float, cfg: float, image_cfg: float,
            noise: torch.Tensor, on_step: Step | None = None) -> torch.Tensor:
    """One picture [1, 3, H, W] (-1..1) from `noise` [1, 3, H, W] (standard normal) against the caches of the branches
    `roles(cfg, image_cfg)` names (one batch row each)."""
    names = roles(cfg, image_cfg)
    chosen = [branches[r] for r in names]
    net, dev = model.net, model.device
    th, tw = height // C.TOKEN_PIXELS, width // C.TOKEN_PIXELS
    grid = (height // C.PATCH, width // C.PATCH)
    n = th * tw
    scale = C.noise_scale(th, tw)
    image = (scale * noise.float()).to(dev)
    cols, rows = grid_positions([(th, tw)], dev)
    idx = torch.stack([torch.stack((torch.full_like(rows, b.last + 1), rows, cols)) for b in chosen])
    past = [b.cache for b in chosen]
    ts = times(steps, shift).to(dev)
    for i in range(int(steps)):
        model.check()
        t, t_next = ts[i].float(), ts[i + 1].float()
        z = patchify(image, C.TOKEN_PIXELS)
        seen = net.see(patchify(image, C.PATCH, channel_first=True)[0], [grid], gen=True)
        x = (seen + net.time_embedding(t, n, scale).to(seen.dtype))[None].expand(len(chosen), -1, -1)
        hidden = net.run(x, idx, gen=True, caches=past, check=model.check)
        pred = net.pixels(hidden, th, tw).float()
        v = (pred - z) / (1.0 - t).clamp_min(C.T_EPS)
        velocity = guide(dict(zip(names, v.split(1), strict=True)), cfg, image_cfg)
        image = unpatchify(z + (t_next - t) * velocity, C.TOKEN_PIXELS, height, width)
        if on_step is not None:
            on_step(i + 1, int(steps), image)
    return image


def text_to_image(model: Model, prompt: str, *, width: int, height: int, steps: int, shift: float, cfg: float, noise: torch.Tensor,
                  negative: str = "", on_step: Step | None = None) -> torch.Tensor:
    """t2i_generate: guidance only above CFG 1, against the empty user turn (or the negative prompt)."""
    branches = {"cond": model.prefix(T.t2i_condition(prompt))}
    if cfg > 1:
        branches["pictures"] = model.prefix(T.t2i_uncondition(negative))
    return denoise(model, branches, width=width, height=height, steps=steps, shift=shift, cfg=cfg if cfg > 1 else 1.0, image_cfg=1.0,
                   noise=noise, on_step=on_step)


def edit(model: Model, instruction: str, pictures: list[Picture], *, width: int, height: int, steps: int, shift: float, cfg: float,
         image_cfg: float, noise: torch.Tensor, on_step: Step | None = None) -> torch.Tensor:
    """it2i_generate: the instruction with its pictures, the pictures alone and the empty prompt, as the scales need them."""
    need = roles(cfg, image_cfg)
    counts = [p.tokens for p in pictures]
    branches = {"cond": model.prefix(T.edit_condition(instruction, counts), pictures)}
    if "pictures" in need:
        branches["pictures"] = model.prefix(T.edit_image_condition(counts), pictures)
    if "uncond" in need:
        branches["uncond"] = model.prefix(T.t2i_uncondition())
    return denoise(model, branches, width=width, height=height, steps=steps, shift=shift, cfg=cfg, image_cfg=image_cfg, noise=noise,
                   on_step=on_step)


@dataclass
class Interleaved:
    text: str  # what the model wrote, a "<image>" where each picture went
    images: list[torch.Tensor]


def interleave(model: Model, prompt: str, pictures: list[Picture], *, width: int, height: int, steps: int, shift: float, cfg: float,
               image_cfg: float, noise: Callable[[int], torch.Tensor], max_images: int = 2, max_new_tokens: int = C.MAX_NEW_TOKENS,
               system: str = C.SYSTEM_MESSAGE_FOR_GEN, on_text: Callable[[str], None] | None = None,
               on_step: Callable[[int, int, int, torch.Tensor], None] | None = None) -> Interleaved:
    """The release's interleaved generation without thinking (self-correction): text by greedy decoding through the
    understanding weights, a picture at each `<img>` it writes (guided by the condition and the pictures-only branch, both
    of which then read the picture back), until `<|im_end|>`, `max_images` or `max_new_tokens`. `noise(k)` gives the k-th
    picture's noise."""
    counts = [p.tokens for p in pictures]
    cond = model.prefix(T.interleave_condition(prompt, counts, system), pictures, logits=True)
    text_uncond = model.prefix(T.interleave_text_uncondition(counts), pictures)
    uncond = model.prefix(T.t2i_uncondition()) if image_cfg != 1 else None
    eos, start = model.token(C.EOS), model.token(C.IMG_START)
    text, images, written, full = "", [], 0, False
    token = greedy(cond.logits)
    while True:
        chunk: list[int] = []
        while token not in (eos, start):
            chunk.append(token)
            written += 1
            token = greedy(model.append_token(cond, token))
            if written >= max_new_tokens:
                full = True
                break
        if chunk:
            part = model.tokenizer.decode(chunk, skip_special_tokens=True)
            text += part
            if on_text is not None:
                on_text(part)
        if full or token != start or len(images) >= max_images:
            break
        text += "<image>"
        model.append_token(cond, start)
        model.append_token(text_uncond, start)
        branches = {"cond": cond, "pictures": text_uncond, **({"uncond": uncond} if uncond is not None else {})}
        k = len(images)
        step = None if on_step is None else (lambda i, n, x, k=k: on_step(k, i, n, x))
        picture = denoise(model, branches, width=width, height=height, steps=steps, shift=shift, cfg=cfg, image_cfg=image_cfg, noise=noise(k),
                          on_step=step)
        images.append(picture)
        token = greedy(model.append_picture(cond, picture))
        model.append_picture(text_uncond, picture)
    return Interleaved(text, images)
