"""Load Unlimited-SVG and Image to SVG (Unlimited-SVG): a picture redrawn as an editable SVG (docs/families/unlimited-svg.md)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch
from graft import In, Out

from graft_core.families.unlimited_svg import loaders as L
from graft_core.families.unlimited_svg import processing as P
from graft_core.family.descriptor import component, file_identity, handle

CATEGORY = "image/unlimited-svg"
HANDLE = "Opaque<graft.core.unlimited_svg>"
SVG_FILE = "File<image/svg+xml>"
MAX_TOKENS = 30000  # the release's max_new_tokens
TOP_K = 50  # what transformers samples with when the release's README says do_sample=True and a temperature
STREAM_EVERY = 16  # tokens between the pieces of text shown on the node

g.arch_spec(L.ARCH, L.TITLE)
g.category_label(CATEGORY, L.TITLE)
g.model_rule("captioner", folder=True, arch=L.ARCH, config={"architectures": L.ARCHITECTURE}, files=list(L.FILES),
             tensors=[{"name": m} for m in L.MARKERS],
             description="Unlimited-SVG folder (bf16 safetensors with its index, config.json, tokenizer and processor files)")


@g.node(
    id="LoadUnlimitedSVG",
    version="1.0",
    title="Load Unlimited-SVG",
    category=CATEGORY,
    keywords=["unlimited-svg", "unlimited svg", "baidu", "image to svg", "vectorize", "vectorise", "trace", "deepseek-ocr", "svg model"],
    description="Load Baidu's Unlimited-SVG (MIT): the release's folder, its bf16 file with the index, config.json and tokenizer. The GGUF, "
                "MLX and fp8 copies made for other programs are refused. On a GPU it runs in bf16 (about 7 GB of card memory), on the "
                "processor in float32.",
    inputs=[
        In("model", "ModelDir<captioner>", widget=g.w.model("captioner", L.ARCH), description="The Unlimited-SVG folder."),
        g.residency_input(),
    ],
    outputs=[Out("model", HANDLE, label="Unlimited-SVG")],
    device="cpu",
    cache="memory",
)
def load_unlimited_svg(ctx: g.Context, *, model: g.ModelFileRef, residency: str = "auto") -> dict:
    path = Path(ctx.resolve_model(model))
    name = model.name or path.name
    try:
        info = L.inspect(path)
        L.tokenizer(str(info.folder))
    except (L.NotUnlimitedSVG, ValueError, KeyError, OSError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    desc = component(L.LOADER, L.TITLE, ref=model, path=info.folder, identity=file_identity(model, info.folder), dtype="auto", arch=L.ARCH,
                     nbytes=info.nbytes, compute_dtype="auto")
    desc = g.with_residency(desc, residency)
    enc, dec = info.encoder, info.decoder
    ctx.log.info("%s %s: picture %d x %d (%d tokens), decoder %d layers x %d, %d experts (top %d, %d shared), about %.2f GB", L.TITLE, name,
                 enc.size, enc.size, enc.tokens, dec.layers, dec.hidden, dec.experts, dec.top_k, dec.shared, info.nbytes / 1e9)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(L.LOADER)(desc), bytes_hint=info.nbytes, label=desc["name"], arch=L.ARCH,
                   residency=residency)
    return {"model": handle(desc)}


def _one(images: Any, mask: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
    from graft_core.text.generation.nodes import frames

    pics = frames(images)
    if len(pics) != 1:
        raise g.UserError(f"Image to SVG takes one picture at a time, got {len(pics)}: run a batch through a Map node")
    alpha = getattr(mask, "tensor", mask)
    if alpha is not None:
        alpha = alpha.reshape(-1, *alpha.shape[-2:])[0]
    return pics[0], alpha


@g.node(
    id="UnlimitedSVGImageToSVG",
    version="1.0",
    title="Image to SVG (Unlimited-SVG)",
    category=CATEGORY,
    keywords=["unlimited-svg", "image to svg", "vectorize", "vectorise", "trace", "raster to vector", "svg", "editable svg", "diagram to svg"],
    description="Redraw a picture as an editable SVG with Unlimited-SVG. The picture is padded to a 2048 x 2048 square on grey (transparent "
                "parts, from the mask, become white) and the model writes the SVG, shown on the node as it grows; the first <svg>…</svg> "
                "comes out as text and as a file. Temperature 0 (the default) always writes the same SVG; the authors advise 0 to 0.3 for "
                "diagrams, charts and drawings that need exact detail, 0.5 to 0.8 for photos (it avoids repeating loops). An answer "
                "without a complete SVG (max_new_tokens reached) is an error; its text is saved in the outputs folder.",
    inputs=[
        In("model", HANDLE, label="Unlimited-SVG"),
        In("image", "Image"),
        In("mask", "Mask", optional=True, description="Alpha of the picture (1 = opaque): what is transparent becomes white, as the release does."),
        In("temperature", "Float", default=0.0, min=0.0, max=2.0, step=0.05,
           description="0: the most likely token every time (greedy, the release's default). Higher: sampled, from the 50 most likely."),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed(), description="Used when temperature is above 0."),
        In("max_new_tokens", "Int", default=MAX_TOKENS, min=64, max=MAX_TOKENS, advanced=True,
           description="The longest answer, in tokens (the release allows 30,000)."),
    ],
    outputs=[Out("svg", "String", label="SVG text"), Out("file", SVG_FILE, label="SVG")],
    device="gpu",
    models=["model"],
)
def image_to_svg(ctx: g.Context, *, model: g.ModelHandle, image: Any, mask: Any = None, temperature: float = 0.0, seed: int = 0,
                 max_new_tokens: int = MAX_TOKENS) -> dict:
    from graft_core.image.save import next_numbered
    from graft_core.loras.engine import use_model
    from graft_core.text.generate import generate_ids
    from graft_core.toolkit.svg import check_svg, extract_svg, svg_document

    if not 0.0 <= float(temperature) <= 2.0:
        raise g.UserError(f"temperature must be 0 to 2, got {temperature}")
    picture, alpha = _one(image, mask)
    with use_model(ctx, model) as entry:
        net = entry.module
        tok = net.tokenizer
        try:
            padded = P.picture(picture, alpha, net.enc.size)
        except ValueError as err:
            raise g.UserError(str(err)) from err
        ids, positions = P.prompt_ids(tok, net.bos, net.image_token, net.enc.tokens)
        ctx.check_cancelled()
        ctx.progress(0, int(max_new_tokens), "generate", "reading the picture")
        embeds = net.read(P.pixels(padded))
        sampling = {"max_new_tokens": int(max_new_tokens), "greedy": float(temperature) == 0.0, "temperature": float(temperature),
                    "top_k": TOP_K if float(temperature) > 0 else 0, "seed": int(seed)}
        shown = [0]

        def on_id(_token: int, so_far: list[int]) -> bool:
            n = len(so_far)
            if n % STREAM_EVERY == 0:
                text = tok.decode(so_far)
                upto = len(text.rstrip("\N{REPLACEMENT CHARACTER}"))
                if upto > shown[0]:
                    ctx.stream("svg", text[shown[0]:upto])
                    shown[0] = upto
                ctx.progress(n, int(max_new_tokens), "generate", text[-200:])
            return False

        with net.reading(embeds, positions):
            out = generate_ids(net, ids, sampling, on_id=on_id, cancel=ctx.check_cancelled)
    whole = tok.decode(out)
    if len(whole) > shown[0]:
        ctx.stream("svg", whole[shown[0]:])
    text = P.answer(tok, out)
    ctx.progress(len(out), int(max_new_tokens), "generate")
    ctx.log.info("%s wrote %d tokens (%d characters)", L.TITLE, len(out), len(text))
    try:
        if extract_svg(text) is None:
            why = f"stopped at max_new_tokens ({int(max_new_tokens)})" if len(out) >= int(max_new_tokens) else "ended"
            raise g.UserError(f"{L.TITLE} {why} without a complete <svg>…</svg> ({len(out)} tokens)")
        found = svg_document(text)  # the first <svg>…</svg>, its namespaces declared, parsed as XML
    except g.UserError as err:
        kept = next_numbered(Path(ctx.outputs_dir) / "unlimited-svg", "unfinished_", "", "txt")
        kept.write_text(text, encoding="utf-8")
        raise g.UserError(f"{err}; the text it wrote is kept in {kept}") from None
    path = ctx.temp_path(".svg")
    path.write_text(found, encoding="utf-8")
    width, height = check_svg(path.read_bytes(), "the SVG")
    meta: dict[str, Any] = {"mime": "image/svg+xml"}
    if width and height:
        meta.update(width=round(width), height=round(height))
    return {"svg": found, "file": ctx.emit_file(path, "image/svg+xml", meta=meta)}
