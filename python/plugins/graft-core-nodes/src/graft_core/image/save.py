"""SaveImage and PreviewImage. A saved PNG carries the run manifest and the resolved graph as two compressed
iTXt chunks (`graft.manifest`, `graft.graph`), so dropping the file on the app restores the workflow. The prefix may hold
tokens (date, seed, model, ...), the settings can also be written as an A1111 `parameters` text, and the file can carry
an AI-generated label and C2PA content credentials."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import graft as g
from graft import In, Out
from PIL import Image, PngImagePlugin

from graft_core.image.alpha import fit_alpha
from graft_core.image import encode
from graft_core.image.credentials import CREDENTIALS, XMP_KEY, Credentials, exif_with_comment, xmp_packet
from graft_core.image.runinfo import COUNTER, RunInfo
from graft_core.image.tensors import rgb_of, to_pil, to_pil_rgba

MANIFEST_KEY = "graft.manifest"
GRAPH_KEY = "graft.graph"
METADATA = ["graft", "graft+a1111", "none"]
FORMATS = {"png": ("png", "image/png"), "webp": ("webp", "image/webp"), "jpeg": ("jpg", "image/jpeg"),
           "tiff": ("tif", "image/tiff"), "avif": ("avif", "image/avif")}
DEEP = ("png", "tiff")  # formats that can hold 16 bits per channel
ICC_MODES = ["none", "srgb"]
_SEGMENT = re.compile(r"[^A-Za-z0-9._ -]+")


# Windows refuses these device names as a file or folder name, with or without an extension (`CON`, `nul.txt`).
_RESERVED = re.compile(r"^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[0-9¹²³]|LPT[0-9¹²³])(?:\..*)?$", re.IGNORECASE)


def _unreserved(segment: str) -> str:
    """`segment` with an underscore in front when Windows would read it as a device name."""
    return f"_{segment}" if _RESERVED.match(segment) else segment


def safe_prefix(prefix: str, fallback: str) -> tuple[str, str]:
    """Split a prefix into a relative sub-folder and a file stem. Only plain segments survive: no drive, no
    absolute root, no `.` or `..`, so a graph can never write outside the output folder."""
    parts = [_SEGMENT.sub("_", s).strip(" .") for s in re.split(r"[\\/]+", prefix or "")]
    parts = [s for s in parts if s]
    if not parts:
        parts = [_SEGMENT.sub("_", fallback).strip(" .") or "image"]
    parts = [_unreserved(s) for s in parts]
    return "/".join(parts[:-1]), parts[-1]


def split_template(expanded: str, fallback: str) -> tuple[str, str, str]:
    """Sub-folder, text before and text after the counter of an expanded prefix that holds %counter%. Only plain
    segments survive, as in safe_prefix; the counter must sit in the file name, not in a folder."""
    before, _, after = expanded.partition(COUNTER)
    if COUNTER in after or re.search(r"[\\/]", after):
        raise g.UserError("%counter% may appear once, in the file name, not in a folder name")
    *folders, last = re.split(r"[\\/]+", before)
    parts = [_unreserved(s) for s in (_SEGMENT.sub("_", f).strip(" .") for f in folders) if s]
    pre, post = _SEGMENT.sub("_", last).lstrip(" ."), _SEGMENT.sub("_", after).rstrip(" .")
    if not (pre or post):
        pre = _SEGMENT.sub("_", fallback).strip(" .") or "image"
    return "/".join(parts), pre, post


def png_info(manifest_json: str | None, graph_json: str | None, *, parameters: str | None = None, xmp: bytes | None = None) -> PngImagePlugin.PngInfo:
    """The text chunks a saved PNG carries: the run's manifest and graph (Graft opens them again), A1111 parameters, XMP."""
    info = PngImagePlugin.PngInfo()
    for key, text in ((MANIFEST_KEY, manifest_json), (GRAPH_KEY, graph_json)):
        if text:
            info.add_itxt(key, text, zip=True)
    if parameters:
        try:  # the A1111 chunk: tEXt when Latin-1 holds the text, iTXt otherwise
            parameters.encode("latin-1")
            info.add_text("parameters", parameters)
        except UnicodeEncodeError:
            info.add_itxt("parameters", parameters)
    if xmp:
        info.add_itxt(XMP_KEY, xmp.decode("utf-8"), zip=False)
    return info


def next_path(folder: Path, stem: str, ext: str) -> Path:
    """The first free `<stem>_NNNNN.<ext>` after the highest existing number; the file is created exclusively."""
    return next_numbered(folder, f"{stem}_", "", ext)


def next_numbered(folder: Path, pre: str, post: str, ext: str) -> Path:
    """The first free `<pre>NNNNN<post>.<ext>` after the highest existing number; the file is created exclusively."""
    folder.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(pre)}(\d+){re.escape(post)}\.{re.escape(ext)}$")
    n = max((int(m.group(1)) for p in folder.iterdir() if (m := pattern.match(p.name))), default=0) + 1
    while True:
        path = folder / f"{pre}{n:05d}{post}.{ext}"
        try:
            path.touch(exist_ok=False)
            return path
        except FileExistsError:
            n += 1


# The folder input every save node has (after its file name): the engine resolves it into the sink's output_dir.
SAVE_FOLDER = In("folder", "String", default="", widget=g.w.folder(),
                 description="Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is "
                             "inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.")


class Written:
    """The files earlier saves wrote, for the nodes that can overwrite: in a folder chosen on the node (`folder`), a file
    Graft did not write is never replaced. In the outputs folder anything may be."""

    def __init__(self, ctx: g.Context, folder: str) -> None:
        self._chosen = bool(str(folder or "").strip())
        # One list for all packs and plugins, where the alphas kept it: `<cache>`, above `<cache>/plugins/<plugin>`.
        own = ctx.cache_dir
        self._list = (own.parents[1] if own.parent.name == "plugins" else own) / "written-files.txt"
        self._known = set(self._list.read_text(encoding="utf-8").splitlines()) if self._list.is_file() else set()

    def check(self, paths: list[Path]) -> None:
        for path in paths if self._chosen else []:
            if path.exists() and str(path.resolve()) not in self._known:
                raise g.UserError(f"Graft has no record of writing {path}, so it is not replaced; use another name or folder, or move that file away")

    def add(self, path: Path) -> None:
        line = str(path.resolve())
        if line not in self._known:
            self._known.add(line)
            with open(self._list, "a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")


def _write(img: Image.Image, path: Path, fmt: str, quality: int, info: PngImagePlugin.PngInfo | None, level: int = 6, **extra) -> None:
    """`extra` is `exif`, `xmp`, `icc_profile` and `dpi` for the formats that take them (png carries its text in `info`)."""
    if fmt == "png":
        img.save(path, "PNG", pnginfo=info, compress_level=level, **extra)
    elif fmt == "avif":
        from PIL import features
        if not features.check("avif"):
            raise g.UserError("this Pillow build has no AVIF support; save png, webp or jpeg instead")
        img.save(path, "AVIF", quality=quality, **extra)
    elif fmt == "webp":
        extra.pop("dpi", None)  # webp has no resolution field
        img.save(path, "WEBP", quality=quality, lossless=quality >= 100, method=4, **extra)
    else:
        img.save(path, "JPEG", quality=quality, subsampling=0 if quality >= 90 else 2, optimize=True, **extra)


@g.node(
    id="SaveImage",
    version="1.2",
    title="Save image",
    category="image/io",
    keywords=["SaveImage", "write image", "export png", "output image"],
    description="Write every image of the batch to the output folder as `<prefix>_NNNNN.<format>`. The prefix may use "
                "tokens: %date% or %date:yyyy-MM-dd%, %time%, %seed%, %model%, %lora%, %width%, %height%, "
                "%node:<title>.<input>% and %counter% (where the number goes; without it the number follows an underscore). "
                "PNG files embed the run manifest and the graph (iTXt chunks graft.manifest and graft.graph); with "
                "metadata graft+a1111 the settings also go into the A1111 'parameters' text (png chunk; EXIF comment in "
                "webp and jpeg, which carry no workflow). An alpha mask (1 = opaque) makes png and webp files "
                "transparent; jpeg cannot hold it and ignores it. png and tiff can be written with 16 bits per channel "
                "(bit_depth 16); dpi sets the print resolution (not webp or avif); icc_profile srgb tags the file with an sRGB profile; "
                "tiff and avif are also available (avif needs a Pillow build with AVIF).",
    inputs=[
        In("images", "Image"),
        In("filename_prefix", "String", default="graft",
           description="May name sub-folders (a/b/name); only plain names are used. Tokens: %date:yyyy-MM-dd%, %time%, %seed%, "
                       "%model%, %lora%, %width%, %height%, %counter%, %node:<title>.<input>%."),
        SAVE_FOLDER,
        In("format", "String", default="png", choices=list(FORMATS)),
        In("quality", "Int", default=95, min=1, max=100, advanced=True, description="webp, jpeg and avif quality (100 = lossless webp)."),
        In("bit_depth", "String", default="8", choices=["8", "16"], advanced=True,
           description="Bits per channel. 16 is for png and tiff; other formats stay at 8."),
        In("dpi", "Int", default=0, min=0, max=3200, advanced=True, description="Print resolution stored in the file; 0 stores none."),
        In("icc_profile", "String", default="none", choices=ICC_MODES, advanced=True,
           description="srgb: embed an sRGB colour profile so other viewers show the same colours. none: no profile (viewers assume sRGB)."),
        In("alpha", "Mask", optional=True, description="Transparency, 1 = opaque. Saved in png and webp; ignored for jpeg."),
        In("metadata", "String", default="graft+a1111", choices=METADATA, advanced=True,
           description="graft: the workflow chunks of a png only. graft+a1111: also the A1111 'parameters' text (prompt, "
                       "Steps, Sampler, CFG scale, Seed, Size, Model hash, LoRA hashes). none: no run data in the file."),
        In("ai_label", "Bool", default=False, widget=g.w.toggle(), advanced=True,
           description="Mark the file as AI generated (IPTC digital source type: trained algorithmic media, in XMP)."),
        In("content_credentials", "String", default="off", choices=CREDENTIALS, advanced=True,
           description="Add a C2PA content credentials manifest. unsigned: signed with a throwaway key that readers show as "
                       "an unknown signer. signed: signed with the certificate and key files below. Adds the AI-generated label."),
        In("credentials_cert", "String", default="", advanced=True, description="PEM certificate chain file for signed content credentials."),
        In("credentials_key", "String", default="", advanced=True, description="PEM private key file for signed content credentials."),
    ],
    outputs=[Out("files", "List<File<image/*>>")],
    device="cpu",
    cache="none",
    output_node=True,
    comfy=g.comfy("SaveImage", inputs={"images": "images"}, outputs=[], widgets=["filename_prefix"]),
)
def save_image(ctx: g.Context, *, images, filename_prefix, folder="", format, quality, bit_depth="8", dpi=0, icc_profile="none", alpha=None, metadata="graft+a1111", ai_label=False,
               content_credentials="off", credentials_cert="", credentials_key="") -> dict:
    if format not in FORMATS:
        raise g.UserError(f"format must be one of {list(FORMATS)}, got {format!r}")
    if metadata not in METADATA:
        raise g.UserError(f"metadata must be one of {METADATA}, got {metadata!r}")
    if icc_profile not in ICC_MODES:
        raise g.UserError(f"icc_profile must be one of {ICC_MODES}, got {icc_profile!r}")
    bits = 16 if str(bit_depth) == "16" else 8
    if bits == 16 and format not in DEEP:
        ctx.log.warning(f"{format} holds 8 bits per channel: bit_depth 16 is ignored (use png or tiff)")
        bits = 8
    dpi = max(0, int(dpi or 0))
    icc = encode.srgb_profile() if icc_profile == "srgb" else None
    sink = ctx.sink()
    if sink is None:
        raise g.UserError("SaveImage is an output node; the host gave it no output folder")
    ext, mime = FORMATS[format]
    run = RunInfo(sink.graph_json, sink.manifest_json, filename_prefix, format)
    creds = Credentials(content_credentials, credentials_cert, credentials_key, run.app_version)
    label = bool(ai_label) or creds.enabled
    xmp = xmp_packet() if label else None
    now = datetime.now()
    batch = rgb_of(images)
    if alpha is not None and format == "jpeg":
        ctx.log.warning("jpeg cannot hold transparency: the alpha mask is ignored (use png or webp)")
        alpha = None
    alphas = None if alpha is None else fit_alpha(alpha, *batch.shape[:3])
    files = []
    for i, frame in enumerate(batch):
        ctx.check_cancelled()
        height, width = int(frame.shape[0]), int(frame.shape[1])
        expanded = run.tokens(filename_prefix or "", width, height, now)
        fallback = sink.filename_prefix or "graft"
        if COUNTER in expanded:
            sub, pre, post = split_template(expanded, fallback)
        else:
            sub, stem = safe_prefix(expanded, fallback)
            pre, post = f"{stem}_", ""
        folder = Path(sink.output_dir) / sub if sub else Path(sink.output_dir)
        text = run.parameters(width, height) if metadata == "graft+a1111" else None
        extra = {}
        if dpi and format not in ("webp", "avif"):
            extra["dpi"] = (dpi, dpi)
        if icc:
            extra["icc_profile"] = icc
        if format == "png":
            info = png_info(sink.manifest_json, sink.graph_json, parameters=text, xmp=xmp) if metadata != "none" else png_info(None, None, xmp=xmp)
        elif format == "tiff":
            info = None
            extra = {}
        else:
            info = None
            if text:
                extra["exif"] = exif_with_comment(text)
            if xmp:
                extra["xmp"] = xmp
        path = next_numbered(folder, pre, post, ext)
        if bits == 16 and format == "png":
            encode.png16(path, encode.quantize(frame, None if alphas is None else alphas[i], 16), chunks=info.chunks if info else (), dpi=dpi, icc=icc)
        elif format == "tiff":
            encode.tiff(path, encode.quantize(frame, None if alphas is None else alphas[i], bits), dpi=dpi, icc=icc, description=text, xmp=xmp)
        else:
            _write(to_pil(frame) if alphas is None else to_pil_rgba(frame, alphas[i]), path, format, quality, info, **extra)
        creds.sign(path)
        files.append(ctx.emit_file(path, mime, meta={"width": width, "height": height, "index": i}))
    return {"files": files}


@g.node(
    id="PreviewImage",
    version="1.0",
    title="Preview image",
    category="preview",
    keywords=["PreviewImage", "show image", "view image"],
    description="Show images in the viewer without saving them to the output folder (temporary PNG files, no embedded graph).",
    inputs=[In("images", "Image"), In("alpha", "Mask", optional=True, description="Transparency, 1 = opaque; kept in the preview file.")],
    outputs=[Out("files", "List<File<image/png>>")],
    device="cpu",
    cache="none",
    output_node=True,
    writes="session",
    comfy=g.comfy("PreviewImage", inputs={"images": "images"}, outputs=[], widgets=[]),
)
def preview_image(ctx: g.Context, *, images, alpha=None) -> dict:
    batch = rgb_of(images)
    alphas = None if alpha is None else fit_alpha(alpha, *batch.shape[:3])
    files = []
    for i, frame in enumerate(batch):
        ctx.check_cancelled()
        path = ctx.temp_path(".png")
        (to_pil(frame) if alphas is None else to_pil_rgba(frame, alphas[i])).save(path, "PNG", compress_level=1)
        files.append(ctx.emit_file(path, "image/png", meta={"width": int(frame.shape[1]), "height": int(frame.shape[0]), "index": i}))
    return {"files": files}
