"""The value store and the translation between wire descriptors (`ValueDesc`) and the Python values
nodes see. Scalars, resolved seeds, model-file references, file references and small lists travel
inline; tensors, conditioning, models and opaque objects stay in the worker as resident values and
the host holds handles. Moving bytes (shared memory, chunks) is the transfer module's job."""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import graft as g
from graft import opaque_registry

from graft_worker import _protocol as p
from graft_worker import sizes
from graft_worker.errors import ValueMissing

_ARG = re.compile(r"^(\w+)<(.+)>$")


def split_type(ty: str) -> tuple[str, str | None]:
    """`Latent<sdxl>` → (`Latent`, `sdxl`); `Int` → (`Int`, None)."""
    m = _ARG.match(ty)
    return (m.group(1), m.group(2)) if m else (ty, None)


KEEP_REBUILT = 256  # handles rebuilt for earlier workers; an older one is simply built again


@dataclass
class Resident:
    value: Any
    ty: str
    blocks: tuple[Any, ...] = ()  # keys into `ValueStore._blocks`
    told: tuple[tuple[p.MemPart, ...], tuple[str, ...]] | None = None  # the size and files the host knows


@dataclass
class _Block:
    """One storage resident values hold, with the number the host knows it by."""

    serial: int
    bytes: int
    vram: bool
    users: int = 0


class ValueStore:
    """Worker-resident values by id, with what each holds in memory. Thread-safe: the reader thread releases values while a
    node runs."""

    def __init__(self) -> None:
        self._items: dict[int, Resident] = {}
        self._blocks: dict[Any, _Block] = {}
        self._serial = 0
        self._next = 1
        self._lock = threading.Lock()
        self.temp_dir = ""  # the session's temporary folder, set at init
        self.worker_id = ""  # set at init; ids named by another worker incarnation are not ours
        self._rebuilt: OrderedDict[tuple[str, int], Any] = OrderedDict()  # (worker, id) of a dead worker -> handle rebuilt from its descriptor

    def rebuilt(self, worker: str, vid: int, descriptor: Any, ty: str) -> Any:
        """The model handle for a resident value of an earlier worker, rebuilt from its descriptor (a model
        descriptor names its loader, key and arch). Models survive a worker restart this way; the module
        itself is built by the loader on first use."""
        with self._lock:
            known = self._rebuilt.get((worker, vid))
        if known is not None:
            return known
        if not isinstance(descriptor, dict) or not descriptor.get("key"):
            raise ValueMissing(f"value {vid} of worker {worker} is gone and has no descriptor to rebuild it from")
        handle = g.ModelHandle(descriptor=descriptor, key=str(descriptor["key"]), arch=str(descriptor.get("arch") or ""))
        with self._lock:
            self._rebuilt[(worker, vid)] = handle
            while len(self._rebuilt) > KEEP_REBUILT:
                self._rebuilt.popitem(last=False)
        return handle

    def put(self, value: Any, ty: str) -> int:
        with self._lock:
            vid = self._next
            self._next += 1
            self._items[vid] = Resident(value, ty)
            return vid

    def _hold(self, found: dict[Any, sizes.Block]) -> tuple[Any, ...]:
        for key, (n, vram) in found.items():
            block = self._blocks.get(key)
            if block is None:
                self._serial += 1
                block = self._blocks[key] = _Block(self._serial, n, vram)
            block.bytes = n
            block.users += 1
        return tuple(found)

    def _let_go(self, keys: tuple[Any, ...]) -> None:
        for key in keys:
            block = self._blocks[key]
            block.users -= 1
            if not block.users:
                del self._blocks[key]

    def sizes(self, ids: Iterable[int]) -> list[p.ValueSize]:
        """The sizes the host does not know yet among these values: new ones, and those a node changed since (a clip that
        read its frames)."""
        out = []
        for vid in dict.fromkeys(ids):
            with self._lock:
                item = self._items.get(vid)
            if item is None:
                continue
            files: set[str] = set()
            found = sizes.blocks(item.value, self.temp_dir, files)
            with self._lock:
                if self._items.get(vid) is not item:
                    continue
                held = self._hold(found)
                self._let_go(item.blocks)
                item.blocks = held
                parts = tuple(p.MemPart(storage=b.serial, bytes=b.bytes, vram=b.vram) for b in (self._blocks[k] for k in held))
                told = (parts, tuple(sorted(files)))
                if told == item.told or (item.told is None and not parts and not files):
                    continue
                item.told = told
            out.append(p.ValueSize(id=vid, parts=list(parts), files=list(told[1])))
        return out

    def next_id(self) -> int:
        with self._lock:
            return self._next

    def put_at(self, vid: int, value: Any, ty: str) -> None:
        """Store under an id the host chose (imports; host ids have the top bit set, so none collides)."""
        with self._lock:
            self._items[vid] = Resident(value, ty)

    def has(self, vid: int) -> bool:
        with self._lock:
            return vid in self._items

    def type_of(self, vid: int) -> str:
        with self._lock:
            item = self._items.get(vid)
        if item is None:
            raise ValueMissing(f"value {vid} is not resident in this worker (it restarted or was released)")
        return item.ty

    def get(self, vid: int) -> Any:
        with self._lock:
            item = self._items.get(vid)
        if item is None:
            raise ValueMissing(f"value {vid} is not resident in this worker (it restarted or was released)")
        return item.value

    def release(self, ids: Iterable[int]) -> int:
        """Forget these values; returns how many there were. Their memory is freed here, outside the lock, unless a running
        node still uses it."""
        with self._lock:
            gone = [item for item in (self._items.pop(i, None) for i in ids) if item is not None]
            for item in gone:
                self._let_go(item.blocks)
        return len(gone)

    def clear(self) -> None:
        with self._lock:
            ids = list(self._items)
        self.release(ids)

    def listing(self) -> list[tuple[int, str]]:
        with self._lock:
            return [(i, r.ty) for i, r in self._items.items()]


# ---- wire → Python ----


def _inline(value: Any, ty: str) -> Any:
    base, arg = split_type(ty)
    if base == "ModelFile":
        if not isinstance(value, dict) or not value.get("path"):
            raise g.UserError("a model file input arrived without a resolved path")
        return g.ModelFileRef(path=Path(value["path"]), sha256=value.get("sha256"), name=value.get("name", ""),
                               kind=value.get("kind", arg or ""), arch=value.get("arch"))
    if base == "ModelDir":
        if not isinstance(value, dict) or not value.get("path"):
            raise g.UserError("a model folder input arrived without a resolved path")
        return g.ModelDirRef(path=Path(value["path"]), sha256=value.get("sha256"), name=value.get("name", ""),
                              kind=value.get("kind", arg or ""), arch=value.get("arch"))
    if base == "File":
        return _file(value, arg)
    if base == "Seed" and isinstance(value, dict):
        return int(value["value"])
    return value


def _file(value: Any, mime: str | None) -> g.FileValue:
    if not isinstance(value, dict) or not value.get("path"):
        raise g.UserError("a file input arrived without a path")
    meta = value.get("meta") if isinstance(value.get("meta"), dict) else {}
    return _file_value(value["path"], meta, mime)


def _file_value(path: str, meta: Any, declared: str | None) -> g.FileValue:
    """A file with the mime and metadata its producer gave (`ValueRepr::File.meta`); the concrete mime in
    the metadata wins over the declared pattern (`video/*`)."""
    meta = dict(meta) if isinstance(meta, dict) else {}
    own = meta.pop("mime", None)
    mime = own if isinstance(own, str) and own and not own.endswith("/*") else declared
    return g.FileValue(path=Path(path), mime=mime or "application/octet-stream", meta=meta)


def decode(desc: p.ValueDesc, store: ValueStore) -> Any:
    r = desc.repr
    if isinstance(r, p.ValueReprInline):
        return _inline(r.value, desc.ty)
    if isinstance(r, p.ValueReprResident):
        if r.worker != store.worker_id:  # made by a worker that has since restarted
            return store.rebuilt(r.worker, r.id, r.descriptor, desc.ty)
        if r.descriptor and not store.has(r.id):  # the host let it go and found it again in its disk cache
            return store.rebuilt(r.worker, r.id, r.descriptor, desc.ty)
        return store.get(r.id)
    if isinstance(r, p.ValueReprBytes):
        return r.data
    if isinstance(r, p.ValueReprList):
        return [decode(item, store) for item in r.items]
    if isinstance(r, p.ValueReprFile):
        return _file_value(r.path, r.meta, split_type(desc.ty)[1])
    raise g.Unsupported(f"{type(r).__name__} values are not readable by this worker yet")


def resident_ids(desc: p.ValueDesc, worker: str) -> Iterable[int]:
    """The ids of `worker`'s resident values in a descriptor, lists included."""
    r = desc.repr
    if isinstance(r, p.ValueReprResident) and r.worker == worker:
        yield r.id
    elif isinstance(r, p.ValueReprList):
        for item in r.items:
            yield from resident_ids(item, worker)


# ---- Python → wire ----


def _shape(t: Any) -> tuple[int, ...]:
    return tuple(int(n) for n in t.shape)


def meta_of(value: Any, ty: str) -> p.ValueMeta:
    base = split_type(ty)[0]
    if isinstance(value, g.ImageValue):
        b, h, w, c = _shape(value.tensor)
        return p.ValueMetaImage(batch=b, height=h, width=w, channels=c)
    if isinstance(value, g.MaskValue):
        b, h, w = _shape(value.tensor)
        return p.ValueMetaMask(batch=b, height=h, width=w)
    if isinstance(value, g.LatentValue):
        return _latent_meta(value)
    if isinstance(value, g.AudioValue):
        return _audio_meta(value)
    if isinstance(value, g.VideoValue):
        return _video_meta(value)
    if isinstance(value, g.ConditioningValue):
        tokens = int(value.entries[0].cross_attn.shape[1]) if value.entries else 0
        return p.ValueMetaConditioning(arch=value.arch, entries=len(value.entries), tokens=tokens)
    if isinstance(value, g.ModelHandle):
        d = value.descriptor
        if base == "Vae":
            return p.ValueMetaVae(arch=value.arch, can_encode=bool(d.get("can_encode", True)))
        return p.ValueMetaModel(arch=value.arch, name=str(d.get("name", value.key)), sha256=d.get("sha256"),
                                patches=len(d.get("patches", [])), prediction=d.get("prediction"))
    kind = opaque_registry.kind_of(value)
    if kind:
        return p.ValueMetaOpaque(kind=kind, summary=type(value).__name__)
    return p.ValueMetaNone()


def _latent_meta(value: g.LatentValue) -> p.ValueMeta:
    """Image [B,C,h,w]; video [B,C,T,h,w] (frames = T); audio [B,C,L] or [B,C,L,F] (length = L, height = F or 0)."""
    shape = _shape(value.samples)
    b, c = shape[0], shape[1]
    parts = {n: list(_shape(t)) for n, t in (value.parts or {}).items()}
    frames = length = None
    if len(shape) == 5:
        frames, h, w = shape[2], shape[3], shape[4]
    elif len(shape) == 4 and value.sample_rate is not None and value.fps is None:  # [B,C,L,F]: audio with a feature axis
        length, h, w = shape[2], shape[3], 0
    elif len(shape) == 4:
        h, w = shape[2], shape[3]
    elif len(shape) == 3:
        length, h, w = shape[2], 0, 0
    else:
        raise g.UserError(f"a latent has 3 to 5 dimensions, got {shape}")
    return p.ValueMetaLatent(arch=value.arch, batch=b, channels=c, height=h, width=w, frames=frames, length=length, parts=parts,
                             noise_mask=value.noise_mask is not None)


def _audio_meta(value: g.AudioValue) -> p.ValueMeta:
    b, c, s = _shape(value.waveform)
    rate = int(value.sample_rate)
    return p.ValueMetaAudio(sample_rate=rate, channels=c, samples=s, batch=b, duration_ms=int(round(s * 1000 / rate)) if rate > 0 else None,
                            labels=list(value.labels or []))


def _video_meta(value: g.VideoValue) -> p.ValueMeta:
    if getattr(value, "lazy", False) and not getattr(value, "loaded", True):  # frames still in the file: describe them, never decode
        return p.ValueMetaVideo(fps=float(value.fps), frames=int(value.frame_count), width=int(value.width), height=int(value.height),
                                audio=bool(value.audio_present))
    if value.frames is None:
        src = value.source
        n = (src.end - src.start) if src is not None and src.end is not None else 0
        return p.ValueMetaVideo(fps=float(value.fps), frames=n, width=0, height=0, audio=value.audio is not None)
    f, h, w, _ = _shape(value.frames)
    audio = value.audio_present if getattr(value, "lazy", False) else value.audio is not None  # a lazy value's sound stays in its file
    return p.ValueMetaVideo(fps=float(value.fps), frames=f, width=w, height=h, audio=bool(audio))


def _num(meta: dict[str, Any], key: str, kind: type = int) -> Any:
    v = meta.get(key)
    return kind(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else kind(0)


def media_meta(meta: dict[str, Any]) -> p.ValueMeta:
    """`ValueMeta::Video` / `Audio` for a file whose metadata (control-media.md section 5.1) describes one."""
    mime = str(meta.get("mime") or "")
    if mime.startswith("video/") or ("fps" in meta and "width" in meta):
        frames = _num(meta, "frames") or int(round(_num(meta, "fps", float) * _num(meta, "duration_ms") / 1000))
        return p.ValueMetaVideo(fps=_num(meta, "fps", float), frames=frames, width=_num(meta, "width"), height=_num(meta, "height"),
                                audio=bool(meta.get("has_audio", False)))
    if mime.startswith("audio/") or "sample_rate" in meta:
        rate = _num(meta, "sample_rate")
        samples = _num(meta, "samples") or int(round(rate * _num(meta, "duration_ms") / 1000))
        return p.ValueMetaAudio(sample_rate=rate, channels=_num(meta, "channels"), samples=samples)
    return p.ValueMetaNone()


def _wrap_tensor(value: Any, ty: str) -> Any:
    """A bare tensor returned for an Image or Mask port is wrapped in its value class."""
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        base = split_type(ty)[0]
        if base == "Image":
            return g.ImageValue(value)
        if base == "Mask":
            return g.MaskValue(value)
    return value


def image_problem(value: Any, ty: str) -> str | None:
    """What keeps the result of an Image port (or a list of them) from being an Image, `[batch, height, width, 3]`. A picture with another
    number of channels is passed on as it is, because plugins made such ones before 0.1.0 and their workflows ran: the caller says so.
    Any other shape could never be passed on: a TypeError. Values a little outside 0..1 are no problem: a VAE gives them, and whoever
    needs the range clamps."""
    base, inner = split_type(ty)
    if base == "List" and isinstance(value, (list, tuple)):
        return next((why for v in value if (why := image_problem(v, inner or ""))), None)
    tensor = value.tensor if isinstance(value, g.ImageValue) else value
    if base != "Image" or not hasattr(tensor, "shape") or not hasattr(tensor, "dtype"):
        return None
    shape = _shape(tensor)
    if len(shape) != 4:
        raise TypeError(f"it has the shape {list(shape)}, and an Image is [batch, height, width, 3]")
    if shape[-1] == 3:
        return None
    return f"it has {shape[-1]} channels, and an Image has 3 (RGB)" + ("; give the transparency as a Mask output" if shape[-1] == 4 else "")


def encode(value: Any, ty: str, worker_id: str, store: ValueStore) -> p.ValueDesc:
    """Describe a node result. `ty` is the port's declared type with type variables resolved."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, float, str)):
        return p.ValueDesc(ty=ty, repr=p.ValueReprInline(value=value))
    if isinstance(value, (list, tuple)):
        inner = split_type(ty)[1] or "Any"
        return p.ValueDesc(ty=ty, repr=p.ValueReprList(items=[encode(v, inner, worker_id, store) for v in value]))
    if isinstance(value, (g.ModelFileRef, g.ModelDirRef)):
        body = {"path": str(value.path), "sha256": value.sha256, "name": value.name, "kind": value.kind, "arch": value.arch}
        if isinstance(value, g.ModelDirRef):
            body["folder"] = True
        return p.ValueDesc(ty=ty, repr=p.ValueReprInline(value=body))
    if isinstance(value, g.FileValue):
        meta = {**value.meta, "mime": value.mime}
        return p.ValueDesc(ty=ty, meta=media_meta(meta), repr=p.ValueReprFile(path=str(value.path), delete_after=False, meta=meta))
    if isinstance(value, dict) and _is_json(value):
        return p.ValueDesc(ty=ty, repr=p.ValueReprInline(value=value))
    value = _wrap_tensor(value, ty)
    descriptor = value.descriptor if isinstance(value, g.ModelHandle) else None
    vid = store.put(value, ty)
    return p.ValueDesc(ty=ty, meta=meta_of(value, ty),
                       repr=p.ValueReprResident(id=vid, worker=worker_id, descriptor=descriptor))


def _is_json(v: Any) -> bool:
    if v is None or isinstance(v, (bool, int, float, str)):
        return True
    if isinstance(v, (list, tuple)):
        return all(_is_json(x) for x in v)
    if isinstance(v, dict):
        return all(isinstance(k, str) and _is_json(x) for k, x in v.items())
    return False
