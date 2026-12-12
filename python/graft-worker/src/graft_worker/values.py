"""The value store and the translation between wire descriptors (`ValueDesc`) and the Python values
nodes see. Scalars, resolved seeds, model-file references, file references and small lists travel
inline; tensors, conditioning, models and opaque objects stay in the worker as resident values and
the host holds handles. Moving bytes (shared memory, chunks) is the transfer module's job."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import graft as lx
from graft import opaque_registry

from graft_worker import _protocol as p
from graft_worker.errors import ValueMissing

_ARG = re.compile(r"^(\w+)<(.+)>$")


def split_type(ty: str) -> tuple[str, str | None]:
    """`Latent<sdxl>` → (`Latent`, `sdxl`); `Int` → (`Int`, None)."""
    m = _ARG.match(ty)
    return (m.group(1), m.group(2)) if m else (ty, None)


@dataclass
class Resident:
    value: Any
    ty: str


class ValueStore:
    """Worker-resident values by id. Thread-safe: the reader thread may answer queries."""

    def __init__(self) -> None:
        self._items: dict[int, Resident] = {}
        self._next = 1
        self._lock = threading.Lock()
        self.worker_id = ""  # set at init; ids named by another worker incarnation are not ours
        self._rebuilt: dict[tuple[str, int], Any] = {}  # (worker, id) of a dead worker -> handle rebuilt from its descriptor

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
        handle = lx.ModelHandle(descriptor=descriptor, key=str(descriptor["key"]), arch=str(descriptor.get("arch") or ""))
        with self._lock:
            self._rebuilt[(worker, vid)] = handle
        return handle

    def put(self, value: Any, ty: str) -> int:
        with self._lock:
            vid = self._next
            self._next += 1
            self._items[vid] = Resident(value, ty)
            return vid

    def put_at(self, vid: int, value: Any, ty: str) -> None:
        """Store under an id the host chose (imports; host ids have the top bit set, so none collides)."""
        with self._lock:
            self._items[vid] = Resident(value, ty)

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

    def release(self, ids: list[int]) -> int:
        with self._lock:
            return sum(self._items.pop(i, None) is not None for i in ids)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def listing(self) -> list[tuple[int, str]]:
        with self._lock:
            return [(i, r.ty) for i, r in self._items.items()]


# ---- wire → Python ----


def _inline(value: Any, ty: str) -> Any:
    base, arg = split_type(ty)
    if base == "ModelFile":
        if not isinstance(value, dict) or not value.get("path"):
            raise lx.UserError("a model file input arrived without a resolved path")
        return lx.ModelFileRef(path=Path(value["path"]), sha256=value.get("sha256"), name=value.get("name", ""),
                               kind=value.get("kind", arg or ""), arch=value.get("arch"))
    if base == "ModelDir":
        if not isinstance(value, dict) or not value.get("path"):
            raise lx.UserError("a model folder input arrived without a resolved path")
        return lx.ModelDirRef(path=Path(value["path"]), sha256=value.get("sha256"), name=value.get("name", ""),
                              kind=value.get("kind", arg or ""), arch=value.get("arch"))
    if base == "File":
        return _file(value, arg)
    if base == "Seed" and isinstance(value, dict):
        return int(value["value"])
    return value


def _file(value: Any, mime: str | None) -> lx.FileValue:
    if not isinstance(value, dict) or not value.get("path"):
        raise lx.UserError("a file input arrived without a path")
    meta = value.get("meta") if isinstance(value.get("meta"), dict) else {}
    return _file_value(value["path"], meta, mime)


def _file_value(path: str, meta: Any, declared: str | None) -> lx.FileValue:
    """A file with the mime and metadata its producer gave (`ValueRepr::File.meta`); the concrete mime in
    the metadata wins over the declared pattern (`video/*`)."""
    meta = dict(meta) if isinstance(meta, dict) else {}
    own = meta.pop("mime", None)
    mime = own if isinstance(own, str) and own and not own.endswith("/*") else declared
    return lx.FileValue(path=Path(path), mime=mime or "application/octet-stream", meta=meta)


def decode(desc: p.ValueDesc, store: ValueStore) -> Any:
    r = desc.repr
    if isinstance(r, p.ValueReprInline):
        return _inline(r.value, desc.ty)
    if isinstance(r, p.ValueReprResident):
        if r.worker != store.worker_id:  # made by a worker that has since restarted
            return store.rebuilt(r.worker, r.id, r.descriptor, desc.ty)
        return store.get(r.id)
    if isinstance(r, p.ValueReprBytes):
        return r.data
    if isinstance(r, p.ValueReprList):
        return [decode(item, store) for item in r.items]
    if isinstance(r, p.ValueReprFile):
        return _file_value(r.path, r.meta, split_type(desc.ty)[1])
    raise lx.Unsupported(f"{type(r).__name__} values are not readable by this worker yet")


# ---- Python → wire ----


def _shape(t: Any) -> tuple[int, ...]:
    return tuple(int(n) for n in t.shape)


def meta_of(value: Any, ty: str) -> p.ValueMeta:
    base = split_type(ty)[0]
    if isinstance(value, lx.ImageValue):
        b, h, w, c = _shape(value.tensor)
        return p.ValueMetaImage(batch=b, height=h, width=w, channels=c)
    if isinstance(value, lx.MaskValue):
        b, h, w = _shape(value.tensor)
        return p.ValueMetaMask(batch=b, height=h, width=w)
    if isinstance(value, lx.LatentValue):
        b, c, h, w = _shape(value.samples)
        return p.ValueMetaLatent(arch=value.arch, batch=b, channels=c, height=h, width=w, noise_mask=value.noise_mask is not None)
    if isinstance(value, lx.ConditioningValue):
        tokens = int(value.entries[0].cross_attn.shape[1]) if value.entries else 0
        return p.ValueMetaConditioning(arch=value.arch, entries=len(value.entries), tokens=tokens)
    if isinstance(value, lx.ModelHandle):
        d = value.descriptor
        if base == "Vae":
            return p.ValueMetaVae(arch=value.arch, can_encode=bool(d.get("can_encode", True)))
        return p.ValueMetaModel(arch=value.arch, name=str(d.get("name", value.key)), sha256=d.get("sha256"),
                                patches=len(d.get("patches", [])), prediction=d.get("prediction"))
    kind = opaque_registry.kind_of(value)
    if kind:
        return p.ValueMetaOpaque(kind=kind, summary=type(value).__name__)
    return p.ValueMetaNone()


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


def _scalar_type(value: Any) -> str | None:
    for py, name in ((bool, "Bool"), (int, "Int"), (float, "Float"), (str, "String")):
        if isinstance(value, py):
            return name
    return None


def _wrap_tensor(value: Any, ty: str) -> Any:
    """A bare tensor returned for an Image or Mask port is wrapped in its value class."""
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        base = split_type(ty)[0]
        if base == "Image":
            return lx.ImageValue(value)
        if base == "Mask":
            return lx.MaskValue(value)
    return value


def encode(value: Any, ty: str, worker_id: str, store: ValueStore) -> p.ValueDesc:
    """Describe a node result. `ty` is the port's declared type with type variables resolved."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, float, str)):
        return p.ValueDesc(ty=ty, repr=p.ValueReprInline(value=value))
    if isinstance(value, (list, tuple)):
        inner = split_type(ty)[1] or "Any"
        return p.ValueDesc(ty=ty, repr=p.ValueReprList(items=[encode(v, inner, worker_id, store) for v in value]))
    if isinstance(value, (lx.ModelFileRef, lx.ModelDirRef)):
        body = {"path": str(value.path), "sha256": value.sha256, "name": value.name, "kind": value.kind, "arch": value.arch}
        if isinstance(value, lx.ModelDirRef):
            body["folder"] = True
        return p.ValueDesc(ty=ty, repr=p.ValueReprInline(value=body))
    if isinstance(value, lx.FileValue):
        meta = {**value.meta, "mime": value.mime}
        return p.ValueDesc(ty=ty, meta=media_meta(meta), repr=p.ValueReprFile(path=str(value.path), delete_after=False, meta=meta))
    if isinstance(value, dict) and _is_json(value):
        return p.ValueDesc(ty=ty, repr=p.ValueReprInline(value=value))
    value = _wrap_tensor(value, ty)
    descriptor = value.descriptor if isinstance(value, lx.ModelHandle) else None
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
