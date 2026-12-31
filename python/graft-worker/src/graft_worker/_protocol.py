"""GENERATED from protocol/worker.schema.json by `cargo xtask python-protocol`. Do not edit.

Worker protocol (contract C5) as dataclasses with `from_wire` / `to_wire` over plain dicts; msgpack and
framing live in `io.py`. Unknown fields are ignored on decode; an unknown message type raises
`UnknownVariant`.
"""

from __future__ import annotations

import json as _json
from dataclasses import dataclass, field
from typing import Any, Callable, Literal


class ProtocolError(ValueError):
    """A frame that does not match the protocol (missing field, wrong type, bad enum value)."""


class UnknownVariant(ProtocolError):
    """An unknown message type or variant tag. Answer with `req_error` or log it; never crash."""

    def __init__(self, where: str, tag: Any) -> None:
        super().__init__(f"{where}: unknown variant {tag!r}")
        self.where = where
        self.tag = tag


def _id(v: Any) -> Any:
    return v


def _int(v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ProtocolError(f"expected an integer, got {type(v).__name__}")
    return v


def _float(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ProtocolError(f"expected a number, got {type(v).__name__}")
    return float(v)


def _str(v: Any) -> str:
    if not isinstance(v, str):
        raise ProtocolError(f"expected a string, got {type(v).__name__}")
    return v


def _bool(v: Any) -> bool:
    if not isinstance(v, bool):
        raise ProtocolError(f"expected a boolean, got {type(v).__name__}")
    return v


def _bytes(v: Any) -> bytes:
    if not isinstance(v, (bytes, bytearray, memoryview)):
        raise ProtocolError(f"expected binary data, got {type(v).__name__}")
    return bytes(v)


def _map_of(v: Any) -> dict[str, Any]:
    if not isinstance(v, dict):
        raise ProtocolError(f"expected a map, got {type(v).__name__}")
    return v


def _opt(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    return lambda v: None if v is None else fn(v)


def _list(fn: Callable[[Any], Any]) -> Callable[[Any], list[Any]]:
    def dec(v: Any) -> list[Any]:
        if not isinstance(v, (list, tuple)):
            raise ProtocolError(f"expected a list, got {type(v).__name__}")
        return [fn(x) for x in v]

    return dec


def _tuple(*fns: Callable[[Any], Any]) -> Callable[[Any], tuple[Any, ...]]:
    def dec(v: Any) -> tuple[Any, ...]:
        if not isinstance(v, (list, tuple)) or len(v) != len(fns):
            raise ProtocolError(f"expected a list of {len(fns)} items")
        return tuple(fn(x) for fn, x in zip(fns, v))

    return dec


def _map(fn: Callable[[Any], Any]) -> Callable[[Any], dict[str, Any]]:
    return lambda v: {_str(k): fn(x) for k, x in _map_of(v).items()}


def _elist(fn: Callable[[Any], Any]) -> Callable[[Any], list[Any]]:
    return lambda v: [fn(x) for x in v]


def _etuple(*fns: Callable[[Any], Any]) -> Callable[[Any], list[Any]]:
    return lambda v: [fn(x) for fn, x in zip(fns, v)]


def _emap(fn: Callable[[Any], Any]) -> Callable[[Any], dict[str, Any]]:
    return lambda v: {k: fn(x) for k, x in v.items()}


def _eopt(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    return lambda v: None if v is None else fn(v)


def _enum(name: str, values: tuple[str, ...], fallback: str | None) -> Callable[[Any], str]:
    def dec(v: Any) -> str:
        if v in values:
            return v
        if fallback is not None:
            return fallback
        raise ProtocolError(f"{name}: unexpected value {v!r}")

    return dec


def _field(d: dict[str, Any], key: str, fn: Callable[[Any], Any], where: str) -> Any:
    try:
        v = d[key]
    except KeyError:
        raise ProtocolError(f"{where}: missing field {key!r}") from None
    try:
        return fn(v)
    except ProtocolError as e:
        raise ProtocolError(f"{where}.{key}: {e}") from None


def _field_or(d: dict[str, Any], key: str, fn: Callable[[Any], Any], where: str, default: Any) -> Any:
    return _field(d, key, fn, where) if key in d else default() if callable(default) else default


def _union_dec(where: str, key: str, table: dict[str, Callable[[Any], Any]]) -> Callable[[Any], Any]:
    def dec(v: Any) -> Any:
        d = _map_of(v)
        tag = d.get(key)
        fn = table.get(tag) if isinstance(tag, str) else None
        if fn is None:
            raise UnknownVariant(where, tag)
        return fn(d)

    return dec


def _union_enc(where: str, key: str, table: dict[type, str]) -> Callable[[Any], dict[str, Any]]:
    def enc(v: Any) -> dict[str, Any]:
        tag = table.get(type(v))
        if tag is None:
            raise ProtocolError(f"{where}: {type(v).__name__} is not a variant")
        return {key: tag, **v.to_wire()}

    return enc


PROTOCOL = "graft-worker"
PROTOCOL_VERSION = (1, 0)
DEFAULT_MAX_FRAME = 67108864


# ---- enums (wire strings) ----

CancelReason = Literal["user", "job_failed", "shutdown"]
CANCEL_REASON_VALUES: tuple[str, ...] = ("user", "job_failed", "shutdown",)
_dec_CancelReason = _enum("CancelReason", CANCEL_REASON_VALUES, None)

ErrorKind = Literal["invalid_input", "out_of_memory", "cancelled", "dependency", "model_load", "unsupported", "worker_crashed", "protocol", "internal", "unknown"]
ERROR_KIND_VALUES: tuple[str, ...] = ("invalid_input", "out_of_memory", "cancelled", "dependency", "model_load", "unsupported", "worker_crashed", "protocol", "internal", "unknown",)
_dec_ErrorKind = _enum("ErrorKind", ERROR_KIND_VALUES, "unknown")

FreeMode = Literal["offload", "unload", "trim"]
FREE_MODE_VALUES: tuple[str, ...] = ("offload", "unload", "trim",)
_dec_FreeMode = _enum("FreeMode", FREE_MODE_VALUES, None)

QueryKind = Literal["model_state", "memory", "values"]
QUERY_KIND_VALUES: tuple[str, ...] = ("model_state", "memory", "values",)
_dec_QueryKind = _enum("QueryKind", QUERY_KIND_VALUES, None)

Residency = Literal["auto", "keep_loaded", "unload_after_use"]
RESIDENCY_VALUES: tuple[str, ...] = ("auto", "keep_loaded", "unload_after_use",)
_dec_Residency = _enum("Residency", RESIDENCY_VALUES, None)

Tier = Literal["gpu", "cpu", "mmap"]
TIER_VALUES: tuple[str, ...] = ("gpu", "cpu", "mmap",)
_dec_Tier = _enum("Tier", TIER_VALUES, None)

TransferMode = Literal["inline", "chunked", "shm", "file"]
TRANSFER_MODE_VALUES: tuple[str, ...] = ("inline", "chunked", "shm", "file",)
_dec_TransferMode = _enum("TransferMode", TRANSFER_MODE_VALUES, None)

WorkerKind = Literal["rust", "python", "native", "wsl2", "comfy_compat", "unknown"]
WORKER_KIND_VALUES: tuple[str, ...] = ("rust", "python", "native", "wsl2", "comfy_compat", "unknown",)
_dec_WorkerKind = _enum("WorkerKind", WORKER_KIND_VALUES, "unknown")


# ---- structs ----

@dataclass(kw_only=True, slots=True)
class AudioChunk:
    """A piece of audio produced while a task runs: `channels` interleaved little-endian f32 samples at
    `sample_rate`, in order per `port`. The host plays or stores it; a task may send none."""

    channels: int
    pcm: bytes
    port: str
    sample_rate: int
    task: int

    @classmethod
    def from_wire(cls, d: Any) -> AudioChunk:
        d = _map_of(d)
        return cls(
            channels=_field(d, "channels", _int, "AudioChunk"),
            pcm=_field(d, "pcm", _bytes, "AudioChunk"),
            port=_field(d, "port", _str, "AudioChunk"),
            sample_rate=_field(d, "sample_rate", _int, "AudioChunk"),
            task=_field(d, "task", _int, "AudioChunk"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "channels": self.channels,
            "pcm": self.pcm,
            "port": self.port,
            "sample_rate": self.sample_rate,
            "task": self.task,
        }


@dataclass(kw_only=True, slots=True)
class Call:
    """Runs a function of a plugin that no node is behind (a step of the assistant). It gets the context a node gets and
    `params` as keyword arguments. Answered like `execute`, but with `done` instead of `result`."""

    # `module:function` in the plugin's own `src`.
    entry: str
    # As in `execute`.
    model_roots: list[str] = field(default_factory=lambda: _list(_str)(_json.loads("[]")))
    params: dict[str, Any] = field(default_factory=lambda: _map(_id)(_json.loads("{}")))
    plugin: str
    task: int

    @classmethod
    def from_wire(cls, d: Any) -> Call:
        d = _map_of(d)
        return cls(
            entry=_field(d, "entry", _str, "Call"),
            model_roots=_field_or(d, "model_roots", _list(_str), "Call", lambda: _list(_str)(_json.loads("[]"))),
            params=_field_or(d, "params", _map(_id), "Call", lambda: _map(_id)(_json.loads("{}"))),
            plugin=_field(d, "plugin", _str, "Call"),
            task=_field(d, "task", _int, "Call"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "entry": self.entry,
            "model_roots": self.model_roots,
            "params": self.params,
            "plugin": self.plugin,
            "task": self.task,
        }


@dataclass(kw_only=True, slots=True)
class Chunk:
    data: bytes
    last: bool
    seq: int
    stream: int

    @classmethod
    def from_wire(cls, d: Any) -> Chunk:
        d = _map_of(d)
        return cls(
            data=_field(d, "data", _bytes, "Chunk"),
            last=_field(d, "last", _bool, "Chunk"),
            seq=_field(d, "seq", _int, "Chunk"),
            stream=_field(d, "stream", _int, "Chunk"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "data": self.data,
            "last": self.last,
            "seq": self.seq,
            "stream": self.stream,
        }


@dataclass(kw_only=True, slots=True)
class DeviceInfo:
    capability: str | None = None
    index: int
    # `cuda` | `rocm` | `mps` | `cpu`.
    kind: str
    name: str
    total_bytes: int

    @classmethod
    def from_wire(cls, d: Any) -> DeviceInfo:
        d = _map_of(d)
        return cls(
            capability=_field_or(d, "capability", _opt(_str), "DeviceInfo", None),
            index=_field(d, "index", _int, "DeviceInfo"),
            kind=_field(d, "kind", _str, "DeviceInfo"),
            name=_field(d, "name", _str, "DeviceInfo"),
            total_bytes=_field(d, "total_bytes", _int, "DeviceInfo"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "capability": self.capability,
            "index": self.index,
            "kind": self.kind,
            "name": self.name,
            "total_bytes": self.total_bytes,
        }


@dataclass(kw_only=True, slots=True)
class EffectCtx:
    approved: bool
    idempotency_key: str

    @classmethod
    def from_wire(cls, d: Any) -> EffectCtx:
        d = _map_of(d)
        return cls(
            approved=_field(d, "approved", _bool, "EffectCtx"),
            idempotency_key=_field(d, "idempotency_key", _str, "EffectCtx"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "idempotency_key": self.idempotency_key,
        }


@dataclass(kw_only=True, slots=True)
class ErrorInfo:
    # Traceback or last stderr lines.
    detail: str | None = None
    hint: str | None = None
    kind: ErrorKind
    # One sentence for the node badge / MCP.
    message: str

    @classmethod
    def from_wire(cls, d: Any) -> ErrorInfo:
        d = _map_of(d)
        return cls(
            detail=_field_or(d, "detail", _opt(_str), "ErrorInfo", None),
            hint=_field_or(d, "hint", _opt(_str), "ErrorInfo", None),
            kind=_field(d, "kind", _dec_ErrorKind, "ErrorInfo"),
            message=_field(d, "message", _str, "ErrorInfo"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "detail": self.detail,
            "hint": self.hint,
            "kind": self.kind,
            "message": self.message,
        }


@dataclass(kw_only=True, slots=True)
class ExecHints:
    device_index: int | None = None
    dtype: str | None = None
    memory_mode: str | None = None
    # Set by the host's one automatic retry after `OutOfMemory` in auto mode.
    oom_retry: bool = False

    @classmethod
    def from_wire(cls, d: Any) -> ExecHints:
        d = _map_of(d)
        return cls(
            device_index=_field_or(d, "device_index", _opt(_int), "ExecHints", None),
            dtype=_field_or(d, "dtype", _opt(_str), "ExecHints", None),
            memory_mode=_field_or(d, "memory_mode", _opt(_str), "ExecHints", None),
            oom_retry=_field_or(d, "oom_retry", _bool, "ExecHints", False),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "device_index": self.device_index,
            "dtype": self.dtype,
            "memory_mode": self.memory_mode,
            "oom_retry": self.oom_retry,
        }


@dataclass(kw_only=True, slots=True)
class Execute:
    cache_key: str | None = None
    # Side-effect nodes only.
    effect: EffectCtx | None = None
    # Implementation entry from the manifest: `graft_core.sampling.nodes:sampler`.
    entry: str
    hints: ExecHints = field(default_factory=lambda: ExecHints.from_wire(_json.loads("{\"device_index\":null,\"dtype\":null,\"memory_mode\":null,\"oom_retry\":false}")))
    inputs: dict[str, ValueDesc]
    job: str
    # The folders searched for models when the task was sent, for files a node or a preview finds by name. Empty (an
    # app before 0.1.1): the worker's `GRAFT_MODEL_DIRS`.
    model_roots: list[str] = field(default_factory=lambda: _list(_str)(_json.loads("[]")))
    node_path: str
    # Full node type id.
    node_type: str
    # The run's outputs folder (`ctx.outputs_dir` of every node); none: the one of `init`.
    outputs_dir: str | None = None
    preview: PreviewSpec
    # Output nodes: manifest and graph JSON to embed, output dir, filename prefix.
    sink: SinkCtx | None = None
    task: int
    # Outputs consumed downstream (others may be skipped).
    want: list[str]

    @classmethod
    def from_wire(cls, d: Any) -> Execute:
        d = _map_of(d)
        return cls(
            cache_key=_field_or(d, "cache_key", _opt(_str), "Execute", None),
            effect=_field_or(d, "effect", _opt(EffectCtx.from_wire), "Execute", None),
            entry=_field(d, "entry", _str, "Execute"),
            hints=_field_or(d, "hints", ExecHints.from_wire, "Execute", lambda: ExecHints.from_wire(_json.loads("{\"device_index\":null,\"dtype\":null,\"memory_mode\":null,\"oom_retry\":false}"))),
            inputs=_field(d, "inputs", _map(ValueDesc.from_wire), "Execute"),
            job=_field(d, "job", _str, "Execute"),
            model_roots=_field_or(d, "model_roots", _list(_str), "Execute", lambda: _list(_str)(_json.loads("[]"))),
            node_path=_field(d, "node_path", _str, "Execute"),
            node_type=_field(d, "node_type", _str, "Execute"),
            outputs_dir=_field_or(d, "outputs_dir", _opt(_str), "Execute", None),
            preview=_field(d, "preview", PreviewSpec.from_wire, "Execute"),
            sink=_field_or(d, "sink", _opt(SinkCtx.from_wire), "Execute", None),
            task=_field(d, "task", _int, "Execute"),
            want=_field(d, "want", _list(_str), "Execute"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "effect": _eopt(EffectCtx.to_wire)(self.effect),
            "entry": self.entry,
            "hints": ExecHints.to_wire(self.hints),
            "inputs": _emap(ValueDesc.to_wire)(self.inputs),
            "job": self.job,
            "model_roots": self.model_roots,
            "node_path": self.node_path,
            "node_type": self.node_type,
            "outputs_dir": self.outputs_dir,
            "preview": PreviewSpec.to_wire(self.preview),
            "sink": _eopt(SinkCtx.to_wire)(self.sink),
            "task": self.task,
            "want": self.want,
        }


@dataclass(kw_only=True, slots=True)
class Hello:
    devices: list[DeviceInfo]
    # Messages beyond protocol 1.0 this worker knows ([`FEATURE_LIVE`]).
    features: list[str] = None
    max_frame: int
    pid: int
    protocol: str
    runtime: RuntimeInfo
    sdk_version: str
    # What this worker can do; the host picks the transfer mode per edge.
    transfer: list[TransferMode]
    version: tuple[int, int]
    worker_kind: WorkerKind

    @classmethod
    def from_wire(cls, d: Any) -> Hello:
        d = _map_of(d)
        return cls(
            devices=_field(d, "devices", _list(DeviceInfo.from_wire), "Hello"),
            features=_field_or(d, "features", _list(_str), "Hello", None),
            max_frame=_field(d, "max_frame", _int, "Hello"),
            pid=_field(d, "pid", _int, "Hello"),
            protocol=_field(d, "protocol", _str, "Hello"),
            runtime=_field(d, "runtime", RuntimeInfo.from_wire, "Hello"),
            sdk_version=_field(d, "sdk_version", _str, "Hello"),
            transfer=_field(d, "transfer", _list(_dec_TransferMode), "Hello"),
            version=_field(d, "version", _tuple(_int, _int), "Hello"),
            worker_kind=_field(d, "worker_kind", _dec_WorkerKind, "Hello"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "devices": _elist(DeviceInfo.to_wire)(self.devices),
            "features": self.features,
            "max_frame": self.max_frame,
            "pid": self.pid,
            "protocol": self.protocol,
            "runtime": RuntimeInfo.to_wire(self.runtime),
            "sdk_version": self.sdk_version,
            "transfer": self.transfer,
            "version": self.version,
            "worker_kind": self.worker_kind,
        }


@dataclass(kw_only=True, slots=True)
class ImageChunk:
    """A picture of output `port` that is finished while the task still runs, small: RGB8, at most 512 px a side. `index`
    counts the pictures of the port from 0; of several that come at once only the last is sent."""

    height: int
    index: int
    port: str
    rgb: bytes
    task: int
    width: int

    @classmethod
    def from_wire(cls, d: Any) -> ImageChunk:
        d = _map_of(d)
        return cls(
            height=_field(d, "height", _int, "ImageChunk"),
            index=_field(d, "index", _int, "ImageChunk"),
            port=_field(d, "port", _str, "ImageChunk"),
            rgb=_field(d, "rgb", _bytes, "ImageChunk"),
            task=_field(d, "task", _int, "ImageChunk"),
            width=_field(d, "width", _int, "ImageChunk"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "height": self.height,
            "index": self.index,
            "port": self.port,
            "rgb": self.rgb,
            "task": self.task,
            "width": self.width,
        }


@dataclass(kw_only=True, slots=True)
class Init:
    dirs: WorkerDirs
    env_id: str
    log_level: str
    # Host prefix ↔ worker prefix (WSL2: `C:\` ↔ `/mnt/c`); empty natively.
    path_map: list[tuple[str, str]] = field(default_factory=lambda: _list(_tuple(_str, _str))(_json.loads("[]")))
    plugins: list[PluginLoad]
    settings: WorkerSettings
    # Segment name prefix, unique per app instance.
    shm_prefix: str
    worker_id: str

    @classmethod
    def from_wire(cls, d: Any) -> Init:
        d = _map_of(d)
        return cls(
            dirs=_field(d, "dirs", WorkerDirs.from_wire, "Init"),
            env_id=_field(d, "env_id", _str, "Init"),
            log_level=_field(d, "log_level", _str, "Init"),
            path_map=_field_or(d, "path_map", _list(_tuple(_str, _str)), "Init", lambda: _list(_tuple(_str, _str))(_json.loads("[]"))),
            plugins=_field(d, "plugins", _list(PluginLoad.from_wire), "Init"),
            settings=_field(d, "settings", WorkerSettings.from_wire, "Init"),
            shm_prefix=_field(d, "shm_prefix", _str, "Init"),
            worker_id=_field(d, "worker_id", _str, "Init"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "dirs": WorkerDirs.to_wire(self.dirs),
            "env_id": self.env_id,
            "log_level": self.log_level,
            "path_map": self.path_map,
            "plugins": _elist(PluginLoad.to_wire)(self.plugins),
            "settings": WorkerSettings.to_wire(self.settings),
            "shm_prefix": self.shm_prefix,
            "worker_id": self.worker_id,
        }


@dataclass(kw_only=True, slots=True)
class Live:
    """New values of a running task's live inputs, where the sound it streams is played, and the wish that it finishes. Every
    part may be missing: it is then as before."""

    # End early and return what there is.
    finish: bool = False
    playback: Playback | None = None
    task: int
    # The inputs that changed, checked against their ports.
    values: dict[str, ValueDesc] = None

    @classmethod
    def from_wire(cls, d: Any) -> Live:
        d = _map_of(d)
        return cls(
            finish=_field_or(d, "finish", _bool, "Live", False),
            playback=_field_or(d, "playback", _opt(Playback.from_wire), "Live", None),
            task=_field(d, "task", _int, "Live"),
            values=_field_or(d, "values", _map(ValueDesc.from_wire), "Live", None),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "finish": self.finish,
            "playback": _eopt(Playback.to_wire)(self.playback),
            "task": self.task,
            "values": _emap(ValueDesc.to_wire)(self.values),
        }


@dataclass(kw_only=True, slots=True)
class LogLine:
    level: str
    logger: str | None = None
    message: str
    task: int | None = None

    @classmethod
    def from_wire(cls, d: Any) -> LogLine:
        d = _map_of(d)
        return cls(
            level=_field(d, "level", _str, "LogLine"),
            logger=_field_or(d, "logger", _opt(_str), "LogLine", None),
            message=_field(d, "message", _str, "LogLine"),
            task=_field_or(d, "task", _opt(_int), "LogLine", None),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "logger": self.logger,
            "message": self.message,
            "task": self.task,
        }


@dataclass(kw_only=True, slots=True)
class MemInfo:
    free: int
    reserved: int | None = None
    total: int

    @classmethod
    def from_wire(cls, d: Any) -> MemInfo:
        d = _map_of(d)
        return cls(
            free=_field(d, "free", _int, "MemInfo"),
            reserved=_field_or(d, "reserved", _opt(_int), "MemInfo", None),
            total=_field(d, "total", _int, "MemInfo"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "free": self.free,
            "reserved": self.reserved,
            "total": self.total,
        }


@dataclass(kw_only=True, slots=True)
class MemPart:
    """One tensor storage or buffer. Values that share it name the same `storage`, so it counts once."""

    bytes: int
    # A number the worker gives the storage for as long as a resident value uses it.
    storage: int
    # On the accelerator instead of in RAM.
    vram: bool = False

    @classmethod
    def from_wire(cls, d: Any) -> MemPart:
        d = _map_of(d)
        return cls(
            bytes=_field(d, "bytes", _int, "MemPart"),
            storage=_field(d, "storage", _int, "MemPart"),
            vram=_field_or(d, "vram", _bool, "MemPart", False),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "bytes": self.bytes,
            "storage": self.storage,
            "vram": self.vram,
        }


@dataclass(kw_only=True, slots=True)
class ModelEntryState:
    arch: str | None = None
    # Last used by a `call`, not by a node: the assistant's model.
    assistant: bool = False
    bytes: int
    key: str
    label: str
    last_used_ms: int
    # In use by the running call (cannot move right now).
    pinned: bool
    residency: Residency = "auto"
    tier: Tier

    @classmethod
    def from_wire(cls, d: Any) -> ModelEntryState:
        d = _map_of(d)
        return cls(
            arch=_field_or(d, "arch", _opt(_str), "ModelEntryState", None),
            assistant=_field_or(d, "assistant", _bool, "ModelEntryState", False),
            bytes=_field(d, "bytes", _int, "ModelEntryState"),
            key=_field(d, "key", _str, "ModelEntryState"),
            label=_field(d, "label", _str, "ModelEntryState"),
            last_used_ms=_field(d, "last_used_ms", _int, "ModelEntryState"),
            pinned=_field(d, "pinned", _bool, "ModelEntryState"),
            residency=_field_or(d, "residency", _dec_Residency, "ModelEntryState", "auto"),
            tier=_field(d, "tier", _dec_Tier, "ModelEntryState"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "assistant": self.assistant,
            "bytes": self.bytes,
            "key": self.key,
            "label": self.label,
            "last_used_ms": self.last_used_ms,
            "pinned": self.pinned,
            "residency": self.residency,
            "tier": self.tier,
        }


@dataclass(kw_only=True, slots=True)
class ModelState:
    entries: list[ModelEntryState]
    # Host memory the worker holds pinned (page-locked) for accelerator transfers, group offloading's
    # copies included; counted against `ram_budget_bytes`.
    pinned_host_bytes: int | None = None
    ram: MemInfo
    # Set when this frame answers a `model_cmd` or `query` (its `req`); `None` for the frames that
    # follow a task or a residency change.
    reply_to: int | None = None
    vram: MemInfo | None = None

    @classmethod
    def from_wire(cls, d: Any) -> ModelState:
        d = _map_of(d)
        return cls(
            entries=_field(d, "entries", _list(ModelEntryState.from_wire), "ModelState"),
            pinned_host_bytes=_field_or(d, "pinned_host_bytes", _opt(_int), "ModelState", None),
            ram=_field(d, "ram", MemInfo.from_wire, "ModelState"),
            reply_to=_field_or(d, "reply_to", _opt(_int), "ModelState", None),
            vram=_field_or(d, "vram", _opt(MemInfo.from_wire), "ModelState", None),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "entries": _elist(ModelEntryState.to_wire)(self.entries),
            "pinned_host_bytes": self.pinned_host_bytes,
            "ram": MemInfo.to_wire(self.ram),
            "reply_to": self.reply_to,
            "vram": _eopt(MemInfo.to_wire)(self.vram),
        }


@dataclass(kw_only=True, slots=True)
class Playback:
    """How far a streamed sound has been heard."""

    # `false`: paused, or waiting for more sound.
    playing: bool
    # Seconds from its start; none: nobody plays it (any more).
    position_s: float | None = None

    @classmethod
    def from_wire(cls, d: Any) -> Playback:
        d = _map_of(d)
        return cls(
            playing=_field(d, "playing", _bool, "Playback"),
            position_s=_field_or(d, "position_s", _opt(_float), "Playback", None),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "playing": self.playing,
            "position_s": self.position_s,
        }


@dataclass(kw_only=True, slots=True)
class PluginFailure:
    """A plugin that did not load, or that needs one that did not."""

    error: ErrorInfo
    plugin: str

    @classmethod
    def from_wire(cls, d: Any) -> PluginFailure:
        d = _map_of(d)
        return cls(
            error=_field(d, "error", ErrorInfo.from_wire, "PluginFailure"),
            plugin=_field(d, "plugin", _str, "PluginFailure"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "error": ErrorInfo.to_wire(self.error),
            "plugin": self.plugin,
        }


@dataclass(kw_only=True, slots=True)
class PluginLoad:
    # The hash of what a run depends on (node ids, versions, entries, port names and types). The worker
    # refuses a plugin whose declarations give another one. Without it `manifest_hash` decides.
    interface_hash: str | None = None
    # The hash of all declarations. The worker warns when its own differs: the manifest is stale.
    manifest_hash: str
    name: str
    root: str
    version: str

    @classmethod
    def from_wire(cls, d: Any) -> PluginLoad:
        d = _map_of(d)
        return cls(
            interface_hash=_field_or(d, "interface_hash", _opt(_str), "PluginLoad", None),
            manifest_hash=_field(d, "manifest_hash", _str, "PluginLoad"),
            name=_field(d, "name", _str, "PluginLoad"),
            root=_field(d, "root", _str, "PluginLoad"),
            version=_field(d, "version", _str, "PluginLoad"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "interface_hash": self.interface_hash,
            "manifest_hash": self.manifest_hash,
            "name": self.name,
            "root": self.root,
            "version": self.version,
        }


@dataclass(kw_only=True, slots=True)
class Preview:
    """Cheap latent→RGB preview, RGB8, ≤ `max_side`, at most every `min_interval_ms`."""

    height: int
    rgb: bytes
    step: int
    task: int
    width: int

    @classmethod
    def from_wire(cls, d: Any) -> Preview:
        d = _map_of(d)
        return cls(
            height=_field(d, "height", _int, "Preview"),
            rgb=_field(d, "rgb", _bytes, "Preview"),
            step=_field(d, "step", _int, "Preview"),
            task=_field(d, "task", _int, "Preview"),
            width=_field(d, "width", _int, "Preview"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "height": self.height,
            "rgb": self.rgb,
            "step": self.step,
            "task": self.task,
            "width": self.width,
        }


@dataclass(kw_only=True, slots=True)
class PreviewSpec:
    enabled: bool
    max_side: int
    # `latent_rgb` | `taesd` | `none`; empty: the method the worker started with.
    method: str = ""
    min_interval_ms: int

    @classmethod
    def from_wire(cls, d: Any) -> PreviewSpec:
        d = _map_of(d)
        return cls(
            enabled=_field(d, "enabled", _bool, "PreviewSpec"),
            max_side=_field(d, "max_side", _int, "PreviewSpec"),
            method=_field_or(d, "method", _str, "PreviewSpec", ""),
            min_interval_ms=_field(d, "min_interval_ms", _int, "PreviewSpec"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "max_side": self.max_side,
            "method": self.method,
            "min_interval_ms": self.min_interval_ms,
        }


@dataclass(kw_only=True, slots=True)
class Progress:
    # `load` | `encode` | `sample` | `decode` | `upscale` | `detect` | `hash` | `other`.
    activity: str
    message: str | None = None
    step: int
    task: int
    total: int

    @classmethod
    def from_wire(cls, d: Any) -> Progress:
        d = _map_of(d)
        return cls(
            activity=_field(d, "activity", _str, "Progress"),
            message=_field_or(d, "message", _opt(_str), "Progress", None),
            step=_field(d, "step", _int, "Progress"),
            task=_field(d, "task", _int, "Progress"),
            total=_field(d, "total", _int, "Progress"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "activity": self.activity,
            "message": self.message,
            "step": self.step,
            "task": self.task,
            "total": self.total,
        }


@dataclass(kw_only=True, slots=True)
class Ready:
    # Plugins this worker left out, and why. The others are served.
    failed: list[PluginFailure] = field(default_factory=lambda: _list(PluginFailure.from_wire)(_json.loads("[]")))
    # Full node type ids this worker serves.
    nodes: list[str]
    warnings: list[str] = field(default_factory=lambda: _list(_str)(_json.loads("[]")))

    @classmethod
    def from_wire(cls, d: Any) -> Ready:
        d = _map_of(d)
        return cls(
            failed=_field_or(d, "failed", _list(PluginFailure.from_wire), "Ready", lambda: _list(PluginFailure.from_wire)(_json.loads("[]"))),
            nodes=_field(d, "nodes", _list(_str), "Ready"),
            warnings=_field_or(d, "warnings", _list(_str), "Ready", lambda: _list(_str)(_json.loads("[]"))),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "failed": _elist(PluginFailure.to_wire)(self.failed),
            "nodes": self.nodes,
            "warnings": self.warnings,
        }


@dataclass(kw_only=True, slots=True)
class RuntimeInfo:
    cuda: str | None = None
    platform: str
    python: str | None = None
    torch: str | None = None

    @classmethod
    def from_wire(cls, d: Any) -> RuntimeInfo:
        d = _map_of(d)
        return cls(
            cuda=_field_or(d, "cuda", _opt(_str), "RuntimeInfo", None),
            platform=_field(d, "platform", _str, "RuntimeInfo"),
            python=_field_or(d, "python", _opt(_str), "RuntimeInfo", None),
            torch=_field_or(d, "torch", _opt(_str), "RuntimeInfo", None),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "cuda": self.cuda,
            "platform": self.platform,
            "python": self.python,
            "torch": self.torch,
        }


@dataclass(kw_only=True, slots=True)
class ShmRef:
    """A tensor bundle in a shared-memory segment. The creator keeps the segment alive until the
    reader answers `TransferDone`. `len` is the bundle length; the segment may be larger (pooled)."""

    len: int
    # Non-tensor metadata of the bundle (opaque values).
    meta: Any = None
    segment: str
    tensors: list[TensorView]

    @classmethod
    def from_wire(cls, d: Any) -> ShmRef:
        d = _map_of(d)
        return cls(
            len=_field(d, "len", _int, "ShmRef"),
            meta=_field_or(d, "meta", _id, "ShmRef", None),
            segment=_field(d, "segment", _str, "ShmRef"),
            tensors=_field(d, "tensors", _list(TensorView.from_wire), "ShmRef"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "len": self.len,
            "meta": self.meta,
            "segment": self.segment,
            "tensors": _elist(TensorView.to_wire)(self.tensors),
        }


@dataclass(kw_only=True, slots=True)
class SinkCtx:
    filename_prefix: str
    graph_json: str
    manifest_json: str
    # The folders searched for models when the task was sent (a merge node tells where its file can be picked).
    model_roots: list[str] = field(default_factory=lambda: _list(_str)(_json.loads("[]")))
    output_dir: str

    @classmethod
    def from_wire(cls, d: Any) -> SinkCtx:
        d = _map_of(d)
        return cls(
            filename_prefix=_field(d, "filename_prefix", _str, "SinkCtx"),
            graph_json=_field(d, "graph_json", _str, "SinkCtx"),
            manifest_json=_field(d, "manifest_json", _str, "SinkCtx"),
            model_roots=_field_or(d, "model_roots", _list(_str), "SinkCtx", lambda: _list(_str)(_json.loads("[]"))),
            output_dir=_field(d, "output_dir", _str, "SinkCtx"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "filename_prefix": self.filename_prefix,
            "graph_json": self.graph_json,
            "manifest_json": self.manifest_json,
            "model_roots": self.model_roots,
            "output_dir": self.output_dir,
        }


@dataclass(kw_only=True, slots=True)
class TaskStats:
    memory_mode: str | None = None
    ms: int
    peak_vram_bytes: int | None = None
    # What the resident values this task made hold, and the inputs whose size it changed (a clip that
    # read its frames). The host bounds its result cache by these numbers.
    sizes: list[ValueSize] = field(default_factory=lambda: _list(ValueSize.from_wire)(_json.loads("[]")))

    @classmethod
    def from_wire(cls, d: Any) -> TaskStats:
        d = _map_of(d)
        return cls(
            memory_mode=_field_or(d, "memory_mode", _opt(_str), "TaskStats", None),
            ms=_field(d, "ms", _int, "TaskStats"),
            peak_vram_bytes=_field_or(d, "peak_vram_bytes", _opt(_int), "TaskStats", None),
            sizes=_field_or(d, "sizes", _list(ValueSize.from_wire), "TaskStats", lambda: _list(ValueSize.from_wire)(_json.loads("[]"))),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "memory_mode": self.memory_mode,
            "ms": self.ms,
            "peak_vram_bytes": self.peak_vram_bytes,
            "sizes": _elist(ValueSize.to_wire)(self.sizes),
        }


@dataclass(kw_only=True, slots=True)
class TensorView:
    """Contiguous, 64-byte aligned, little-endian."""

    # safetensors dtype names: `F32`, `F16`, `BF16`, `U8`, `F8_E4M3`, …
    dtype: str
    name: str
    offset: int
    shape: list[int]

    @classmethod
    def from_wire(cls, d: Any) -> TensorView:
        d = _map_of(d)
        return cls(
            dtype=_field(d, "dtype", _str, "TensorView"),
            name=_field(d, "name", _str, "TensorView"),
            offset=_field(d, "offset", _int, "TensorView"),
            shape=_field(d, "shape", _list(_int), "TensorView"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "name": self.name,
            "offset": self.offset,
            "shape": self.shape,
        }


@dataclass(kw_only=True, slots=True)
class TextChunk:
    """A piece of text a task writes while it runs, in order per task. `port`: the output it belongs to, or for a `call`
    what it is (the assistant: `answer`, `thinking`, `tool`)."""

    port: str
    task: int
    text: str

    @classmethod
    def from_wire(cls, d: Any) -> TextChunk:
        d = _map_of(d)
        return cls(
            port=_field(d, "port", _str, "TextChunk"),
            task=_field(d, "task", _int, "TextChunk"),
            text=_field(d, "text", _str, "TextChunk"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "port": self.port,
            "task": self.task,
            "text": self.text,
        }


@dataclass(kw_only=True, slots=True)
class ValueDesc:
    meta: ValueMeta = field(default_factory=lambda: _dec_ValueMeta(_json.loads("{\"meta\":\"none\"}")))
    repr: ValueRepr
    ty: str

    @classmethod
    def from_wire(cls, d: Any) -> ValueDesc:
        d = _map_of(d)
        return cls(
            meta=_field_or(d, "meta", _dec_ValueMeta, "ValueDesc", lambda: _dec_ValueMeta(_json.loads("{\"meta\":\"none\"}"))),
            repr=_field(d, "repr", _dec_ValueRepr, "ValueDesc"),
            ty=_field(d, "ty", _str, "ValueDesc"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "meta": _enc_ValueMeta(self.meta),
            "repr": _enc_ValueRepr(self.repr),
            "ty": self.ty,
        }


@dataclass(kw_only=True, slots=True)
class ValueSize:
    """The memory one resident value holds: every tensor storage and buffer it reaches. Models it refers to
    are not part of it (`ModelState` lists those)."""

    id: int
    parts: list[MemPart]

    @classmethod
    def from_wire(cls, d: Any) -> ValueSize:
        d = _map_of(d)
        return cls(
            id=_field(d, "id", _int, "ValueSize"),
            parts=_field(d, "parts", _list(MemPart.from_wire), "ValueSize"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "parts": _elist(MemPart.to_wire)(self.parts),
        }


@dataclass(kw_only=True, slots=True)
class WorkerDirs:
    cache: str
    outputs: str
    temp: str

    @classmethod
    def from_wire(cls, d: Any) -> WorkerDirs:
        d = _map_of(d)
        return cls(
            cache=_field(d, "cache", _str, "WorkerDirs"),
            outputs=_field(d, "outputs", _str, "WorkerDirs"),
            temp=_field(d, "temp", _str, "WorkerDirs"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "cache": self.cache,
            "outputs": self.outputs,
            "temp": self.temp,
        }


@dataclass(kw_only=True, slots=True)
class WorkerSettings:
    # `sdpa` (default).
    attention: str
    deterministic: bool
    device_index: int
    # `auto` | `gpu` | `model_offload` | `sequential_offload`.
    memory_mode: str
    # `latent_rgb` (cheap linear map) | `none`.
    preview_method: str
    ram_budget_bytes: int | None = None
    # Available system memory below which idle models leave RAM before another one comes in.
    ram_keep_free_bytes: int | None = None
    vram_budget_bytes: int | None = None

    @classmethod
    def from_wire(cls, d: Any) -> WorkerSettings:
        d = _map_of(d)
        return cls(
            attention=_field(d, "attention", _str, "WorkerSettings"),
            deterministic=_field(d, "deterministic", _bool, "WorkerSettings"),
            device_index=_field(d, "device_index", _int, "WorkerSettings"),
            memory_mode=_field(d, "memory_mode", _str, "WorkerSettings"),
            preview_method=_field(d, "preview_method", _str, "WorkerSettings"),
            ram_budget_bytes=_field_or(d, "ram_budget_bytes", _opt(_int), "WorkerSettings", None),
            ram_keep_free_bytes=_field_or(d, "ram_keep_free_bytes", _opt(_int), "WorkerSettings", None),
            vram_budget_bytes=_field_or(d, "vram_budget_bytes", _opt(_int), "WorkerSettings", None),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "attention": self.attention,
            "deterministic": self.deterministic,
            "device_index": self.device_index,
            "memory_mode": self.memory_mode,
            "preview_method": self.preview_method,
            "ram_budget_bytes": self.ram_budget_bytes,
            "ram_keep_free_bytes": self.ram_keep_free_bytes,
            "vram_budget_bytes": self.vram_budget_bytes,
        }


# ---- inline union variants ----

@dataclass(kw_only=True, slots=True)
class HostCancel:
    reason: CancelReason
    task: int

    @classmethod
    def from_wire(cls, d: Any) -> HostCancel:
        d = _map_of(d)
        return cls(
            reason=_field(d, "reason", _dec_CancelReason, "HostCancel"),
            task=_field(d, "task", _int, "HostCancel"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "task": self.task,
        }


@dataclass(kw_only=True, slots=True)
class HostRelease:
    """Drop worker-resident values."""

    values: list[int]

    @classmethod
    def from_wire(cls, d: Any) -> HostRelease:
        d = _map_of(d)
        return cls(
            values=_field(d, "values", _list(_int), "HostRelease"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "values": self.values,
        }


@dataclass(kw_only=True, slots=True)
class HostExport:
    """Materialise a value for the host (previews, outputs, disk cache, cross-environment edges)."""

    mode: TransferMode
    req: int
    value: int

    @classmethod
    def from_wire(cls, d: Any) -> HostExport:
        d = _map_of(d)
        return cls(
            mode=_field(d, "mode", _dec_TransferMode, "HostExport"),
            req=_field(d, "req", _int, "HostExport"),
            value=_field(d, "value", _int, "HostExport"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "req": self.req,
            "value": self.value,
        }


@dataclass(kw_only=True, slots=True)
class HostImport:
    """A host-provided value (shm / chunks / file)."""

    desc: ValueDesc
    req: int
    value: int

    @classmethod
    def from_wire(cls, d: Any) -> HostImport:
        d = _map_of(d)
        return cls(
            desc=_field(d, "desc", ValueDesc.from_wire, "HostImport"),
            req=_field(d, "req", _int, "HostImport"),
            value=_field(d, "value", _int, "HostImport"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "desc": ValueDesc.to_wire(self.desc),
            "req": self.req,
            "value": self.value,
        }


@dataclass(kw_only=True, slots=True)
class HostTransferDone:
    """The host finished reading a worker-created shm segment; the worker may unlink it."""

    segment: str

    @classmethod
    def from_wire(cls, d: Any) -> HostTransferDone:
        d = _map_of(d)
        return cls(
            segment=_field(d, "segment", _str, "HostTransferDone"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "segment": self.segment,
        }


@dataclass(kw_only=True, slots=True)
class HostModelCmd:
    cmd: ModelCmd
    req: int

    @classmethod
    def from_wire(cls, d: Any) -> HostModelCmd:
        d = _map_of(d)
        return cls(
            cmd=_field(d, "cmd", _dec_ModelCmd, "HostModelCmd"),
            req=_field(d, "req", _int, "HostModelCmd"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "cmd": _enc_ModelCmd(self.cmd),
            "req": self.req,
        }


@dataclass(kw_only=True, slots=True)
class HostQuery:
    req: int
    what: QueryKind

    @classmethod
    def from_wire(cls, d: Any) -> HostQuery:
        d = _map_of(d)
        return cls(
            req=_field(d, "req", _int, "HostQuery"),
            what=_field(d, "what", _dec_QueryKind, "HostQuery"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "req": self.req,
            "what": self.what,
        }


@dataclass(kw_only=True, slots=True)
class HostPing:
    nonce: int

    @classmethod
    def from_wire(cls, d: Any) -> HostPing:
        d = _map_of(d)
        return cls(
            nonce=_field(d, "nonce", _int, "HostPing"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "nonce": self.nonce,
        }


@dataclass(kw_only=True, slots=True)
class HostShutdown:
    grace_ms: int

    @classmethod
    def from_wire(cls, d: Any) -> HostShutdown:
        d = _map_of(d)
        return cls(
            grace_ms=_field(d, "grace_ms", _int, "HostShutdown"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "grace_ms": self.grace_ms,
        }


@dataclass(kw_only=True, slots=True)
class ModelCmdUnload:
    key: str

    @classmethod
    def from_wire(cls, d: Any) -> ModelCmdUnload:
        d = _map_of(d)
        return cls(
            key=_field(d, "key", _str, "ModelCmdUnload"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "key": self.key,
        }


@dataclass(kw_only=True, slots=True)
class ModelCmdUnloadAll:
    pass

    @classmethod
    def from_wire(cls, d: Any) -> ModelCmdUnloadAll:
        d = _map_of(d)
        return cls()

    def to_wire(self) -> dict[str, Any]:
        return {}


@dataclass(kw_only=True, slots=True)
class ModelCmdOffload:
    key: str
    tier: Tier

    @classmethod
    def from_wire(cls, d: Any) -> ModelCmdOffload:
        d = _map_of(d)
        return cls(
            key=_field(d, "key", _str, "ModelCmdOffload"),
            tier=_field(d, "tier", _dec_Tier, "ModelCmdOffload"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "tier": self.tier,
        }


@dataclass(kw_only=True, slots=True)
class ModelCmdTrimVram:
    """Offload LRU unpinned models until free ≥ target."""

    target_free: int

    @classmethod
    def from_wire(cls, d: Any) -> ModelCmdTrimVram:
        d = _map_of(d)
        return cls(
            target_free=_field(d, "target_free", _int, "ModelCmdTrimVram"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "target_free": self.target_free,
        }


@dataclass(kw_only=True, slots=True)
class ModelCmdPrefetch:
    """Warm the next model set into CPU RAM while the GPU is busy."""

    descriptor: Any
    tier: Tier

    @classmethod
    def from_wire(cls, d: Any) -> ModelCmdPrefetch:
        d = _map_of(d)
        return cls(
            descriptor=_field(d, "descriptor", _id, "ModelCmdPrefetch"),
            tier=_field(d, "tier", _dec_Tier, "ModelCmdPrefetch"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "descriptor": self.descriptor,
            "tier": self.tier,
        }


@dataclass(kw_only=True, slots=True)
class ModelCmdFreeVram:
    """The Free VRAM node and the app's Free VRAM action: move (or drop) every unpinned model that is
    not kept loaded, then empty the accelerator cache and the pinned host cache. `target_free`
    (bytes) is used by `trim` only."""

    mode: FreeMode
    target_free: int | None = None

    @classmethod
    def from_wire(cls, d: Any) -> ModelCmdFreeVram:
        d = _map_of(d)
        return cls(
            mode=_field(d, "mode", _dec_FreeMode, "ModelCmdFreeVram"),
            target_free=_field_or(d, "target_free", _opt(_int), "ModelCmdFreeVram", None),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "target_free": self.target_free,
        }


@dataclass(kw_only=True, slots=True)
class ModelCmdYieldCard:
    """A run takes the card: the models a `call` used leave the accelerator. They stay in RAM while `keep_ram` bytes
    remain available beside them, else they are dropped to their file."""

    keep_ram: int

    @classmethod
    def from_wire(cls, d: Any) -> ModelCmdYieldCard:
        d = _map_of(d)
        return cls(
            keep_ram=_field(d, "keep_ram", _int, "ModelCmdYieldCard"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "keep_ram": self.keep_ram,
        }


@dataclass(kw_only=True, slots=True)
class ValueMetaNone:
    pass

    @classmethod
    def from_wire(cls, d: Any) -> ValueMetaNone:
        d = _map_of(d)
        return cls()

    def to_wire(self) -> dict[str, Any]:
        return {}


@dataclass(kw_only=True, slots=True)
class ValueMetaImage:
    batch: int
    channels: int
    height: int
    width: int

    @classmethod
    def from_wire(cls, d: Any) -> ValueMetaImage:
        d = _map_of(d)
        return cls(
            batch=_field(d, "batch", _int, "ValueMetaImage"),
            channels=_field(d, "channels", _int, "ValueMetaImage"),
            height=_field(d, "height", _int, "ValueMetaImage"),
            width=_field(d, "width", _int, "ValueMetaImage"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "batch": self.batch,
            "channels": self.channels,
            "height": self.height,
            "width": self.width,
        }


@dataclass(kw_only=True, slots=True)
class ValueMetaMask:
    batch: int
    height: int
    width: int

    @classmethod
    def from_wire(cls, d: Any) -> ValueMetaMask:
        d = _map_of(d)
        return cls(
            batch=_field(d, "batch", _int, "ValueMetaMask"),
            height=_field(d, "height", _int, "ValueMetaMask"),
            width=_field(d, "width", _int, "ValueMetaMask"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "batch": self.batch,
            "height": self.height,
            "width": self.width,
        }


@dataclass(kw_only=True, slots=True)
class ValueMetaLatent:
    """`height`/`width` are latent cells; a video latent adds `frames` (latent frames), an audio
    latent `length` (latent frames), a joint latent the shape of each named part."""

    arch: str
    batch: int
    channels: int
    frames: int | None = None
    height: int
    length: int | None = None
    noise_mask: bool
    parts: dict[str, list[int]] = field(default_factory=lambda: _map(_list(_int))(_json.loads("{}")))
    width: int

    @classmethod
    def from_wire(cls, d: Any) -> ValueMetaLatent:
        d = _map_of(d)
        return cls(
            arch=_field(d, "arch", _str, "ValueMetaLatent"),
            batch=_field(d, "batch", _int, "ValueMetaLatent"),
            channels=_field(d, "channels", _int, "ValueMetaLatent"),
            frames=_field_or(d, "frames", _opt(_int), "ValueMetaLatent", None),
            height=_field(d, "height", _int, "ValueMetaLatent"),
            length=_field_or(d, "length", _opt(_int), "ValueMetaLatent", None),
            noise_mask=_field(d, "noise_mask", _bool, "ValueMetaLatent"),
            parts=_field_or(d, "parts", _map(_list(_int)), "ValueMetaLatent", lambda: _map(_list(_int))(_json.loads("{}"))),
            width=_field(d, "width", _int, "ValueMetaLatent"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "batch": self.batch,
            "channels": self.channels,
            "frames": self.frames,
            "height": self.height,
            "length": self.length,
            "noise_mask": self.noise_mask,
            "parts": self.parts,
            "width": self.width,
        }


@dataclass(kw_only=True, slots=True)
class ValueMetaConditioning:
    arch: str
    entries: int
    tokens: int

    @classmethod
    def from_wire(cls, d: Any) -> ValueMetaConditioning:
        d = _map_of(d)
        return cls(
            arch=_field(d, "arch", _str, "ValueMetaConditioning"),
            entries=_field(d, "entries", _int, "ValueMetaConditioning"),
            tokens=_field(d, "tokens", _int, "ValueMetaConditioning"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "entries": self.entries,
            "tokens": self.tokens,
        }


@dataclass(kw_only=True, slots=True)
class ValueMetaModel:
    arch: str
    name: str
    patches: int
    prediction: str | None = None
    sha256: str | None = None

    @classmethod
    def from_wire(cls, d: Any) -> ValueMetaModel:
        d = _map_of(d)
        return cls(
            arch=_field(d, "arch", _str, "ValueMetaModel"),
            name=_field(d, "name", _str, "ValueMetaModel"),
            patches=_field(d, "patches", _int, "ValueMetaModel"),
            prediction=_field_or(d, "prediction", _opt(_str), "ValueMetaModel", None),
            sha256=_field_or(d, "sha256", _opt(_str), "ValueMetaModel", None),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "name": self.name,
            "patches": self.patches,
            "prediction": self.prediction,
            "sha256": self.sha256,
        }


@dataclass(kw_only=True, slots=True)
class ValueMetaVae:
    """`can_encode = false` for decoder-only VAEs."""

    arch: str
    can_encode: bool

    @classmethod
    def from_wire(cls, d: Any) -> ValueMetaVae:
        d = _map_of(d)
        return cls(
            arch=_field(d, "arch", _str, "ValueMetaVae"),
            can_encode=_field(d, "can_encode", _bool, "ValueMetaVae"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "can_encode": self.can_encode,
        }


@dataclass(kw_only=True, slots=True)
class ValueMetaAudio:
    batch: int | None = None
    channels: int
    duration_ms: int | None = None
    labels: list[str] = field(default_factory=lambda: _list(_str)(_json.loads("[]")))
    # A temp WAV of this sound the worker wrote because a node view plays the port (`stems`
    # sources, an `audio_range` source): the engine records it as the port's preview output.
    preview: str | None = None
    sample_rate: int
    samples: int

    @classmethod
    def from_wire(cls, d: Any) -> ValueMetaAudio:
        d = _map_of(d)
        return cls(
            batch=_field_or(d, "batch", _opt(_int), "ValueMetaAudio", None),
            channels=_field(d, "channels", _int, "ValueMetaAudio"),
            duration_ms=_field_or(d, "duration_ms", _opt(_int), "ValueMetaAudio", None),
            labels=_field_or(d, "labels", _list(_str), "ValueMetaAudio", lambda: _list(_str)(_json.loads("[]"))),
            preview=_field_or(d, "preview", _opt(_str), "ValueMetaAudio", None),
            sample_rate=_field(d, "sample_rate", _int, "ValueMetaAudio"),
            samples=_field(d, "samples", _int, "ValueMetaAudio"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "batch": self.batch,
            "channels": self.channels,
            "duration_ms": self.duration_ms,
            "labels": self.labels,
            "preview": self.preview,
            "sample_rate": self.sample_rate,
            "samples": self.samples,
        }


@dataclass(kw_only=True, slots=True)
class ValueMetaVideo:
    audio: bool
    fps: float
    frames: int
    height: int
    width: int

    @classmethod
    def from_wire(cls, d: Any) -> ValueMetaVideo:
        d = _map_of(d)
        return cls(
            audio=_field(d, "audio", _bool, "ValueMetaVideo"),
            fps=_field(d, "fps", _float, "ValueMetaVideo"),
            frames=_field(d, "frames", _int, "ValueMetaVideo"),
            height=_field(d, "height", _int, "ValueMetaVideo"),
            width=_field(d, "width", _int, "ValueMetaVideo"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "audio": self.audio,
            "fps": self.fps,
            "frames": self.frames,
            "height": self.height,
            "width": self.width,
        }


@dataclass(kw_only=True, slots=True)
class ValueMetaOpaque:
    kind: str
    summary: str

    @classmethod
    def from_wire(cls, d: Any) -> ValueMetaOpaque:
        d = _map_of(d)
        return cls(
            kind=_field(d, "kind", _str, "ValueMetaOpaque"),
            summary=_field(d, "summary", _str, "ValueMetaOpaque"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "summary": self.summary,
        }


@dataclass(kw_only=True, slots=True)
class ValueMetaOther:
    value: Any

    @classmethod
    def from_wire(cls, d: Any) -> ValueMetaOther:
        d = _map_of(d)
        return cls(
            value=_field(d, "value", _id, "ValueMetaOther"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "value": self.value,
        }


@dataclass(kw_only=True, slots=True)
class ValueReprInline:
    """Int/Float/String/Bool/resolved Seed/ModelRef(+host path)/FileRef/small lists, as JSON."""

    value: Any

    @classmethod
    def from_wire(cls, d: Any) -> ValueReprInline:
        d = _map_of(d)
        return cls(
            value=_field(d, "value", _id, "ValueReprInline"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "value": self.value,
        }


@dataclass(kw_only=True, slots=True)
class ValueReprResident:
    """Lives in a worker. With a descriptor (models, clips, VAEs, upscalers) any worker of the same
    environment can rebuild it, so it survives restarts and moves between workers without bytes."""

    descriptor: Any | None = None
    id: int
    worker: str

    @classmethod
    def from_wire(cls, d: Any) -> ValueReprResident:
        d = _map_of(d)
        return cls(
            descriptor=_field_or(d, "descriptor", _opt(_id), "ValueReprResident", None),
            id=_field(d, "id", _int, "ValueReprResident"),
            worker=_field(d, "worker", _str, "ValueReprResident"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "descriptor": self.descriptor,
            "id": self.id,
            "worker": self.worker,
        }


@dataclass(kw_only=True, slots=True)
class ValueReprChunked:
    """A tensor bundle sent as `chunk` frames of this stream (the stream id is the `req` of the export
    or import). The concatenated chunks are the bundle bytes laid out as described by `tensors`."""

    bytes: int
    meta: Any = None
    stream: int
    tensors: list[TensorView] = field(default_factory=lambda: _list(TensorView.from_wire)(_json.loads("[]")))

    @classmethod
    def from_wire(cls, d: Any) -> ValueReprChunked:
        d = _map_of(d)
        return cls(
            bytes=_field(d, "bytes", _int, "ValueReprChunked"),
            meta=_field_or(d, "meta", _id, "ValueReprChunked", None),
            stream=_field(d, "stream", _int, "ValueReprChunked"),
            tensors=_field_or(d, "tensors", _list(TensorView.from_wire), "ValueReprChunked", lambda: _list(TensorView.from_wire)(_json.loads("[]"))),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "bytes": self.bytes,
            "meta": self.meta,
            "stream": self.stream,
            "tensors": _elist(TensorView.to_wire)(self.tensors),
        }


@dataclass(kw_only=True, slots=True)
class ValueReprFile:
    """A file in a shared folder. With `tensors` it is a tensor bundle (the bundle bytes, laid out as
    described); without, a plain file value."""

    delete_after: bool
    meta: Any = None
    path: str
    tensors: list[TensorView] = field(default_factory=lambda: _list(TensorView.from_wire)(_json.loads("[]")))

    @classmethod
    def from_wire(cls, d: Any) -> ValueReprFile:
        d = _map_of(d)
        return cls(
            delete_after=_field(d, "delete_after", _bool, "ValueReprFile"),
            meta=_field_or(d, "meta", _id, "ValueReprFile", None),
            path=_field(d, "path", _str, "ValueReprFile"),
            tensors=_field_or(d, "tensors", _list(TensorView.from_wire), "ValueReprFile", lambda: _list(TensorView.from_wire)(_json.loads("[]"))),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "delete_after": self.delete_after,
            "meta": self.meta,
            "path": self.path,
            "tensors": _elist(TensorView.to_wire)(self.tensors),
        }


@dataclass(kw_only=True, slots=True)
class ValueReprBytes:
    """≤ 1 MiB."""

    data: bytes

    @classmethod
    def from_wire(cls, d: Any) -> ValueReprBytes:
        d = _map_of(d)
        return cls(
            data=_field(d, "data", _bytes, "ValueReprBytes"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "data": self.data,
        }


@dataclass(kw_only=True, slots=True)
class ValueReprList:
    """`List<T>` of descriptors."""

    items: list[ValueDesc]

    @classmethod
    def from_wire(cls, d: Any) -> ValueReprList:
        d = _map_of(d)
        return cls(
            items=_field(d, "items", _list(ValueDesc.from_wire), "ValueReprList"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "items": _elist(ValueDesc.to_wire)(self.items),
        }


@dataclass(kw_only=True, slots=True)
class WorkerInitFailed:
    error: ErrorInfo

    @classmethod
    def from_wire(cls, d: Any) -> WorkerInitFailed:
        d = _map_of(d)
        return cls(
            error=_field(d, "error", ErrorInfo.from_wire, "WorkerInitFailed"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "error": ErrorInfo.to_wire(self.error),
        }


@dataclass(kw_only=True, slots=True)
class WorkerStarted:
    task: int

    @classmethod
    def from_wire(cls, d: Any) -> WorkerStarted:
        d = _map_of(d)
        return cls(
            task=_field(d, "task", _int, "WorkerStarted"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "task": self.task,
        }


@dataclass(kw_only=True, slots=True)
class WorkerResult:
    outputs: dict[str, ValueDesc]
    stats: TaskStats
    task: int

    @classmethod
    def from_wire(cls, d: Any) -> WorkerResult:
        d = _map_of(d)
        return cls(
            outputs=_field(d, "outputs", _map(ValueDesc.from_wire), "WorkerResult"),
            stats=_field(d, "stats", TaskStats.from_wire, "WorkerResult"),
            task=_field(d, "task", _int, "WorkerResult"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "outputs": _emap(ValueDesc.to_wire)(self.outputs),
            "stats": TaskStats.to_wire(self.stats),
            "task": self.task,
        }


@dataclass(kw_only=True, slots=True)
class WorkerDone:
    """The end of a `call`: what the function returned."""

    result: Any
    stats: TaskStats
    task: int

    @classmethod
    def from_wire(cls, d: Any) -> WorkerDone:
        d = _map_of(d)
        return cls(
            result=_field(d, "result", _id, "WorkerDone"),
            stats=_field(d, "stats", TaskStats.from_wire, "WorkerDone"),
            task=_field(d, "task", _int, "WorkerDone"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "result": self.result,
            "stats": TaskStats.to_wire(self.stats),
            "task": self.task,
        }


@dataclass(kw_only=True, slots=True)
class WorkerFailed:
    error: ErrorInfo
    task: int

    @classmethod
    def from_wire(cls, d: Any) -> WorkerFailed:
        d = _map_of(d)
        return cls(
            error=_field(d, "error", ErrorInfo.from_wire, "WorkerFailed"),
            task=_field(d, "task", _int, "WorkerFailed"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "error": ErrorInfo.to_wire(self.error),
            "task": self.task,
        }


@dataclass(kw_only=True, slots=True)
class WorkerCancelled:
    task: int

    @classmethod
    def from_wire(cls, d: Any) -> WorkerCancelled:
        d = _map_of(d)
        return cls(
            task=_field(d, "task", _int, "WorkerCancelled"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "task": self.task,
        }


@dataclass(kw_only=True, slots=True)
class WorkerExported:
    desc: ValueDesc
    req: int

    @classmethod
    def from_wire(cls, d: Any) -> WorkerExported:
        d = _map_of(d)
        return cls(
            desc=_field(d, "desc", ValueDesc.from_wire, "WorkerExported"),
            req=_field(d, "req", _int, "WorkerExported"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "desc": ValueDesc.to_wire(self.desc),
            "req": self.req,
        }


@dataclass(kw_only=True, slots=True)
class WorkerImported:
    req: int
    value: int

    @classmethod
    def from_wire(cls, d: Any) -> WorkerImported:
        d = _map_of(d)
        return cls(
            req=_field(d, "req", _int, "WorkerImported"),
            value=_field(d, "value", _int, "WorkerImported"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "req": self.req,
            "value": self.value,
        }


@dataclass(kw_only=True, slots=True)
class WorkerTransferDone:
    """The worker finished reading a host-created shm segment."""

    segment: str

    @classmethod
    def from_wire(cls, d: Any) -> WorkerTransferDone:
        d = _map_of(d)
        return cls(
            segment=_field(d, "segment", _str, "WorkerTransferDone"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "segment": self.segment,
        }


@dataclass(kw_only=True, slots=True)
class WorkerReqError:
    error: ErrorInfo
    req: int

    @classmethod
    def from_wire(cls, d: Any) -> WorkerReqError:
        d = _map_of(d)
        return cls(
            error=_field(d, "error", ErrorInfo.from_wire, "WorkerReqError"),
            req=_field(d, "req", _int, "WorkerReqError"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "error": ErrorInfo.to_wire(self.error),
            "req": self.req,
        }


@dataclass(kw_only=True, slots=True)
class WorkerPong:
    """Answered by the reader thread even while the executor is busy."""

    busy: int | None = None
    nonce: int

    @classmethod
    def from_wire(cls, d: Any) -> WorkerPong:
        d = _map_of(d)
        return cls(
            busy=_field_or(d, "busy", _opt(_int), "WorkerPong", None),
            nonce=_field(d, "nonce", _int, "WorkerPong"),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "busy": self.busy,
            "nonce": self.nonce,
        }


@dataclass(kw_only=True, slots=True)
class WorkerBye:
    pass

    @classmethod
    def from_wire(cls, d: Any) -> WorkerBye:
        d = _map_of(d)
        return cls()

    def to_wire(self) -> dict[str, Any]:
        return {}


# ---- unions (internally tagged) ----

HostMsg = Init | Execute | Call | HostCancel | Live | HostRelease | HostExport | HostImport | Chunk | HostTransferDone | HostModelCmd | HostQuery | HostPing | HostShutdown
_dec_HostMsg = _union_dec("HostMsg", "type", {
    "init": Init.from_wire,
    "execute": Execute.from_wire,
    "call": Call.from_wire,
    "cancel": HostCancel.from_wire,
    "live": Live.from_wire,
    "release": HostRelease.from_wire,
    "export": HostExport.from_wire,
    "import": HostImport.from_wire,
    "chunk": Chunk.from_wire,
    "transfer_done": HostTransferDone.from_wire,
    "model_cmd": HostModelCmd.from_wire,
    "query": HostQuery.from_wire,
    "ping": HostPing.from_wire,
    "shutdown": HostShutdown.from_wire,
})
_enc_HostMsg = _union_enc("HostMsg", "type", {
    Init: "init",
    Execute: "execute",
    Call: "call",
    HostCancel: "cancel",
    Live: "live",
    HostRelease: "release",
    HostExport: "export",
    HostImport: "import",
    Chunk: "chunk",
    HostTransferDone: "transfer_done",
    HostModelCmd: "model_cmd",
    HostQuery: "query",
    HostPing: "ping",
    HostShutdown: "shutdown",
})
_TAGS_HostMsg = {Init: "init", Execute: "execute", Call: "call", HostCancel: "cancel", Live: "live", HostRelease: "release", HostExport: "export", HostImport: "import", Chunk: "chunk", HostTransferDone: "transfer_done", HostModelCmd: "model_cmd", HostQuery: "query", HostPing: "ping", HostShutdown: "shutdown"}

ModelCmd = ModelCmdUnload | ModelCmdUnloadAll | ModelCmdOffload | ModelCmdTrimVram | ModelCmdPrefetch | ModelCmdFreeVram | ModelCmdYieldCard
_dec_ModelCmd = _union_dec("ModelCmd", "cmd", {
    "unload": ModelCmdUnload.from_wire,
    "unload_all": ModelCmdUnloadAll.from_wire,
    "offload": ModelCmdOffload.from_wire,
    "trim_vram": ModelCmdTrimVram.from_wire,
    "prefetch": ModelCmdPrefetch.from_wire,
    "free_vram": ModelCmdFreeVram.from_wire,
    "yield_card": ModelCmdYieldCard.from_wire,
})
_enc_ModelCmd = _union_enc("ModelCmd", "cmd", {
    ModelCmdUnload: "unload",
    ModelCmdUnloadAll: "unload_all",
    ModelCmdOffload: "offload",
    ModelCmdTrimVram: "trim_vram",
    ModelCmdPrefetch: "prefetch",
    ModelCmdFreeVram: "free_vram",
    ModelCmdYieldCard: "yield_card",
})
_TAGS_ModelCmd = {ModelCmdUnload: "unload", ModelCmdUnloadAll: "unload_all", ModelCmdOffload: "offload", ModelCmdTrimVram: "trim_vram", ModelCmdPrefetch: "prefetch", ModelCmdFreeVram: "free_vram", ModelCmdYieldCard: "yield_card"}

ValueMeta = ValueMetaNone | ValueMetaImage | ValueMetaMask | ValueMetaLatent | ValueMetaConditioning | ValueMetaModel | ValueMetaVae | ValueMetaAudio | ValueMetaVideo | ValueMetaOpaque | ValueMetaOther
_dec_ValueMeta = _union_dec("ValueMeta", "meta", {
    "none": ValueMetaNone.from_wire,
    "image": ValueMetaImage.from_wire,
    "mask": ValueMetaMask.from_wire,
    "latent": ValueMetaLatent.from_wire,
    "conditioning": ValueMetaConditioning.from_wire,
    "model": ValueMetaModel.from_wire,
    "vae": ValueMetaVae.from_wire,
    "audio": ValueMetaAudio.from_wire,
    "video": ValueMetaVideo.from_wire,
    "opaque": ValueMetaOpaque.from_wire,
    "other": ValueMetaOther.from_wire,
})
_enc_ValueMeta = _union_enc("ValueMeta", "meta", {
    ValueMetaNone: "none",
    ValueMetaImage: "image",
    ValueMetaMask: "mask",
    ValueMetaLatent: "latent",
    ValueMetaConditioning: "conditioning",
    ValueMetaModel: "model",
    ValueMetaVae: "vae",
    ValueMetaAudio: "audio",
    ValueMetaVideo: "video",
    ValueMetaOpaque: "opaque",
    ValueMetaOther: "other",
})
_TAGS_ValueMeta = {ValueMetaNone: "none", ValueMetaImage: "image", ValueMetaMask: "mask", ValueMetaLatent: "latent", ValueMetaConditioning: "conditioning", ValueMetaModel: "model", ValueMetaVae: "vae", ValueMetaAudio: "audio", ValueMetaVideo: "video", ValueMetaOpaque: "opaque", ValueMetaOther: "other"}

ValueRepr = ValueReprInline | ValueReprResident | ShmRef | ValueReprChunked | ValueReprFile | ValueReprBytes | ValueReprList
_dec_ValueRepr = _union_dec("ValueRepr", "repr", {
    "inline": ValueReprInline.from_wire,
    "resident": ValueReprResident.from_wire,
    "shm": ShmRef.from_wire,
    "chunked": ValueReprChunked.from_wire,
    "file": ValueReprFile.from_wire,
    "bytes": ValueReprBytes.from_wire,
    "list": ValueReprList.from_wire,
})
_enc_ValueRepr = _union_enc("ValueRepr", "repr", {
    ValueReprInline: "inline",
    ValueReprResident: "resident",
    ShmRef: "shm",
    ValueReprChunked: "chunked",
    ValueReprFile: "file",
    ValueReprBytes: "bytes",
    ValueReprList: "list",
})
_TAGS_ValueRepr = {ValueReprInline: "inline", ValueReprResident: "resident", ShmRef: "shm", ValueReprChunked: "chunked", ValueReprFile: "file", ValueReprBytes: "bytes", ValueReprList: "list"}

WorkerMsg = Hello | Ready | WorkerInitFailed | WorkerStarted | Progress | Preview | AudioChunk | TextChunk | ImageChunk | LogLine | WorkerResult | WorkerDone | WorkerFailed | WorkerCancelled | WorkerExported | WorkerImported | Chunk | WorkerTransferDone | ModelState | WorkerReqError | WorkerPong | WorkerBye
_dec_WorkerMsg = _union_dec("WorkerMsg", "type", {
    "hello": Hello.from_wire,
    "ready": Ready.from_wire,
    "init_failed": WorkerInitFailed.from_wire,
    "started": WorkerStarted.from_wire,
    "progress": Progress.from_wire,
    "preview": Preview.from_wire,
    "audio_chunk": AudioChunk.from_wire,
    "text_chunk": TextChunk.from_wire,
    "image_chunk": ImageChunk.from_wire,
    "log": LogLine.from_wire,
    "result": WorkerResult.from_wire,
    "done": WorkerDone.from_wire,
    "failed": WorkerFailed.from_wire,
    "cancelled": WorkerCancelled.from_wire,
    "exported": WorkerExported.from_wire,
    "imported": WorkerImported.from_wire,
    "chunk": Chunk.from_wire,
    "transfer_done": WorkerTransferDone.from_wire,
    "model_state": ModelState.from_wire,
    "req_error": WorkerReqError.from_wire,
    "pong": WorkerPong.from_wire,
    "bye": WorkerBye.from_wire,
})
_enc_WorkerMsg = _union_enc("WorkerMsg", "type", {
    Hello: "hello",
    Ready: "ready",
    WorkerInitFailed: "init_failed",
    WorkerStarted: "started",
    Progress: "progress",
    Preview: "preview",
    AudioChunk: "audio_chunk",
    TextChunk: "text_chunk",
    ImageChunk: "image_chunk",
    LogLine: "log",
    WorkerResult: "result",
    WorkerDone: "done",
    WorkerFailed: "failed",
    WorkerCancelled: "cancelled",
    WorkerExported: "exported",
    WorkerImported: "imported",
    Chunk: "chunk",
    WorkerTransferDone: "transfer_done",
    ModelState: "model_state",
    WorkerReqError: "req_error",
    WorkerPong: "pong",
    WorkerBye: "bye",
})
_TAGS_WorkerMsg = {Hello: "hello", Ready: "ready", WorkerInitFailed: "init_failed", WorkerStarted: "started", Progress: "progress", Preview: "preview", AudioChunk: "audio_chunk", TextChunk: "text_chunk", ImageChunk: "image_chunk", LogLine: "log", WorkerResult: "result", WorkerDone: "done", WorkerFailed: "failed", WorkerCancelled: "cancelled", WorkerExported: "exported", WorkerImported: "imported", Chunk: "chunk", WorkerTransferDone: "transfer_done", ModelState: "model_state", WorkerReqError: "req_error", WorkerPong: "pong", WorkerBye: "bye"}


def decode_host_msg(d: Any) -> HostMsg:
    return _dec_HostMsg(d)


def encode_host_msg(m: HostMsg) -> dict[str, Any]:
    return _enc_HostMsg(m)


def decode_worker_msg(d: Any) -> WorkerMsg:
    return _dec_WorkerMsg(d)


def encode_worker_msg(m: WorkerMsg) -> dict[str, Any]:
    return _enc_WorkerMsg(m)


def message_type(m: HostMsg | WorkerMsg) -> str:
    """The wire `type` tag of a message object."""
    return (_TAGS_HostMsg.get(type(m)) or _TAGS_WorkerMsg[type(m)])
