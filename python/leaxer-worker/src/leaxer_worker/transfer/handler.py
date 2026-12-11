"""Serves `export`, `import`, `chunk` and `transfer_done` on the executor thread.

Export (worker to host): the value becomes a tensor bundle and travels as `shm` (a pooled segment the host
reads and then answers with `transfer_done`), `chunked` (chunk frames of stream = the request id, sent before
the `exported` reply) or `file` (a private file in the temp folder the host reads and deletes). Import (host
to worker): the same three, read into new tensors, stored under the id the host chose, answered with
`imported`; a read segment is released with `transfer_done` as soon as its bytes are copied out.
Everything that arrives from the host is validated before it is touched."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable, Iterator

import leaxer as lx

from leaxer_worker import _protocol as p
from leaxer_worker import values
from leaxer_worker.transfer import bundles, layout, modes, segments
from leaxer_worker.values import ValueStore

log = logging.getLogger("leaxer.transfer")
MAX_OPEN_STREAMS = 4


class _Stream:
    def __init__(self) -> None:
        self.data = bytearray()
        self.next_seq = 0
        self.done = False


class Transfers:
    def __init__(self, *, send: Callable[[p.WorkerMsg], None], store: ValueStore, torch: Any, shm_prefix: str, worker_id: str, temp_dir: str) -> None:
        self._send = send
        self._store = store
        self._torch = torch
        self._prefix = f"{shm_prefix}-{worker_id}"
        self._host_prefix = f"{self._prefix}-h"
        self._temp = Path(temp_dir)
        self._pool = segments.SegmentPool(self._prefix)
        self._streams: dict[int, _Stream] = {}
        self._files: set[Path] = set()  # bundle files this worker wrote; the host deletes them after reading

    def _require_torch(self) -> Any:
        if self._torch is None:
            raise lx.Dependency("this environment has no torch, so it holds no tensors to transfer")
        return self._torch

    def _require_mode(self, mode: str) -> None:
        if mode not in modes.available_modes():
            raise lx.Unsupported(f"this worker does not offer the {mode} transfer mode")

    # -- worker to host --

    def export(self, msg: p.HostExport) -> None:
        torch = self._require_torch()
        self._require_mode(msg.mode)
        value, ty = self._store.get(msg.value), self._store.type_of(msg.value)
        if msg.mode == "inline":
            raise lx.Unsupported("tensors cannot travel inline: use shm, chunked or file")
        tensors, meta = bundles.to_bundle(value)
        views, total = layout.plan(torch, tensors)
        desc_meta = values.meta_of(value, ty)
        if msg.mode == "shm":
            repr_: Any = self._to_segment(tensors, views, total, meta)
        elif msg.mode == "chunked":
            self._send_chunks(msg.req, tensors, views, total)
            repr_ = p.ValueReprChunked(stream=msg.req, bytes=total, tensors=views, meta=meta)
        else:
            repr_ = self._to_file(msg.req, tensors, views, total, meta)
        log.debug("exported value %d as %s (%d bytes); segments: %s", msg.value, msg.mode, total, self._pool.stats())
        self._send(p.WorkerExported(req=msg.req, desc=p.ValueDesc(ty=ty, repr=repr_, meta=desc_meta)))

    def _to_segment(self, tensors: dict[str, Any], views: list[p.TensorView], total: int, meta: dict[str, Any]) -> p.ShmRef:
        seg = self._pool.acquire(total)
        try:
            self._write(seg.buf, tensors, views)
        except BaseException:
            self._pool.release(seg.name)
            raise
        return p.ShmRef(segment=seg.name, len=total, tensors=views, meta=meta)

    def _write(self, buf: memoryview, tensors: dict[str, Any], views: list[p.TensorView]) -> None:
        torch = self._torch
        for v in views:
            count = _count(v.shape)
            if count:
                dst = torch.frombuffer(buf, dtype=layout.torch_dtype(torch, v.dtype), count=count, offset=v.offset)
                dst.reshape(v.shape).copy_(tensors[v.name])
                del dst

    def _byte_pieces(self, tensors: dict[str, Any], views: list[p.TensorView], total: int) -> Iterator[memoryview | bytes]:
        """The bundle bytes in order, padding included (up to `total`), as pieces."""
        pos = 0
        for v in views:
            if v.offset > pos:
                yield bytes(v.offset - pos)
            t = tensors[v.name].detach().cpu().contiguous().reshape(-1)
            size = layout.nbytes(v.dtype, v.shape)
            if size:
                yield memoryview(t.view(self._torch.uint8).numpy())
            pos = v.offset + size
        if total > pos:
            yield bytes(total - pos)

    def _send_chunks(self, stream: int, tensors: dict[str, Any], views: list[p.TensorView], total: int) -> None:
        pending = bytearray()
        seq = 0

        def flush(last: bool) -> None:
            nonlocal pending, seq
            self._send(p.Chunk(stream=stream, seq=seq, last=last, data=bytes(pending)))
            seq += 1
            pending = bytearray()

        for piece in self._byte_pieces(tensors, views, total):
            at = 0
            while at < len(piece):
                take = min(layout.CHUNK_SIZE - len(pending), len(piece) - at)
                pending += piece[at : at + take]
                at += take
                if len(pending) == layout.CHUNK_SIZE:
                    flush(False)
        flush(True)

    def _to_file(self, req: int, tensors: dict[str, Any], views: list[p.TensorView], total: int, meta: dict[str, Any]) -> p.ValueReprFile:
        self._temp.mkdir(parents=True, exist_ok=True)
        path = self._temp / f"xfer-{os.getpid()}-{req}.bundle"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self._files = {f for f in self._files if f.exists()} | {path}
        with os.fdopen(fd, "wb") as f:
            for piece in self._byte_pieces(tensors, views, total):
                f.write(piece)
        return p.ValueReprFile(path=str(path), delete_after=True, tensors=views, meta=meta)

    def transfer_done(self, msg: p.HostTransferDone) -> None:
        if not self._pool.release(msg.segment):
            log.warning("transfer_done for unknown segment %s", msg.segment)

    # -- host to worker --

    def chunk(self, msg: p.Chunk) -> None:
        s = self._streams.get(msg.stream)
        if s is None:
            if len(self._streams) >= MAX_OPEN_STREAMS:
                raise lx.UserError("too many unfinished chunk streams")
            s = self._streams[msg.stream] = _Stream()
        if msg.seq != s.next_seq or s.done:
            self._streams.pop(msg.stream, None)
            raise lx.UserError(f"chunk {msg.seq} of stream {msg.stream} is out of order")
        if len(s.data) + len(msg.data) > layout.MAX_BUNDLE_BYTES:
            self._streams.pop(msg.stream, None)
            raise lx.UserError(f"stream {msg.stream} exceeds the transfer size limit")
        s.data += msg.data
        s.next_seq += 1
        s.done = msg.last

    def import_(self, msg: p.HostImport) -> None:
        torch = self._require_torch()
        r = msg.desc.repr
        if isinstance(r, p.ShmRef):
            self._require_mode("shm")
            tensors, meta = self._read_segment(torch, r)
        elif isinstance(r, p.ValueReprChunked):
            tensors, meta = self._read_stream(torch, r)
        elif isinstance(r, p.ValueReprFile) and r.tensors:
            self._require_mode("file")
            tensors, meta = self._read_file(torch, r)
        else:
            raise lx.Unsupported("an import carries a shared-memory, chunked or bundle-file value")
        value = bundles.from_bundle(tensors, meta)
        self._store.put_at(msg.value, value, msg.desc.ty)
        self._send(p.WorkerImported(req=msg.req, value=msg.value))

    def _read_segment(self, torch: Any, r: p.ShmRef) -> tuple[dict[str, Any], Any]:
        layout.validate(r.tensors, r.len)
        shm = segments.open_host_segment(r.segment, self._host_prefix, r.len)
        try:
            tensors = {v.name: self._view(torch, shm.buf, v).clone() for v in r.tensors}
        finally:
            segments.close_view(shm)
            self._send(p.WorkerTransferDone(segment=r.segment))
        return tensors, r.meta

    def _read_stream(self, torch: Any, r: p.ValueReprChunked) -> tuple[dict[str, Any], Any]:
        s = self._streams.pop(r.stream, None)
        self._require_mode("chunked")
        if s is None or not s.done:
            raise lx.UserError(f"chunk stream {r.stream} is missing or unfinished")
        if len(s.data) != r.bytes:
            raise lx.UserError(f"chunk stream {r.stream} holds {len(s.data)} bytes, {r.bytes} were announced")
        layout.validate(r.tensors, r.bytes)
        return {v.name: self._view(torch, s.data, v) for v in r.tensors}, r.meta

    def _read_file(self, torch: Any, r: p.ValueReprFile) -> tuple[dict[str, Any], Any]:
        path = Path(r.path)
        if path.is_symlink() or not path.resolve().is_relative_to(self._temp.resolve()):
            raise lx.UserError("a bundle file must be a plain file in the temp folder")
        try:
            data = bytearray(path.stat().st_size)
            with open(path, "rb") as f:
                f.readinto(data)
        finally:
            if r.delete_after:
                path.unlink(missing_ok=True)
        layout.validate(r.tensors, len(data))
        return {v.name: self._view(torch, data, v) for v in r.tensors}, r.meta

    @staticmethod
    def _view(torch: Any, buf: Any, v: p.TensorView) -> Any:
        count = _count(v.shape)
        dtype = layout.torch_dtype(torch, v.dtype)
        if not count:
            return torch.empty(v.shape, dtype=dtype)
        return torch.frombuffer(buf, dtype=dtype, count=count, offset=v.offset).reshape(v.shape)

    def close(self) -> None:
        self._streams.clear()
        self._pool.close()
        for path in self._files:
            path.unlink(missing_ok=True)


def _count(shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n
