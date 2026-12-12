"""Framing: u32 little-endian length + msgpack map. The reader decodes host frames into the generated
protocol dataclasses (on the reader thread, so Cancel and Ping are seen while the executor thread runs
a node); writes are serialised by a lock and may come from any thread."""

from __future__ import annotations

import struct
import threading
from typing import Any, BinaryIO, Callable

import msgpack

from leaxer_worker import _protocol as p

MAX_FRAME = p.DEFAULT_MAX_FRAME


class FrameTooLarge(p.ProtocolError):
    pass


def read_raw(stream: BinaryIO, max_frame: int = MAX_FRAME) -> dict[str, Any] | None:
    """One frame as a msgpack map, or None at EOF (including a frame cut short)."""
    head = stream.read(4)
    if len(head) < 4:
        return None
    (length,) = struct.unpack("<I", head)
    if length > max_frame:
        raise FrameTooLarge(f"frame of {length} bytes exceeds {max_frame}")
    payload = stream.read(length)
    if len(payload) < length:
        return None
    return msgpack.unpackb(payload, raw=False)


class FrameReader:
    """Reads host messages by default; the fake host passes `decode_worker_msg` to read the other direction."""

    def __init__(self, stream: BinaryIO, max_frame: int = MAX_FRAME, decode: Callable[[Any], Any] = p.decode_host_msg) -> None:
        self._stream = stream
        self._max = max_frame
        self._decode = decode

    def read(self) -> Any:
        """The next host message, None at EOF. Raises `ProtocolError` / `UnknownVariant` for a frame
        that does not decode (the stream stays usable: the frame was consumed whole)."""
        raw = read_raw(self._stream, self._max)
        if raw is None:
            return None
        try:
            return self._decode(raw)
        except p.ProtocolError as e:
            e.raw = raw  # type: ignore[attr-defined] - lets the caller answer a request it could not decode
            raise


class FrameWriter:
    """Writes worker messages by default; the fake host passes `encode_host_msg` to write the other direction."""

    def __init__(self, stream: BinaryIO, max_frame: int = MAX_FRAME, encode: Callable[[Any], dict[str, Any]] = p.encode_worker_msg) -> None:
        self._stream = stream
        self._max = max_frame
        self._encode = encode
        self._lock = threading.Lock()

    def send(self, msg: Any) -> None:
        payload = msgpack.packb(self._encode(msg), use_bin_type=True)
        if len(payload) > self._max:
            raise FrameTooLarge(f"{p.message_type(msg)} frame of {len(payload)} bytes exceeds {self._max}")
        with self._lock:
            self._stream.write(struct.pack("<I", len(payload)) + payload)
            self._stream.flush()
