"""Framing: u32 little-endian length + msgpack map. A reader thread decodes host frames so Cancel
and Ping are seen while the executor thread runs a node; writes are serialised by a lock."""

from __future__ import annotations

import struct
import threading
from typing import Any, BinaryIO

import msgpack

MAX_FRAME = 64 * 1024 * 1024


def read_frame(stream: BinaryIO, max_frame: int = MAX_FRAME) -> dict[str, Any] | None:
    head = stream.read(4)
    if len(head) < 4:
        return None
    (length,) = struct.unpack("<I", head)
    if length > max_frame:
        raise ValueError(f"frame of {length} bytes exceeds {max_frame}")
    payload = stream.read(length)
    if len(payload) < length:
        return None
    return msgpack.unpackb(payload, raw=False)


class FrameWriter:
    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self._lock = threading.Lock()

    def send(self, msg: dict[str, Any]) -> None:
        payload = msgpack.packb(msg, use_bin_type=True)
        with self._lock:
            self._stream.write(struct.pack("<I", len(payload)) + payload)
            self._stream.flush()
