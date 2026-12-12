"""Python half of the frame round trip: decode every frame with the generated protocol module,
print what was decoded, re-encode and write the frames back. Argument: the directory that holds
`host.rust.frames` and `worker.rust.frames`; output goes to `*.python.frames` next to them."""

import struct
import sys
from pathlib import Path
from typing import Any, Callable, Iterator

import msgpack

from leaxer_worker import _protocol as p


def frames(data: bytes) -> Iterator[Any]:
    pos = 0
    while pos < len(data):
        (n,) = struct.unpack_from("<I", data, pos)
        yield msgpack.unpackb(data[pos + 4 : pos + 4 + n], raw=False)
        pos += 4 + n


def frame(payload: dict[str, Any]) -> bytes:
    body = msgpack.packb(payload, use_bin_type=True)
    return struct.pack("<I", len(body)) + body


def roundtrip(src: Path, dst: Path, decode: Callable[[Any], Any], encode: Callable[[Any], dict[str, Any]]) -> None:
    out = bytearray()
    for raw in frames(src.read_bytes()):
        msg = decode(raw)
        print(f"  {p.message_type(msg):<14} {type(msg).__name__}")
        out += frame(encode(msg))
    dst.write_bytes(bytes(out))


def main() -> None:
    d = Path(sys.argv[1])
    print("python: host -> worker")
    roundtrip(d / "host.rust.frames", d / "host.python.frames", p.decode_host_msg, p.encode_host_msg)
    print("python: worker -> host")
    roundtrip(d / "worker.rust.frames", d / "worker.python.frames", p.decode_worker_msg, p.encode_worker_msg)


main()
