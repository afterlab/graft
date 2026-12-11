"""Worker entry point. The first thing it does is protect the protocol stream."""

import os
import sys


def _claim_protocol_stdout():
    """Keep the original stdout for frames; send everything else (Python and native prints) to
    stderr. Same code on Windows (CRT descriptors) and Unix."""
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    if os.name == "nt":
        import msvcrt

        msvcrt.setmode(proto_fd, os.O_BINARY)
        msvcrt.setmode(0, os.O_BINARY)
    return os.fdopen(proto_fd, "wb", buffering=0)


def main() -> int:
    out = _claim_protocol_stdout()
    from leaxer_worker.loop import run

    return run(sys.stdin.buffer, out)


if __name__ == "__main__":
    raise SystemExit(main())
