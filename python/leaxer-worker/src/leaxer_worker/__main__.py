"""Worker entry point. The first thing it does is protect the protocol streams."""

import os
import sys


def _claim_protocol_streams():
    """Keep the original stdin/stdout for frames and hand everything else a harmless stand-in:
    fd 1 points at stderr (Python and native prints land in the log, never in frames) and fd 0 at the
    null device (a node that reads stdin cannot swallow a frame). Same code on Windows (CRT
    descriptors, binary mode) and Unix."""
    proto_in = os.dup(0)
    proto_out = os.dup(1)
    os.dup2(2, 1)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    sys.stdout = sys.stderr
    sys.stdin = open(os.devnull, "r")
    if os.name == "nt":
        import msvcrt

        msvcrt.setmode(proto_in, os.O_BINARY)
        msvcrt.setmode(proto_out, os.O_BINARY)
    return os.fdopen(proto_in, "rb", buffering=1 << 16), os.fdopen(proto_out, "wb", buffering=0)


def main() -> int:
    stdin, stdout = _claim_protocol_streams()
    import faulthandler

    faulthandler.enable(file=sys.stderr)  # a native crash leaves a traceback in the stderr ring
    from leaxer_worker.loop import run

    return run(stdin, stdout)


if __name__ == "__main__":
    raise SystemExit(main())
