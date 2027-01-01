"""What a node of a run that holds requests or files may not do, whatever its plugin declares. The engine decides before a node starts
which ones do not run; this is the second net, for a node that does more than it says.

An audit hook of Python sees connections, started programs and files opened for writing, from every thread, and refuses them while the node
is active. The node then fails with plain words, also when its code caught the refusal. Threads it leaves behind stay under the same rules
until they end. It is no sandbox: compiled code that opens its own sockets or files is not seen. The two writers of model files that do so,
PyTorch's and safetensors', say what they open."""

from __future__ import annotations

import contextlib
import functools
import importlib
import os
import re
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import urlsplit

import graft as g

from graft_worker import _protocol as p

WRITES = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
URL = re.compile(r"(\w+)://(?:[^/@\s]*@)?([^/:\s'\"]*)")  # its kind and its host
FIRST = re.compile(r'\s*(?:"([^"]+)"|(\S+))')  # the program of a command line
TELL = {"uname", "ldconfig"}  # they only say what this computer is and has; Python's own modules start them
TOOLS = ("ffmpeg", "ffprobe", "bwrap")  # what Graft's own nodes work with, besides this Python; some builds have their version in the name


class Stopped(PermissionError):
    """A node did what its run holds."""


class Rules:
    """What one node may not do, and what it tried."""

    def __init__(self, hold: p.HoldCtx, folders: list[str]) -> None:
        self.hold = hold
        self.stops: list[str] = []
        self._folders = [os.path.normcase(os.path.realpath(f)) for f in folders]
        self._started = False  # a program was allowed; Windows and posix_spawn tell of it a second time

    def _stop(self, what: str) -> None:
        held = " and ".join(name for name, on in (("requests", self.hold.requests), ("files", self.hold.files)) if on)
        text = f"This run holds {held}, and the node tried to {what}. It was stopped"
        self.stops.append(text)
        raise Stopped(text)

    def reach(self, where: Any) -> None:
        if not self.hold.requests or _makes_a_pair():
            return
        host = where[0] if isinstance(where, tuple) and where else where
        name = host.decode("utf-8", "replace") if isinstance(host, (bytes, bytearray)) else str(host or "")
        self._stop(f"reach {name}" if name else "use the network")

    def listen(self, address: Any) -> None:
        """A port of its own choice on this computer, as libraries try one at their import, reaches nobody."""
        if not (isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1", "localhost") and address[1] == 0):
            self.reach(address)

    def start(self, program: Any, args: Any = ()) -> None:
        words = [args] if isinstance(args, (str, bytes, os.PathLike)) else list(args or ())
        words = [os.fsdecode(w) for w in words if isinstance(w, (str, bytes, os.PathLike))]
        name = os.fsdecode(program) if program else words[0] if words else ""
        if not program and isinstance(args, str) and (first := FIRST.match(args)):  # Windows tells the whole command line
            name = first[1] or first[2]
        if self.hold.own and _is_tool(name):
            if url := next((u for w in words for u in URL.finditer(w) if u[1] != "file"), None):
                self.reach(url[2])
        elif Path(name).stem.lower() not in TELL:
            self._stop(f"start the program {Path(name).name}" if name else "start a program")
        self._started = True

    def started(self, program: Any, args: Any = ()) -> None:
        """A program that was perhaps allowed a moment ago."""
        if self._started:
            self._started = False
        else:
            self.start(program, args)

    def write(self, path: Any, dir_fd: int = -1) -> None:
        if not self.hold.files or isinstance(path, int):  # a file that is open already
            return
        text = os.fsdecode(path)
        if text in (os.devnull, "nul", "NUL"):
            return
        if dir_fd is not None and dir_fd >= 0 and not os.path.isabs(text):
            with contextlib.suppress(OSError):
                text = os.path.join(os.readlink(f"/proc/self/fd/{dir_fd}"), text)
        real = os.path.realpath(text)
        parts = os.path.normcase(real)
        folders = [*self._folders, *_own_cache()] if self.hold.own else self._folders
        if any(parts == f or parts.startswith(f + os.sep) for f in folders) or "__pycache__" in Path(real).parts:
            return
        self._stop(f"write {real}")

    def open(self, path: Any, mode: Any, flags: Any) -> None:
        if (isinstance(mode, str) and set(mode) & set("wax+")) or (isinstance(flags, int) and flags & WRITES):
            self.write(path)

    def mkdir(self, path: Any, _mode: Any, dir_fd: int = -1) -> None:
        if not os.path.isdir(path):  # else it only asks whether the folder is there
            self.write(path, dir_fd)

    def move(self, src: Any, dst: Any, src_fd: int = -1, dst_fd: int = -1) -> None:
        self.write(src, src_fd)
        self.write(dst, dst_fd)

    def database(self, path: Any) -> None:
        if path not in (":memory:", b":memory:", ""):
            self.write(path)


def _own_cache() -> list[str]:
    """The prompt encodings that Graft's text encoders keep between sessions."""
    store = sys.modules.get("graft_core.text.cache.store")
    return [os.path.normcase(os.path.realpath(store.cache_dir()))] if store is not None else []


def _makes_a_pair() -> bool:
    """Windows has no pairs of sockets: Python's `socketpair`, which every event loop needs, connects two of its own."""
    pair = getattr(getattr(sys.modules.get("socket"), "socketpair", None), "__code__", None)
    frame = sys._getframe(1) if sys.platform == "win32" else None
    while frame is not None and frame.f_code is not pair:
        frame = frame.f_back
    return frame is not None


def _is_tool(name: str) -> bool:
    known = [sys.executable, *(os.environ.get(f"GRAFT_{tool}", "").strip().strip('"') for tool in ("FFMPEG", "FFPROBE"))]
    return Path(name).name.lower().startswith(TOOLS) or name in filter(None, known)


_CHECKS: dict[str, Callable[..., None]] = {
    "socket.connect": lambda r, _socket, address: r.reach(address),
    "socket.bind": lambda r, _socket, address: r.listen(address),
    "socket.sendto": lambda r, _socket, address: r.reach(address),
    "socket.sendmsg": lambda r, _socket, address: r.reach(address),
    "socket.getaddrinfo": lambda r, host, *_: r.reach(host),
    "socket.gethostbyname": lambda r, host: r.reach(host),
    "socket.gethostbyaddr": lambda r, host: r.reach(host),
    "socket.getnameinfo": lambda r, address: r.reach(address),
    # A connection an earlier run left open sends without a new one.
    "http.client.send": lambda r, connection, _data: r.reach(connection.host),
    "urllib.Request": lambda r, url, *_: r.reach(urlsplit(str(url)).hostname) if not str(url).startswith(("file:", "data:")) else None,
    "webbrowser.open": lambda r, url: r.reach(urlsplit(str(url)).hostname),
    "subprocess.Popen": lambda r, program, args, *_: r.start(program, args),
    "os.system": lambda r, _command: r.start(""),
    "os.exec": lambda r, program, *_: r.start(program),
    "os.posix_spawn": lambda r, program, *_: r.started(program),
    "os.spawn": lambda r, _mode, program, *_: r.start(program),
    "os.startfile": lambda r, path, *_: r.start(path),
    "pty.spawn": lambda r, args: r.start("", args),
    "_winapi.CreateProcess": lambda r, program, command, *_: r.started(program, command or ""),
    "graft.program": lambda r, program: r.start(program),
    "graft.reach": lambda r, host: r.reach(host),
    "open": Rules.open,
    "os.mkdir": Rules.mkdir,
    "os.rename": Rules.move,
    "os.link": Rules.move,
    "os.symlink": lambda r, _src, dst, dir_fd=-1: r.write(dst, dir_fd),
    "os.remove": Rules.write,
    "os.rmdir": Rules.write,
    "os.truncate": lambda r, path, _length: r.write(path),
    "os.chmod": lambda r, path, _mode, dir_fd=-1: r.write(path, dir_fd),
    "os.utime": lambda r, path, _times, _ns, dir_fd=-1: r.write(path, dir_fd),
    "sqlite3.connect": Rules.database,
}

_now: Rules | None = None  # of the node that is active
_late: dict[int, tuple[threading.Thread | None, Rules]] = {}  # threads that nodes left behind
_installed = False


def _hook(event: str, args: tuple[Any, ...]) -> None:
    if _now is None and not _late:
        return
    if (rules := _now or _left_behind()) is None:
        return
    if event == "_thread.start_new_thread" and _now is None:
        rules._stop("go on after its end")
    if (check := _CHECKS.get(event)) is not None:
        check(rules, *args)


def _left_behind() -> Rules | None:
    ident = threading.get_ident()
    thread, rules = _late.get(ident, (None, None))
    return rules if rules is not None and threading._active.get(ident) is thread else None  # type: ignore[attr-defined]


def _threads() -> dict[int, threading.Thread | None]:
    return {ident: threading._active.get(ident) for ident in sys._current_frames()}  # type: ignore[attr-defined]


def _waits_for_work(ident: int) -> bool:
    """A thread of a pool without a task: a later run may use it."""
    frame = sys._current_frames().get(ident)
    return frame is not None and frame.f_code.co_name == "_worker" and frame.f_globals.get("__name__") == "concurrent.futures.thread"


def _tells(owner: Any, name: str, event: str, *, at: int, mode: tuple[Any, ...] = ()) -> tuple[Any, Any]:
    """Makes `owner.name` say what it is about to do with its argument number `at`, as Python's own functions do."""
    inner = getattr(owner, name)

    @functools.wraps(inner)
    def told(*args: Any, **kwargs: Any) -> Any:
        given = args[at] if len(args) > at else next((v for k, v in kwargs.items() if k in ("name", "filename", "addr")), None)
        given = given[0] if isinstance(given, (list, tuple)) and given else given
        if isinstance(given, (str, bytes, os.PathLike)):
            sys.audit(event, given, *mode)
        return inner(*args, **kwargs)

    setattr(owner, name, told)
    return inner, told


def _install() -> None:
    """Once, at the first node of a run that holds something: an audit hook cannot be taken away again."""
    global _installed
    if _installed:
        return
    _installed = True
    write = ("wb", 0)
    if (serialization := sys.modules.get("torch.serialization")) is not None:
        _tells(serialization._open_zipfile_writer_file, "__init__", "open", at=1, mode=write)
    with contextlib.suppress(ImportError):
        rust = importlib.import_module("safetensors._safetensors_rust")
        inner, told = _tells(rust, "serialize_file", "open", at=1, mode=write)
        for module in [m for m in sys.modules.values() if isinstance(m, ModuleType)]:
            if vars(module).get("serialize_file") is inner:
                module.serialize_file = told  # type: ignore[attr-defined]
    if sys.platform != "win32":
        import _posixsubprocess

        # `subprocess` has its own event; `multiprocessing` and `os.spawn*` have none.
        _tells(_posixsubprocess, "fork_exec", "graft.program", at=0)
        _tells(os, "_spawnvef", "graft.program", at=1)
    else:
        import _winapi
        from asyncio import windows_events

        # The event loop of Windows connects and sends past `socket`; `shutil.copy2` and `move` copy past `open`.
        _tells(windows_events.IocpProactor, "connect", "graft.reach", at=2)
        _tells(windows_events.IocpProactor, "sendto", "graft.reach", at=4)
        if hasattr(_winapi, "CopyFile2"):
            _tells(_winapi, "CopyFile2", "open", at=1, mode=write)
    sys.addaudithook(_hook)


@contextlib.contextmanager
def held(hold: p.HoldCtx | None, dirs: p.WorkerDirs) -> Iterator[None]:
    """The node inside does nothing its run holds; one that tried fails with `Stopped`."""
    global _now
    if hold is None:
        yield
        return
    _install()
    rules = Rules(hold, [dirs.temp, dirs.cache, tempfile.gettempdir()])
    before = _threads()
    for ident in [i for i, (thread, _) in _late.items() if before.get(i, _late) is not thread]:
        del _late[ident]  # it has ended
    _now = rules
    try:
        yield
    except (g.Cancelled, Stopped):
        raise
    except Exception as e:
        if rules.stops:
            raise Stopped(rules.stops[0]) from e
        raise
    finally:
        for ident, thread in _threads().items():
            new = ident not in before or (before[ident] is not thread and not isinstance(thread, threading._DummyThread))
            if new and ident != threading.get_ident() and not _waits_for_work(ident):
                _late[ident] = (thread, rules)
        _now = None
    if rules.stops:
        raise Stopped(rules.stops[0])
