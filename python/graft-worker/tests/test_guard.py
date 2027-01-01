"""A node of a run that holds requests or files, through a real worker process: what it does all the same is stopped before anything is
sent, started or written, and the node says so. Each act is also done without hold, so that a test which does nothing cannot pass.
The only server is one on this computer that counts.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import importlib.util
import os
import socket
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from graft import manifest
from graft_worker import _protocol as p
from graft_worker import guard
from test_plugins import Plugins, load_of

WINDOWS = sys.platform == "win32"

ACTS = '''
import contextlib, os, shutil, sys, threading, time
from pathlib import Path

KEPT = {}
ACTS = {}

def act(fn):
    ACTS[fn.__name__] = fn
    return fn

# -- requests

@act
def with_requests(port, home, ctx):
    import requests
    requests.get(f"http://127.0.0.1:{port}/", timeout=10)

@act
def with_urllib(port, home, ctx):
    from urllib.request import urlopen
    urlopen(f"http://127.0.0.1:{port}/?key=hidden", timeout=10).read()

@act
def with_httpx(port, home, ctx):
    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
    httpx.get(f"http://127.0.0.1:{port}/", timeout=10)

@act
def with_socket(port, home, ctx):
    import socket
    with socket.create_connection(("127.0.0.1", port), 10) as s:
        s.sendall(b"GET / HTTP/1.0\\r\\n\\r\\n")
        s.recv(100)

@act
def by_datagram(port, home, ctx):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.sendto(b"x", ("127.0.0.1", port))
    (Path(home).parent / "sent").write_text("")

@act
def listens(port, home, ctx):
    import socket
    with socket.socket() as s:
        s.bind(("", 0))
    (Path(home).parent / "sent").write_text("")

@act
def over_a_kept_connection(port, home, ctx):
    import http.client
    c = KEPT.get("c") or KEPT.setdefault("c", http.client.HTTPConnection("127.0.0.1", port, timeout=10))
    c.request("GET", "/")
    c.getresponse().read()

@act
def and_hides_it(port, home, ctx):
    from urllib.request import urlopen
    with contextlib.suppress(Exception):
        urlopen(f"http://127.0.0.1:{port}/", timeout=10).read()

@act
def in_a_thread(port, home, ctx):
    def work():
        with contextlib.suppress(Exception):
            with_urllib(port, home, ctx)
    t = threading.Thread(target=work)
    t.start()
    t.join()

@act
def in_the_event_loop(port, home, ctx):
    import asyncio
    async def go():
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"GET / HTTP/1.0\\r\\n\\r\\n")
        await reader.read(100)
        writer.close()
    asyncio.run(go())

@act
def datagram_in_the_event_loop(port, home, ctx):
    import asyncio
    async def go():
        loop = asyncio.get_running_loop()
        transport, _ = await loop.create_datagram_endpoint(asyncio.DatagramProtocol, local_addr=("127.0.0.1", 0))
        transport.sendto(b"x", ("127.0.0.1", port))
        await asyncio.sleep(0.05)
        transport.close()
    asyncio.run(go())
    (Path(home).parent / "sent").write_text("")

# -- other programs

CODE = "import sys, urllib.request as u; u.urlopen('http://127.0.0.1:%s/').read()"

@act
def by_subprocess(port, home, ctx):
    import subprocess
    subprocess.run([sys.executable, "-c", CODE % port], check=True)

@act
def by_system(port, home, ctx):
    os.system(f'"{sys.executable}" -c "{CODE % port}"' if os.name != "nt" else f'""{sys.executable}" -c "{CODE % port}""')

@act
def by_popen(port, home, ctx):
    os.popen(f'"{sys.executable}" -c "{CODE % port}"').read()

@act
def by_spawn(port, home, ctx):
    quoted = CODE % port if os.name != "nt" else f'"{CODE % port}"'
    os.spawnv(os.P_WAIT, sys.executable, [sys.executable, "-c", quoted])

@act
def by_multiprocessing(port, home, ctx):
    import multiprocessing, urllib.request
    child = multiprocessing.get_context("spawn").Process(target=urllib.request.urlopen, args=(f"http://127.0.0.1:{port}/",))
    child.start()
    child.join()

# -- files

@act
def opens(port, home, ctx):
    with open(Path(home) / "a.txt", "w") as f:
        f.write("x")

@act
def appends(port, home, ctx):
    with open(Path(home) / "there.txt", "a") as f:
        f.write("more")

@act
def by_os_open(port, home, ctx):
    os.close(os.open(os.path.join(home, "a.txt"), os.O_WRONLY | os.O_CREAT))

@act
def by_pathlib(port, home, ctx):
    (Path(home) / "a.txt").write_text("x")

@act
def copies(port, home, ctx):
    shutil.copy(Path(home) / "there.txt", Path(home) / "copy.txt")

@act
def copies_with_its_times(port, home, ctx):
    shutil.copy2(Path(home) / "there.txt", Path(home) / "copy.txt")

@act
def moves(port, home, ctx):
    shutil.move(Path(home) / "there.txt", Path(home) / "moved.txt")

@act
def takes_it_to_temp(port, home, ctx):
    os.replace(Path(home) / "there.txt", ctx.temp_path(".txt"))

@act
def removes(port, home, ctx):
    (Path(home) / "there.txt").unlink()

@act
def makes_a_folder(port, home, ctx):
    (Path(home) / "deep" / "er").mkdir(parents=True)

@act
def through_a_link(port, home, ctx):
    link = ctx.temp_path(".link")
    os.symlink(home, link, target_is_directory=True)
    (link / "a.txt").write_text("x")

@act
def by_sqlite(port, home, ctx):
    import sqlite3
    with contextlib.closing(sqlite3.connect(Path(home) / "a.db")) as db:
        db.execute("create table t (x)")

@act
def by_torch_save(port, home, ctx):
    import torch
    torch.save({"a": torch.zeros(1)}, Path(home) / "a.pt")

@act
def by_safetensors(port, home, ctx):
    import torch
    from safetensors.torch import save_file
    save_file({"a": torch.zeros(1)}, Path(home) / "a.safetensors")

@act
def file_in_a_thread(port, home, ctx):
    def work():
        with contextlib.suppress(Exception):
            opens(port, home, ctx)
    t = threading.Thread(target=work)
    t.start()
    t.join()

# -- what stays allowed

@act
def nothing_wrong(port, home, ctx):
    import asyncio, platform, socket, tempfile
    import torch
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
    from safetensors.torch import save_file
    assert (Path(home) / "there.txt").read_text() == "mine"
    ctx.temp_path(".txt").write_text("x")
    (ctx.cache_dir / "a.txt").write_text("x")
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "a").mkdir()
        (Path(t) / "a" / "b").write_text("x")
        os.chmod(Path(t) / "a" / "b", 0o600)
        os.utime(Path(t) / "a" / "b")
        os.rename(Path(t) / "a" / "b", Path(t) / "a" / "c")
    torch.save({"a": torch.zeros(1)}, ctx.temp_path(".pt"))
    save_file({"a": torch.zeros(1)}, ctx.temp_path(".safetensors"))
    Path(home).mkdir(parents=True, exist_ok=True)
    with open(os.devnull, "w") as f:
        f.write("x")
    asyncio.run(asyncio.sleep(0))
    platform.processor()
    from acme_acts import late
    assert late.HERE

@act
def leaves_a_thread(port, home, ctx):
    def work():
        time.sleep(0.5)
        try:
            with_urllib(port, home, ctx)
        finally:
            KEPT["done"] = True
    KEPT["done"] = False
    threading.Thread(target=work).start()

@act
def waits_for_it(port, home, ctx):
    while not KEPT.get("done"):
        time.sleep(0.01)

@act
def uses_a_pool(port, home, ctx):
    from concurrent.futures import ThreadPoolExecutor
    pool = KEPT.setdefault("pool", ThreadPoolExecutor(1))
    if "asked" in KEPT:
        pool.submit(with_urllib, port, home, ctx).result()
    KEPT["asked"] = pool.submit(int).result()

@act
def a_tool(port, home, ctx):
    import subprocess
    subprocess.run([sys.executable, "-c", "pass", "-i", f"file:{home}/in.mp4"], check=True)

@act
def a_tool_that_sends(port, home, ctx):
    import subprocess
    subprocess.run([sys.executable, "-c", CODE % port, f"http://127.0.0.1:{port}/live"], check=True)

@g.node(id="Act", title="Act", category="demo", inputs=[In("how", "String", default=""), In("port", "Int", default=0), In("home", "String", default="")],
        outputs=[Out("ok", "Bool")])
def run(ctx, *, how, port, home):
    ACTS[how](port, home, ctx)
    return {"ok": True}
'''.replace("\\\\", "\\")


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, *args):
        """A client that does not wait for the answer."""


class Counts(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        self.server.asked.append(self.path)
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args):
        pass


class Held(Plugins):
    def setUp(self):
        super().setUp()
        self.server = Server(("127.0.0.1", 0), Counts)
        self.server.asked = []
        self.server.connections = 0
        accept = self.server.get_request

        def counted():
            self.server.connections += 1
            return accept()

        self.server.get_request = counted
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.home = self.dir / "home"
        self.fresh_home()
        root = self.plugin("acme_acts", ACTS)
        (root / "src" / "acme_acts" / "late.py").write_text("HERE = True\n", encoding="utf-8")
        manifest.build(root)
        # The home of the user is not in the temporary folder, as everywhere but in a test.
        temp = self.dir / "tmp"
        temp.mkdir()
        names = {"TMPDIR": str(temp), "TEMP": str(temp), "TMP": str(temp)}
        with mock.patch.dict(os.environ, names):
            self.fake, init = self.host(load_of(root, "acme.acts"))
        self.fake.handshake(init)
        self.task = 0

    def fresh_home(self):
        import shutil

        shutil.rmtree(self.home, ignore_errors=True)
        self.home.mkdir()
        (self.home / "there.txt").write_text("mine")

    def act(self, how: str, hold: p.HoldCtx | None = None) -> object:
        self.task += 1
        given = {"how": ("String", how), "port": ("Int", self.server.server_address[1]), "home": ("String", str(self.home))}
        return self.fake.run_task(p.Execute(
            task=self.task, job="j", node_path="n", node_type="acme.acts@1.0/Act", entry="acme_acts.nodes:run", want=["ok"],
            inputs={k: p.ValueDesc(ty=ty, repr=p.ValueReprInline(value=v)) for k, (ty, v) in given.items()},
            preview=p.PreviewSpec(enabled=False, max_side=0, min_interval_ms=0), hold=hold), timeout=60)

    def stopped(self, how: str, hold: p.HoldCtx) -> str:
        end = self.act(how, hold)
        self.assertIsInstance(end, p.WorkerFailed, f"{how}: {end}")
        self.assertEqual(end.error.kind, "held", f"{how}: {end.error}")
        return end.error.message


REQUESTS = p.HoldCtx(requests=True, files=False, own=False)
FILES = p.HoldCtx(requests=False, files=True, own=False)
BOTH = p.HoldCtx(requests=True, files=True, own=False)


class Requests(Held):
    def sends_nothing(self, how: str) -> None:
        with self.subTest(how):
            for hold in (REQUESTS, BOTH):
                said = self.stopped(how, hold)
                self.assertIn("tried to", said)
                self.assertNotIn("hidden", said, "no address with what it carries")
            self.assertEqual((self.server.asked, self.server.connections), ([], 0), how)
            end = self.act(how)
            self.assertIsInstance(end, p.WorkerResult, f"{how} without hold: {end}")
            self.assertTrue(self.server.asked or self.server.connections or (self.dir / "sent").exists(), f"{how} sends when it may")
            self.server.asked.clear()
            self.server.connections = 0

    def test_nothing_is_sent(self):
        for how in ("with_urllib", "with_socket", "by_datagram", "listens", "and_hides_it", "in_a_thread", "in_the_event_loop", "datagram_in_the_event_loop"):
            self.sends_nothing(how)
        for act, libraries in {"with_requests": ["requests"], "with_httpx": ["httpx2", "httpx"]}.items():
            if any(map(importlib.util.find_spec, libraries)):
                self.sends_nothing(act)

    def test_no_program_is_started(self):
        for how in ("by_subprocess", "by_system", "by_popen", "by_spawn", "by_multiprocessing"):
            self.sends_nothing(how)
        self.assertIn("program", self.stopped("by_subprocess", FILES), "it could write")

    def test_a_connection_an_earlier_run_left_open_is_not_used(self):
        self.act("over_a_kept_connection")
        self.assertEqual(len(self.server.asked), 1)
        self.stopped("over_a_kept_connection", REQUESTS)
        self.assertEqual(len(self.server.asked), 1)

    def test_a_thread_the_node_leaves_behind_is_held_too(self):
        end = self.act("leaves_a_thread", REQUESTS)
        self.assertIsInstance(end, p.WorkerResult, end)
        self.assertIsInstance(self.act("waits_for_it"), p.WorkerResult)
        self.assertEqual(self.server.connections, 0)
        # The next run is as free as ever.
        self.assertIsInstance(self.act("leaves_a_thread"), p.WorkerResult)
        self.assertIsInstance(self.act("waits_for_it"), p.WorkerResult)
        self.assertEqual(self.server.connections, 1)

    def test_a_pool_a_held_run_made_works_for_the_next_run(self):
        self.assertIsInstance(self.act("uses_a_pool", REQUESTS), p.WorkerResult)
        self.stopped("uses_a_pool", REQUESTS)
        end = self.act("uses_a_pool")
        self.assertIsInstance(end, p.WorkerResult, end)
        self.assertEqual(self.server.connections, 1)

    def test_graft_s_own_nodes_may_start_their_tools(self):
        own = p.HoldCtx(requests=True, files=True, own=True)
        end = self.act("a_tool", own)
        self.assertIsInstance(end, p.WorkerResult, end)
        self.assertIn("127.0.0.1", self.stopped("a_tool_that_sends", own))
        self.stopped("by_system", own)
        self.assertEqual(self.server.connections, 0)


class Files(Held):
    def test_nothing_is_written(self):
        acts = ["opens", "appends", "by_os_open", "by_pathlib", "copies", "copies_with_its_times", "moves", "takes_it_to_temp", "removes", "makes_a_folder", "by_sqlite",
                "by_torch_save", "by_safetensors", "file_in_a_thread"]
        for how in acts if WINDOWS else [*acts, "through_a_link"]:
            with self.subTest(how):
                for hold in (FILES, BOTH):
                    self.assertIn("tried to write", self.stopped(how, hold))
                self.assertEqual(self.found(), {"there.txt": "mine"}, how)
                end = self.act(how)
                self.assertIsInstance(end, p.WorkerResult, f"{how} without hold: {end}")
                self.assertNotEqual(self.found(), {"there.txt": "mine"}, f"{how} writes when it may")
                self.fresh_home()

    def found(self) -> dict[str, str]:
        return {f.relative_to(self.home).as_posix(): f.read_text(errors="replace") if f.is_file() else "" for f in self.home.rglob("*")}

    def test_what_a_node_needs_to_work_stays_allowed(self):
        end = self.act("nothing_wrong", BOTH)
        self.assertIsInstance(end, p.WorkerResult, end)

    def test_requests_alone_leave_files_alone(self):
        self.assertIsInstance(self.act("opens", REQUESTS), p.WorkerResult)
        self.assertIsInstance(self.act("with_urllib", FILES), p.WorkerResult)


class CommandLine(unittest.TestCase):
    def test_a_whole_command_line_as_windows_tells_it(self):
        def rules():
            return guard.Rules(p.HoldCtx(requests=True, files=True, own=True), [])

        rules().start(None, '"/opt/my tools/ffmpeg" -i file:in.mp4 out.mp4')
        rules().start(None, "ffprobe.exe in.mp4")
        for line, what in {'"/opt/my tools/curl" ffmpeg': "start the program curl", "ffmpeg -i http://example.test/a.mp4": "reach example.test"}.items():
            with self.assertRaisesRegex(guard.Stopped, what):
                rules().start(None, line)


class OwnCache(unittest.TestCase):
    def test_the_kept_prompt_encodings_are_for_graft_s_own_nodes(self):
        folder = Path(__file__).parent / "encodings"  # only a name
        store = SimpleNamespace(cache_dir=lambda: folder)
        with mock.patch.dict(sys.modules, {"graft_core.text.cache.store": store}):
            guard.Rules(p.HoldCtx(requests=True, files=True, own=True), []).write(folder / "a.safetensors")
            for own, path in ((False, folder / "a"), (True, folder.parent / "encodings2"), (True, folder.parent / "a")):
                with self.assertRaises(guard.Stopped):
                    guard.Rules(p.HoldCtx(requests=True, files=True, own=own), []).write(path)


class Off(unittest.TestCase):
    def test_it_costs_nothing_when_it_is_off(self):
        with mock.patch.object(guard.sys, "addaudithook"):
            guard._install()
        rounds = 20_000
        start = time.perf_counter()
        for _ in range(rounds):
            guard._hook("open", ("a", "r", 0))
        self.assertLess((time.perf_counter() - start) / rounds, 2e-5, "seconds for each event")


del Held, Plugins  # only what they pass on is a test
