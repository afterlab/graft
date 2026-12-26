# Copyright 2026 Sandflow. Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License. You may obtain a copy of the
# License at http://www.apache.org/licenses/LICENSE-2.0. Distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#
# Adapted for Graft from Sandflow-ai/comfyui-dust @ f8e4e27d0223bf06ceb3b13ec54a0f1e89e71abe, execute/sandbox.py (Apache-2.0). Changes: the switch is
# GRAFT_SAND3D_SANDBOX (was DUST_EXEC_SANDBOX); the comments name Graft's node instead of ComfyUI.
"""Start the executor worker in a throwaway, confined process and wait for it.

Every platform: the job folder as the only work directory, an environment with nothing inherited (no token,
no variable of Graft's), `python -I`, a wall-clock timeout after which the whole process (group, job)
is killed, Graft's Cancel honoured, output captured to a capped log.
Linux: bubblewrap when it works here (no network, read-only system, only the work directory
writable, private /tmp, PID namespace); rlimits
(CPU time, data size, file size, no core) set by the worker on itself before anything untrusted.
macOS: the same rlimits, no namespace isolation.
Windows: a Job Object (memory, CPU time, no extra process, UI restrictions, kill on close).
Every platform but macOS: the worker runs on at most WORKER_CPUS logical CPUs (`pick_cpus`; Linux: CPU
affinity set by the worker on itself, Windows: the Job Object's affinity), so its CPU time stays under
WORKER_CPUS x wall time and the CPU-time limit (WORKER_CPUS x timeout + 10 s) never comes first.

`bwrap_command` adapts Sandflow's evaluation harness (Apache-2.0): same mounts and interpreter-prefix discovery; `artifact` is copied from it.
"""
from __future__ import annotations

import functools
import itertools
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
WORKER = HERE / "worker.py"
IS_WINDOWS = os.name == "nt"
LOG_TAIL_BYTES = 64 * 1024
LOG_MAX_BYTES = 32 * 1024 * 1024  # Windows has no RLIMIT_FSIZE: the parent watches the log itself.
# Logical CPUs one worker may run on at once. Blender's module takes no thread-count setting (bpy is
# started without command-line arguments, so `--threads` is out of reach) and its task scheduler
# (oneTBB) sizes its pool from the process's CPU affinity: the affinity is the cap that bpy honours,
# and it also bounds any other thread pool, since threads beyond it share these CPUs.
WORKER_CPUS = 4
_rotation = itertools.count()


def artifact(path, max_bytes=None):
    """Read a regular file made in the sandbox without following any links."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
                     | getattr(os, "O_BINARY", 0))
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or (IS_WINDOWS and os.path.islink(path)):
            raise ValueError(f"Invalid sandbox artifact: {Path(path).name}")
        if max_bytes is not None and info.st_size > max_bytes:
            raise ValueError(f"Sandbox artifact {Path(path).name} is larger than {max_bytes} bytes")
        return stream.read()


def pick_cpus(n=WORKER_CPUS):
    """The logical CPUs (ids) for the next worker: `n` of those this process may use, rotating from one
    run to the next (and by process id) so that workers started side by side share the machine. None
    when there is nothing to cap (n or fewer CPUs) or no way to cap (macOS)."""
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        stride = 1
    elif IS_WINDOWS:
        from . import winjob
        allowed = winjob.process_cpus()
        # Windows numbers the two hyperthreads of a core next to each other: every other one spreads
        # the worker over n physical cores when there are enough.
        stride = 2 if len(allowed) >= 2 * n else 1
    else:
        return None
    if len(allowed) <= n:
        return None
    start = (os.getpid() + next(_rotation) * n * stride) % len(allowed)
    return sorted({allowed[(start + i * stride) % len(allowed)] for i in range(n)})


def clean_env(work):
    """The worker's whole environment: nothing from Graft's (tokens, proxies, PYTHON*)."""
    common = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1",
              "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "SAND3D_STRICT": "0"}
    if IS_WINDOWS:
        root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        return {**common, "SYSTEMROOT": root, "WINDIR": root, "TEMP": str(work), "TMP": str(work),
                "USERPROFILE": str(work), "PATH": os.path.join(root, "System32"), "LANG": "C.UTF-8"}
    return {**common, "PATH": "/usr/bin:/bin", "HOME": str(work), "TMPDIR": str(work), "LANG": "C.UTF-8"}


@functools.lru_cache(maxsize=None)
def bwrap_status():
    """(path, None) when bubblewrap can create namespaces here, else (None, reason)."""
    if sys.platform != "linux":
        return None, "not Linux"
    mode = os.environ.get("GRAFT_SAND3D_SANDBOX", "auto").lower()
    if mode == "off":
        return None, "disabled by GRAFT_SAND3D_SANDBOX=off"
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return None, "bubblewrap (bwrap) is not installed"
    try:
        probe = subprocess.run([bwrap, "--unshare-all", "--die-with-parent", "--ro-bind", "/", "/",
                                "--", "/bin/true"], capture_output=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, f"bubblewrap failed to start: {error}"
    if probe.returncode:
        return None, ("bubblewrap cannot create namespaces here (user namespaces disabled?): "
                      + probe.stderr.decode(errors="replace").strip()[:200])
    return bwrap, None


def bwrap_command(bwrap, python, work, env):
    # Leave the venv symlink intact. Its actual interpreter may be managed outside /usr.
    exe = Path(shutil.which(python) or python).absolute()
    if not exe.exists():
        raise FileNotFoundError(python)
    roots = {Path(name) for name in ("/usr", "/lib", "/lib64", "/bin", "/etc/ld.so.cache")
             if Path(name).exists()}
    # uv-managed venvs can point through a version alias in the parent directory.
    interpreters = [exe]
    while interpreters[-1].is_symlink():
        link = interpreters[-1]
        interpreters.append(Path(os.path.abspath(link.parent / os.readlink(link))))
    for interpreter in {*interpreters, exe.resolve()}:
        prefix = interpreter.parent.parent
        if not any(prefix.is_relative_to(root) for root in roots):
            roots.add(prefix)
    roots.add(HERE)
    mounts = [arg for root in sorted(roots) for arg in ("--ro-bind", str(root), str(root))]
    setenv = [arg for key, value in env.items() if key not in ("HOME", "TMPDIR")
              for arg in ("--setenv", key, value)]
    return [bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", *mounts,
            "--bind", str(Path(work).resolve()), "/work", "--chdir", "/work",
            "--setenv", "HOME", "/work", "--setenv", "TMPDIR", "/work", *setenv,
            "--", str(exe), "-I", "-B", str(WORKER), "/work"]


def describe():
    """One line: how programs are confined on this machine."""
    if IS_WINDOWS:
        return "Windows Job Object (memory, CPU time, no child process, UI limits)"
    bwrap, reason = bwrap_status()
    if bwrap:
        return "bubblewrap (no network, read-only system) + rlimits"
    return f"rlimits only ({reason})"


def run(python, work, *, timeout, interrupted=None):
    """Run the worker on `work` (request.json, program.py already there). Returns
    (returncode or None, why it was stopped or None, log tail, usage), where usage is
    {"cpu_s": CPU seconds of the worker, "peak_mb": peak memory, ...} as far as the OS reports it, else
    {}. It tells which limit stopped a worker that died without a result. Linux: the process tree is
    sampled in /proc while it runs (bubblewrap does not reap the worker in a way wait4 can account
    for), adding "data_mb" (peak VmData, what RLIMIT_DATA caps) and "threads"; POSIX: wait4 CPU time of
    a direct child; Windows: the Job Object's accounting (user CPU time, peak committed memory)."""
    work = Path(work)
    env = clean_env(work)
    log_path = work / "worker.log"
    creationflags = 0
    if IS_WINDOWS:
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        cmd = [str(python), "-I", "-B", str(WORKER), str(work)]
    else:
        bwrap, reason = bwrap_status()
        if bwrap:
            cmd = bwrap_command(bwrap, python, work, env)
        elif os.environ.get("GRAFT_SAND3D_SANDBOX", "auto").lower() == "require":
            raise RuntimeError(f"GRAFT_SAND3D_SANDBOX=require but {reason}")
        else:
            cmd = [str(python), "-I", "-B", str(WORKER), str(work)]
    job = None
    stopped = None
    usage = {}
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.PIPE, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=not IS_WINDOWS,
                                creationflags=creationflags)
        try:
            if IS_WINDOWS:
                from . import winjob
                limits = _request_limits(work)
                # A venv's python.exe (uv, venv) is a launcher that starts the base interpreter as
                # its child: the job then holds two processes, and neither can start a third.
                launcher = (Path(python).resolve().parent.parent / "pyvenv.cfg").exists()
                job = winjob.Job(memory_mb=limits["memory_mb"], cpu_seconds=limits["cpu_s"],
                                 processes=2 if launcher else 1, cpus=limits.get("cpus"))
                job.assign(proc._handle)
            proc.stdin.write(b"go\n")  # The worker waits for this before reading the program.
            proc.stdin.close()
            deadline = time.monotonic() + timeout
            while _poll(proc, usage) is None:
                if sys.platform == "linux":
                    _sample_tree(proc.pid, usage)
                if interrupted is not None and interrupted():
                    stopped = "interrupted"
                    break
                if time.monotonic() > deadline:
                    stopped = f"timeout after {timeout} s"
                    break
                try:
                    if log_path.stat().st_size > LOG_MAX_BYTES:
                        stopped = f"output larger than {LOG_MAX_BYTES // 2**20} MB"
                        break
                except OSError:
                    pass
                time.sleep(0.2)
        except BaseException:
            stopped = stopped or "error"
            raise
        finally:
            if _poll(proc, usage) is None:
                _kill(proc, job)
            _poll(proc, usage, block=True)
            if job is not None:
                try:
                    usage.update(job.usage())
                except OSError:
                    pass
                job.close()
    return proc.returncode, stopped, _tail(log_path), usage


def _sample_tree(root, usage):
    """Linux: CPU time, peak RSS, peak VmData and thread count of the process tree under `root`, from
    /proc, kept as maxima in `usage` (the last sample is at most one poll interval old)."""
    try:
        parents = {}
        for entry in os.scandir("/proc"):
            if entry.name.isdigit():
                try:
                    with open(f"/proc/{entry.name}/stat", "rb") as stream:
                        fields = stream.read().rsplit(b")", 1)[1].split()
                    parents[int(entry.name)] = (int(fields[1]), fields)
                except (OSError, IndexError, ValueError):
                    continue
        tree, frontier = set(), {root}
        while frontier:
            tree |= frontier
            frontier = {pid for pid, (ppid, _) in parents.items() if ppid in frontier and pid not in tree}
        ticks = os.sysconf("SC_CLK_TCK")
        cpu = threads = rss = data = 0
        for pid in tree:
            fields = parents.get(pid, (0, None))[1]
            if fields is None:
                continue
            cpu += (int(fields[11]) + int(fields[12])) / ticks  # utime + stime of all its threads
            threads += int(fields[17])
            try:
                with open(f"/proc/{pid}/status", "rb") as stream:
                    for line in stream:
                        if line.startswith(b"VmHWM:"):
                            rss = max(rss, int(line.split()[1]) // 1024)
                        elif line.startswith(b"VmData:"):
                            data += int(line.split()[1]) // 1024
            except (OSError, ValueError, IndexError):
                pass
    except OSError:
        return
    usage["cpu_s"] = max(usage.get("cpu_s", 0), round(cpu, 2))
    usage["peak_mb"] = max(usage.get("peak_mb", 0), rss)
    usage["data_mb"] = max(usage.get("data_mb", 0), data)
    usage["threads"] = max(usage.get("threads", 0), threads)


def _poll(proc, usage, block=False):
    """proc.poll() / proc.wait(), but on POSIX reap with wait4 to keep the CPU time of the child and its
    reaped descendants (without bubblewrap, the worker itself; under it, see _sample_tree)."""
    if proc.returncode is not None:
        return proc.returncode
    if IS_WINDOWS or not hasattr(os, "wait4"):
        return proc.wait() if block else proc.poll()
    try:
        pid, status, rusage = os.wait4(proc.pid, 0 if block else os.WNOHANG)
    except ChildProcessError:  # Already reaped elsewhere: no rusage.
        return proc.wait() if block else proc.poll()
    if pid == 0:
        return None
    proc.returncode = os.waitstatus_to_exitcode(status)
    # CPU only: ru_maxrss is not used, it counts the pages the child shared with the node's process right after the
    # fork, not the worker's own peak.
    usage["cpu_s"] = max(usage.get("cpu_s", 0), round(rusage.ru_utime + rusage.ru_stime, 2))
    return proc.returncode


def _request_limits(work):
    import json
    return json.loads((Path(work) / "request.json").read_text(encoding="utf-8"))["limits"]


def _kill(proc, job):
    if job is not None:
        job.terminate()
    elif not IS_WINDOWS:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.kill()


def _tail(path):
    try:
        with open(path, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - LOG_TAIL_BYTES))
            return stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
