# Copyright 2026 Sandflow. Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License. You may obtain a copy of the
# License at http://www.apache.org/licenses/LICENSE-2.0. Distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#
# Adapted for Graft from Sandflow-ai/comfyui-dust @ f8e4e27d0223bf06ceb3b13ec54a0f1e89e71abe, execute/__init__.py (Apache-2.0). Kept from it: the order of the
# layers, the limits and the way a stop is explained (`explain_stop`, `explain_exit`, `strip_startup_noise`). Changed for Graft:
# the job folder is the node's own (the run's temporary folder), the interpreter is the graft.sand3d environment's own (no
# environment is built here: Graft builds it), the result holds the GLB and the USD layer with the parts and joints, and every
# failure names the line of the program where one is known.

"""Run a Sand3D program confined and return its GLB and OpenUSD layer.

    from graft_sand3d.run import execute
    result = execute(program, job)      # result.ok, result.glb, result.usd (paths in job), result.parts, result.log

Layers, in order: the static policy (policy.py) in the node's process, which never imports bpy or sand3d; a throwaway
confined process (sandbox.py) running worker.py, which re-checks the policy, restricts builtins and imports, turns off
sand3d's own file I/O and installs an audit hook before the program runs; limits on time, memory and file size; the files
read back without following links.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import secrets
import signal
import sys
import time

from graft_sand3d import policy, sandbox

FORMS = ("auto", "parts", "flat")
DEFAULT_TIMEOUT_S = 240
DEFAULT_MEMORY_MB = 6144
FILE_MB = 512
MAX_GLB_BYTES = 256 * 1024 * 1024
# Lines Blender prints at start-up in every run, harmless: two optional glTF compression libraries (absent from the Linux bpy
# wheel, present in the Windows one), a mounted-file-systems probe that the sandbox's /proc makes fail, and the warm-up export
# of a cube (worker.warm_up). Hidden only before the worker's start marker, which carries a per-run nonce the program cannot
# know: nothing the program prints is ever hidden.
STARTUP_NOISE = re.compile(
    r"^hwloc/linux: failed to find sysfs cpu topology directory"  # the sandbox has no /sys
    r"|system\.path\s+\| WARNING Could not get a list of mounted file-systems"
    r"|^ERROR (Draco|MeshOptimizer) is not available because library could not be found at "
    r"|^INFO (Draco|MeshOptimizer) is available, use library at "
    r"|\| INFO: (Starting glTF 2\.0 export|Extracting primitive: |Primitives created: |Finished glTF 2\.0 export in )")
# Where faulthandler found the program when its time ran out: the innermost frame of program.py comes first.
DUMPED_LINE = re.compile(r'File "program\.py", line (\d+)')


@dataclass
class Result:
    ok: bool
    status: str
    error: str | None = None
    glb: Path | None = None
    usd: Path | None = None
    parts: list[str] = field(default_factory=list)
    joints: list[str] = field(default_factory=list)
    line: int | None = None
    log: str = ""
    details: dict = field(default_factory=dict)
    seconds: float = 0.0
    sandbox: str = ""

    def message(self) -> str:
        """The failure in one paragraph, its line first when it is known."""
        error = self.error or self.status
        if self.line and f"line {self.line}" not in error:
            return f"line {self.line}: {error}"
        return error


def clean_program(text: str) -> str:
    """The program from a model reply: drop a Markdown fence and chat end tokens, if any."""
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    fenced = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    return text.strip("\n") + "\n"


def execute(program: str, job: Path, *, form: str = "auto", timeout: float = DEFAULT_TIMEOUT_S,
            memory_mb: int = DEFAULT_MEMORY_MB, python: str | None = None, interrupted=None) -> Result:
    """Run `program` in the job folder `job` (made empty here). Never raises for a bad program: see Result.status (OK,
    ERR_POLICY, ERR_EXEC, ERR_TIMEOUT, ERR_LIMIT, ERR_INTERRUPTED, ERR_EXPORT, ERR_SANDBOX)."""
    started = time.monotonic()
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}")
    program = clean_program(program)
    verdict = policy.check(program)
    if not verdict:
        return Result(False, "ERR_POLICY", "the program was refused before it ran:\n" + verdict.message(),
                      line=first_line(verdict.errors), seconds=time.monotonic() - started)
    job = Path(job)
    job.mkdir(parents=True, exist_ok=True)
    result = _run(program, job, python or sys.executable, form=form, timeout=timeout, memory_mb=memory_mb,
                  interrupted=interrupted)
    result.seconds = time.monotonic() - started
    return result


def first_line(errors: list[str]) -> int | None:
    match = re.match(r"line (\d+):", errors[0]) if errors else None
    return int(match.group(1)) if match else None


def _run(program, work, python, *, form, timeout, memory_mb, interrupted):
    (work / "program.py").write_text(program, encoding="utf-8")
    limits = {"cpu_s": default_cpu_s(timeout), "memory_mb": int(memory_mb), "file_mb": FILE_MB,
              "cpus": sandbox.pick_cpus()}
    marker = f"--- sand3d worker {secrets.token_hex(8)}: program starts ---"
    # When the parent stops it (wall clock): the worker dumps where the program is just before, so its line can be named.
    request = {"form": form, "marker": marker, "limits": limits, "deadline": time.time() + timeout}
    (work / "request.json").write_text(json.dumps(request), encoding="utf-8")
    try:
        code, stopped, log, usage = sandbox.run(python, work, timeout=timeout, interrupted=interrupted)
    except (OSError, RuntimeError) as error:
        return Result(False, "ERR_SANDBOX", f"{type(error).__name__}: {error}", sandbox=sandbox.describe())
    log = strip_startup_noise(log, marker)
    result = Result(False, "ERR_EXEC", log=log, sandbox=sandbox.describe())
    if usage:
        result.details["usage"] = usage
    if stopped:
        result.status, result.error = explain_stop(stopped, timeout)
        found = DUMPED_LINE.search(log)
        result.line = int(found.group(1)) if found else None
        return result
    try:
        raw = sandbox.artifact(work / "result.json", max_bytes=1024 * 1024)
        row = json.loads(raw) if raw else None
    except (ValueError, OSError):
        row = None
    if not isinstance(row, dict):
        result.status, result.error = explain_exit(code, usage, limits)
        return result
    result.status = str(row.get("status", "ERR_EXEC"))
    result.error = row.get("error")
    result.line = row.get("line") or (first_line([result.error]) if result.error else None)
    result.details.update({k: v for k, v in row.items() if k not in ("status", "error", "line")})
    error = str(result.error or "")
    if result.status == "ERR_EXEC" and error.startswith("MemoryError"):
        result.status = "ERR_LIMIT"
        result.error = (f"memory limit: the program asked for more memory than {limits['memory_mb']} MB allow ({error}). "
                        "Raise memory_mb if the object is meant to be that large.")
    elif result.status == "ERR_EXEC" and "File too large" in error:  # EFBIG: Python ignores SIGXFSZ.
        result.status = "ERR_LIMIT"
        result.error = f"file-size limit: a file larger than {limits['file_mb']} MB was refused ({error})."
    if result.status == "OK":
        try:
            glb = sandbox.artifact(work / str(row["glb"]), max_bytes=MAX_GLB_BYTES)
            usd = sandbox.artifact(work / str(row["usd"]), max_bytes=MAX_GLB_BYTES)
        except (ValueError, OSError, KeyError) as error:
            glb = usd = None
            result.error = str(error)
        if not glb or glb[:4] != b"glTF" or not usd or not usd.startswith(b"#usda"):
            result.status = "ERR_EXPORT"
            result.error = result.error or "the run ended without a valid GLB and USD layer"
        else:
            result.ok, result.glb, result.usd = True, work / str(row["glb"]), work / str(row["usd"])
            result.parts, result.joints = list(row.get("parts", [])), list(row.get("joints", []))
    return result


def default_cpu_s(timeout: float) -> int:
    """CPU-time limit for a wall-clock timeout: the worker runs on at most WORKER_CPUS logical CPUs, so its CPU time cannot
    pass WORKER_CPUS x timeout; 10 s on top for start-up and the parent's polling."""
    return sandbox.WORKER_CPUS * int(timeout) + 10


def strip_startup_noise(log: str, marker: str) -> str:
    """The log without Blender's harmless start-up lines and without what the exporters print after the program has ended.
    Only the part before the worker's start marker is filtered, and the part after its end marker left out; without the
    marker the log is returned unchanged."""
    head, found, tail = log.partition(marker)
    if not found:
        return log
    tail = tail.partition(marker.replace("starts", "ends"))[0]
    tail = tail[2:] if tail.startswith("\r\n") else tail[1:] if tail.startswith("\n") else tail
    kept = [line for line in head.splitlines() if line.strip() and not STARTUP_NOISE.search(line)]
    return "\n".join(kept + [tail]) if kept else tail


def explain_stop(stopped: str, timeout: float) -> tuple[str, str]:
    """Status and message for a worker the parent stopped (sandbox.run's `stopped`)."""
    kind = stopped.split()[0]
    if kind == "timeout":
        return "ERR_TIMEOUT", (f"time limit: the program was still running after {timeout:g} s and was stopped. "
                               "Raise timeout_s for a very detailed object.")
    if kind == "interrupted":
        return "ERR_INTERRUPTED", "the run was cancelled."
    if kind == "output":
        return "ERR_LIMIT", f"output limit: the program printed more than {sandbox.LOG_MAX_BYTES // 2**20} MB and was stopped."
    return "ERR_LIMIT", f"the run was stopped: {stopped}"


# A peak this close to memory_mb counts as reaching it. On Linux the cap (RLIMIT_DATA) counts VmData (reserved private memory),
# sampled as "data_mb"; elsewhere the peak is resident/committed memory.
MEMORY_NEAR = 0.9
# The CPU time is sampled every poll interval (0.2 s): what the last interval used is unseen, up to 0.2 s per running thread.
CPU_SAMPLE_S = 0.2
SIGNALS = {getattr(signal, name): name for name in ("SIGKILL", "SIGSEGV", "SIGABRT", "SIGBUS", "SIGXCPU",
                                                     "SIGXFSZ", "SIGTERM") if hasattr(signal, name)}
WINDOWS_NO_MEMORY = (0xC0000017, 0xC000012D)  # STATUS_NO_MEMORY, STATUS_COMMITMENT_LIMIT


def explain_exit(code, usage: dict, limits: dict) -> tuple[str, str]:
    """Status and message for a worker that ended without writing its result: which limit stopped it, from its exit code and
    the CPU time and peak memory the OS reported (sandbox.run's `usage`)."""
    sig = None
    if os.name != "nt" and code is not None:
        # Negative: killed by a signal (plain process). 128 + n: bubblewrap reporting its child's signal.
        sig = -code if code < 0 else (code - 128 if 128 < code < 160 else None)
    name = SIGNALS.get(sig, f"signal {sig}") if sig else None
    cpu = usage.get("user_cpu_s", usage.get("cpu_s"))  # Windows caps user time; POSIX user + system.
    peak = usage.get("data_mb") or usage.get("peak_mb")
    running = usage.get("threads", 1)
    if limits.get("cpus"):  # Threads beyond the CPU cap wait: they add no unseen CPU time.
        running = min(running, len(limits["cpus"]))
    margin = 1 + CPU_SAMPLE_S * running
    cpu_limit, memory_mb, file_mb = limits["cpu_s"], limits["memory_mb"], limits["file_mb"]
    facts = ", ".join(part for part in (
        f"CPU time {cpu:.0f} s of {cpu_limit} s" if cpu is not None else "",
        f"peak memory {peak} MB, memory_mb = {memory_mb}" if peak is not None else "") if part)
    if cpu is not None and cpu < 0.05 and peak is not None and peak < 64:
        facts = ""  # Nothing was measured (e.g. the worker ran outside the sampled tree).
    how = f"exit code {code}" + (f", {name}" if name else "")
    if name == "SIGXCPU" or (cpu is not None and cpu >= cpu_limit - margin):
        return "ERR_LIMIT", (
            f"CPU-time limit: the program used {cpu if cpu is not None else cpu_limit:.0f} s of CPU time, the limit is "
            f"{cpu_limit} s ({sandbox.WORKER_CPUS} x timeout_s + 10 s; all of Blender's threads count). Raise timeout_s to "
            f"allow more. ({how})")
    if name == "SIGXFSZ":
        return "ERR_LIMIT", f"file-size limit: the program tried to write a file larger than {file_mb} MB. ({how})"
    if (peak is not None and peak >= MEMORY_NEAR * memory_mb) or (os.name == "nt" and code in WINDOWS_NO_MEMORY):
        return "ERR_LIMIT", (f"memory limit: the program reached memory_mb = {memory_mb} MB ({facts}; {how}). "
                             "Raise memory_mb if the object is meant to be that large.")
    if name == "SIGKILL" and facts:
        return "ERR_EXEC", (
            f"the run was killed (SIGKILL) below its CPU limit ({facts}). Its own limits did not do it: most likely the "
            "system ran out of memory. Free memory or lower memory_mb.")
    if name in ("SIGSEGV", "SIGABRT", "SIGBUS"):
        return "ERR_EXEC", (
            f"the run crashed ({name}{'; ' + facts if facts else ''}). Blender's C code crashes instead of raising "
            "MemoryError when an allocation is refused under memory_mb: if the object is very large, raise memory_mb; "
            "otherwise it is a crash inside Blender on this program.")
    return "ERR_EXEC", f"the run ended without a result ({how}" + (f"; {facts})" if facts else ")")
