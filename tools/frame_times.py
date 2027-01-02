"""Frame times of the Graft window during a real run, to look into stutter.

    python tools/frame_times.py path/to/graft [arguments for graft]
    python tools/frame_times.py --log FILE

The first form starts Graft with a frame log and says every second how the window kept up; run a workflow in it, then
close it (or press Ctrl+C) for the summary. The second form sums up a log that is there already (Graft writes one when
the environment variable GRAFT_FRAME_LOG names a file). The load of an NVIDIA card is shown beside the frames when
nvidia-smi is installed.

gap: milliseconds from one frame to the next, while frames follow each other. work: what the window itself spent on a
frame. A display at 60 Hz has a gap of 16.7, one at 144 Hz 6.9. pace: about how many times a second what moves is drawn
again, and why: free (nothing speaks against the full pace), run (a run uses the graphics card) or late (frames came late).
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def parse(line: str) -> dict:
    """The numbers of a line, and the reason for the pace in words (a log of 0.1.6 has neither)."""
    said = dict(part.split("=", 1) for part in line.split())
    return {key: value if key == "reason" else float(value) for key, value in said.items()}


def gpu_load() -> str:
    """The load of each NVIDIA card in percent, or nothing."""
    tool = shutil.which("nvidia-smi")
    if tool is None:
        return ""
    ask = [tool, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    try:
        said = subprocess.run(ask, capture_output=True, text=True, timeout=5, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return " / ".join(f"{load.strip()} %" for load in said.splitlines() if load.strip())


def row(second: dict, load: str) -> str:
    pace = f"pace {second['pace']:.0f} ({second['reason']})" if "pace" in second else ""
    return (
        f"{second['t']:7.0f} s  {second['frames']:4.0f} frames  gap {second['gap_avg']:6.2f} avg "
        f"{second['gap_p95']:6.2f} p95 {second['gap_max']:6.2f} max  work {second['work_avg']:5.2f} avg "
        f"{second['work_max']:6.2f} max  {pace}  {load}"
    ).rstrip()


def summary(seconds: list[dict]) -> str:
    """One line over the seconds in which the window drew more than now and then."""
    busy = [s for s in seconds if s["frames"] >= 10]
    if not busy:
        return "No second with 10 frames or more: nothing moved in the window."
    frames = sum(s["frames"] for s in busy)

    def mean(key: str) -> float:
        return sum(s[key] * s["frames"] for s in busy) / frames

    return (
        f"{len(busy)} busy seconds, {frames:.0f} frames: gap {mean('gap_avg'):.2f} ms avg "
        f"({1000 / max(mean('gap_avg'), 0.01):.0f} fps), worst second p95 {max(s['gap_p95'] for s in busy):.2f}, "
        f"longest {max(s['gap_max'] for s in busy):.2f}; work {mean('work_avg'):.2f} ms avg, "
        f"longest {max(s['work_max'] for s in busy):.2f}"
    )


def follow(command: list[str]) -> list[dict]:
    """Runs Graft and prints a row a second until it closes."""
    seconds: list[dict] = []
    with tempfile.TemporaryDirectory() as folder:
        log = Path(folder) / "frames.log"
        log.touch()
        app = subprocess.Popen(command, env={**os.environ, "GRAFT_FRAME_LOG": str(log)})
        try:
            with log.open(encoding="utf-8") as lines:
                line = ""
                while True:
                    ended = app.poll() is not None
                    while more := lines.readline():
                        line += more
                        # The rest of a line that is still being written comes with the next look.
                        if not line.endswith("\n"):
                            break
                        second = parse(line)
                        line = ""
                        seconds.append(second)
                        if second["frames"]:
                            print(row(second, gpu_load()), flush=True)
                    if ended:
                        break
                    time.sleep(0.5)
        except KeyboardInterrupt:
            app.terminate()
            app.wait()
    return seconds


def main(arguments: list[str]) -> int:
    if not arguments or arguments[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if arguments else 2
    if arguments[0] == "--log":
        if len(arguments) != 2:
            print("--log needs one file", file=sys.stderr)
            return 2
        text = Path(arguments[1]).read_text(encoding="utf-8")
        seconds = [parse(line) for line in text.splitlines() if line]
        for second in seconds:
            if second["frames"]:
                print(row(second, ""))
    else:
        seconds = follow(arguments)
    print(summary(seconds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
