"""The assistant's step with real model files on a card (v0.1.1, R3 to R5 and R16). Prints what it finds and ends with 1 when something is not as it should be.

    python -m graft_core_dev.tiny.assistant_proof SECTION FILE [--mmproj FILE] [--budget GB]

Sections: `memory` (what reading takes beside the weights, against `step.reading_bytes`), `same` (20 conversations: the answer with what is
kept is that of everything read afresh), `moves` (the model in RAM, dropped to its file and forgotten between steps; a stop in a long answer; 50 steps leave the
card as they found it), `talk` (a real conversation with tools, thoughts and a picture: speed and text), `full` (a long conversation on a card of `--budget` GB)."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

import graft as g
import torch
from graft_worker import _protocol as p
from graft_worker.context import TaskContext
from graft_worker.models.manager import ModelManager

from graft_core.assistant import step as steps
from graft_core.assistant.session import SESSION
from graft_core_dev.tiny.random_calls import TOOLS

SYSTEM = ("You are the assistant of Graft, a program for making pictures, clips and sound with workflows: graphs of nodes. Help with the open workflow. Use the tools to look and "
          "to change it, never guess the name of a node. Answer in one or two short sentences.")
GRAPH = "The open workflow: ckpt: LoadCheckpoint; pos: TextEncode text='a red fox'; sampler: Sampler model=ckpt:model positive=pos:conditioning steps=20; decode: VAEDecode; save: SaveImage."
FACTS = ["The sampler is fast when it takes few steps.", "A picture of 1024 by 1024 needs about four times the memory of one of 512 by 512.", "The seed decides the noise a picture begins with."]
failed: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    if not ok:
        failed.append(what)


class Rig:
    def __init__(self, file: Path, mmproj: Path | None, budget: float | None):
        self.models = ModelManager(torch, vram_budget_bytes=int(budget * 1e9) if budget else None)
        self.file, self.mmproj, self.dir = file, mmproj, tempfile.mkdtemp()
        self.sent: list = []
        self.cancel = threading.Event()
        self.on_text = None

    def send(self, message: object) -> None:
        self.sent.append(message)
        if self.on_text is not None and isinstance(message, p.TextChunk):
            self.on_text(message)

    def step(self, messages: list[dict], *, entry=steps.step, **more) -> dict:
        self.sent = []
        self.cancel.clear()
        task = p.Execute(task=1, job="j", node_path="", node_type="graft.core@0/step", entry="step", inputs={}, want=[],
                         preview=p.PreviewSpec(enabled=False, max_side=8, min_interval_ms=1))
        ctx = TaskContext(task=task, send=self.send, cancel=self.cancel, torch=torch, device=torch.device("cuda", 0), memory_mode="auto", models=self.models,
                          dirs=p.WorkerDirs(temp=self.dir, cache=self.dir, outputs=self.dir), preview_enabled=False)
        params = {"model": str(self.file), "name": self.file.stem, "messages": messages, "tools": TOOLS, "sampling": {"temperature": 0}, **more}
        if self.mmproj:
            params["picture_file"] = str(self.mmproj)
        self.models.begin_call(("step",))
        self.models.begin_task("auto")
        self.models.assistant = True
        try:
            with torch.inference_mode():
                return entry(ctx, **json.loads(json.dumps(params)))
        finally:
            ctx.flush()
            self.models.assistant = False
            self.models.end_task()

    @property
    def entry(self):
        return next(iter(self.models._entries.values()))

    def said(self, port: str) -> str:
        return "".join(m.text for m in self.sent if isinstance(m, p.TextChunk) and m.port == port)


def text_of(tokens: int) -> str:
    """Prose of about that many tokens."""
    return " ".join(f"Note {n}: {FACTS[n % 3]}" for n in range(tokens // 17))


def forget() -> None:
    SESSION.keys, SESSION.pieces, SESSION.saves = [], [], {}


def memory(rig: Rig) -> None:
    rig.step([{"role": "user", "text": "Hello"}], new_tokens=1)
    config, worst = rig.entry.module.model.config, 0.0
    for part in (steps.SMALL_PART, steps.PART):
        for tokens in (2_000, 15_000, 31_000):
            peak = {}
            real = steps._Reader.read

            def read(reader, real=real, peak=peak):
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                try:
                    return real(reader)
                finally:
                    peak.setdefault("took", torch.cuda.max_memory_allocated() - before)

            forget()
            with mock.patch.object(steps, "PART", part), mock.patch.object(steps._Reader, "read", read):
                out = rig.step([{"role": "user", "text": text_of(tokens)}], new_tokens=8, context=40_000)
            room = steps.memory_bytes(config, min(40_000, out["tokens"]["prompt"] + 8))
            took, planned = peak["took"] - room, steps.reading_bytes(config, part)
            worst = max(worst, took / planned)
            print(f"     parts of {part}, {out['tokens']['prompt']} tokens: memory {room / 1e6:.0f} MB, reading {took / 1e6:.0f} MB beside it, planned {planned / 1e6:.0f} MB; "
                  f"{out['tokens']['read'] / out['seconds']['read']:.0f} per s", flush=True)
    check(worst <= 1, f"{rig.file.name}: reading takes at most {100 * worst:.0f} % of what is planned for it")


def same(rig: Rig) -> None:
    system = {"role": "system", "text": SYSTEM}
    questions = ["What does the sampler do?", "Make the picture larger.", "Run it.", "Why is it slow? " + text_of(1500), "Find a node that upscales a picture."]
    equal = cases = 0
    for question in questions:
        first = [system, {"role": "user", "text": f"{question}\n\n{GRAPH}"}]
        answer = rig.step(first, new_tokens=120)["message"]
        tools = [{"role": "tool", "text": json.dumps({"ok": True, "note": text_of(100)})} for _ in answer["calls"]] or [{"role": "user", "text": "Go on."}]
        turns = {
            "after the tools": [*first, answer, *tools],
            "a new question": [system, {"role": "user", "text": question}, {"role": "assistant", "text": answer["text"] or "Done."}, {"role": "user", "text": "And in Dutch?\n\n" + GRAPH}],
            "an edited question": [system, {"role": "user", "text": f"{question} Be exact.\n\n{GRAPH}"}], "the first again": first,
        }
        for name, talk in turns.items():
            kept = rig.step(talk, new_tokens=80)
            written = list(SESSION.open.ids)
            forget()
            fresh = rig.step(talk, new_tokens=80)
            alike = written == SESSION.open.ids
            cases, equal = cases + 1, equal + alike
            print(f"     {'same' if alike else 'OTHER'}: {question[:30]!r}, {name}: kept {kept['tokens']['kept']} of {kept['tokens']['prompt']} tokens, wrote {len(written)}"
                  + ("" if alike else f"\n       kept  {kept['message']}\n       fresh {fresh['message']}"), flush=True)
            check(kept["tokens"]["kept"] > 0, f"{name}: something was kept")
    check(equal == cases, f"{rig.file.name}: {equal} of {cases} answers are those of everything read afresh")


def moves(rig: Rig) -> None:
    talk = [{"role": "system", "text": SYSTEM}, {"role": "user", "text": "Explain in six sentences how a picture is made.\n\n" + GRAPH + text_of(3000)}]
    whole = rig.step(talk, new_tokens=150, tools=[])
    times = {}
    for name, act in {"nothing": lambda: None, "in RAM": lambda: rig.models.yield_card(0), "in its file": lambda: rig.models.yield_card(1 << 50),
                      "unloaded": lambda: rig.models.unload_all()}.items():
        seen = []

        def stop(_message, seen=seen) -> None:
            seen.append(time.monotonic())
            if len(seen) == 20:
                rig.cancel.set()
                seen.append(time.monotonic())

        rig.on_text = stop
        forget()
        try:
            rig.step(talk, new_tokens=150, tools=[])
            check(False, f"{name}: the answer was stopped")
        except g.Cancelled:
            asked = seen[20]
            stopped = time.monotonic() - asked
        rig.on_text = None
        so_far = {"answer": rig.said("answer")}
        act()
        on_card, tier = torch.cuda.memory_allocated() / 1e6, rig.entry.tier if rig.models._entries else "gone"
        started = time.monotonic()
        rest = rig.step(talk, new_tokens=150, tools=[], so_far=so_far)
        times[name] = time.monotonic() - started
        check(so_far["answer"] + rig.said("answer") == whole["message"]["text"] == rest["message"]["text"],
              f"stopped after {1000 * stopped:.0f} ms, the model {name} ({tier}, {on_card:.0f} MB on the card): the rest came after {rest['seconds']['first']:.1f} s, "
              f"{rest['tokens']['read']} tokens read again, the same text")
    rig.models.yield_card(0)
    gc.collect()
    torch.cuda.empty_cache()
    rig.step(talk[:1] + [{"role": "user", "text": "Hi"}], new_tokens=5)
    before = torch.cuda.memory_allocated()
    talk = [talk[0]]
    for n in range(50):
        talk = [*talk[-8:] if talk[-1]["role"] != "user" else talk] if n % 10 else talk[:1]
        talk = [m for i, m in enumerate(talk) if i == 0 or m["role"] != "system"]
        if talk[0]["role"] != "system":
            talk = [{"role": "system", "text": SYSTEM}, *talk[1 if talk[0]["role"] == "assistant" else 0:]]
        talk = [*talk, {"role": "user", "text": f"Question {n}. {text_of(60 * (n % 7))}"}]
        talk.append(rig.step(talk, new_tokens=12, tools=[])["message"])
    after = torch.cuda.memory_allocated()
    check(after == before, f"{rig.file.name}: {before / 1e6:.1f} MB on the card before 50 steps, {after / 1e6:.1f} MB after; conversation {SESSION.size() / 1e6:.0f} MB in RAM")


def talk(rig: Rig) -> None:
    started = time.monotonic()
    ready = rig.step([{"role": "system", "text": SYSTEM}], entry=steps.prepare)
    print(f"     prepared in {time.monotonic() - started:.1f} s: {ready}", flush=True)
    messages = [{"role": "system", "text": SYSTEM}, {"role": "user", "text": "Make the picture in 28 steps and run it.\n\n" + GRAPH}]
    if rig.mmproj:
        from PIL import Image, ImageDraw

        path = Path(rig.dir) / "shapes.png"
        picture = Image.new("RGB", (1600, 1200), "white")
        draw = ImageDraw.Draw(picture)
        draw.ellipse((200, 300, 700, 800), fill="red")
        draw.rectangle((900, 300, 1400, 800), fill="blue")
        picture.save(path)
        seen = rig.step([messages[0], {"role": "user", "text": "Which shapes and colours are in this picture?", "pictures": [str(path)]}], new_tokens=80, tools=[])
        print(f"     picture: {seen}", flush=True)
        said = seen["message"]["text"].lower()
        check(all(w in said for w in ("red", "circle", "blue")), "the picture is described rightly")
    for thinking in (0, 200):
        history = list(messages)
        for _ in range(5):
            out = rig.step(history, thinking=thinking, sampling={"temperature": 0.7, "seed": 1})
            t, s = out["tokens"], out["seconds"]
            print(f"     thinking {thinking}: {out['stop']}, read {t['read']} of {t['prompt']} in {s['read']:.2f} s, first token after {s['first']:.2f} s, {t['written']} written, "
                  f"{t['written'] / max(s['write'], 1e-3):.0f} per s, {out['searches']} searches\n       {json.dumps(out['message'], ensure_ascii=False)}", flush=True)
            history.append(out["message"])
            if out["stop"] != "calls":
                break
            history += [{"role": "tool", "text": json.dumps({"ok": True, "revision": 5})} for _ in out["message"]["calls"]]
        check(out["stop"] == "end", f"thinking {thinking}: the turn ended by itself")


def full(rig: Rig) -> None:
    """Up to the longest conversation, on a smaller card: never out of memory."""
    for tokens in (3_000, 14_500, 22_000, 31_000):
        forget()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        warned = []
        handler = logging.Handler()
        handler.emit = lambda record, warned=warned: warned.append(record.getMessage())  # type: ignore[method-assign]
        logging.getLogger("graft.node").addHandler(handler)
        out = rig.step([{"role": "system", "text": SYSTEM}, {"role": "user", "text": text_of(tokens)}], new_tokens=40, tools=[])
        logging.getLogger("graft.node").removeHandler(handler)
        t, s = out["tokens"], out["seconds"]
        if out["stop"] == "context":
            print(f"     {t['prompt']} tokens: they do not fit the {out['context']} there is room for; nothing read", flush=True)
            continue
        check(not any("out of memory" in w for w in warned),
              f"{t['prompt']} tokens: context {out['context']}, {'streamed' if out['streamed'] else 'whole'}, at most {torch.cuda.max_memory_allocated() / 1e9:.2f} GB of tensors and "
              f"{torch.cuda.max_memory_reserved() / 1e9:.2f} GB held; read {t['read'] / max(s['read'], 1e-3):.0f} per s, wrote {t['written'] / max(s['write'], 1e-3):.1f} per s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=["memory", "same", "moves", "talk", "full"])
    parser.add_argument("file", type=Path)
    parser.add_argument("--mmproj", type=Path)
    parser.add_argument("--budget", type=float)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    print(f"== {args.section}: {args.file.name}" + (f", a card of {args.budget:g} GB" if args.budget else ""), flush=True)
    globals()[args.section](Rig(args.file, args.mmproj, args.budget))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
