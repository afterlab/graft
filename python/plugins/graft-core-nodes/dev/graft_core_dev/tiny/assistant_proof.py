"""The assistant's step with real model files on a card (v0.1.1, R3 to R5 and R16). Prints what it finds and ends with 1 when something is not as it should be.

    python -m graft_core_dev.tiny.assistant_proof SECTION FILE [--mmproj FILE] [--budget GB]

Sections: `memory` (what reading takes beside the weights, against `step.reading_bytes`), `same` (20 conversations: the answer with what is
kept is that of everything read afresh), `moves` (the model in RAM, dropped to its file and forgotten between steps; a stop in a long answer; 50 steps leave the
card as they found it), `stops` (how long a stop takes while it loads, goes to the card, reads and writes), `talk` (a real conversation with tools, thoughts and a picture: speed and text), `full` (a long conversation on a card of `--budget` GB), `answers` (ten fixed questions, to be read)."""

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
STEP = 0.125  # between two scores from 16 to 32 in bf16, as the last layer gives them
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
        self.on_text = self.watch = None

    def send(self, message: object) -> None:
        self.sent.append(message)
        if self.watch is not None:
            self.watch(message)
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
        self.models.assistant, self.models.backend.check = True, ctx.check_cancelled
        try:
            with torch.inference_mode():
                return entry(ctx, **json.loads(json.dumps(params)))
        finally:
            ctx.flush()
            self.models.assistant = False
            del self.models.backend.check
            self.models.end_task()

    @property
    def entry(self):
        return next(iter(self.models._entries.values()))

    def said(self, port: str) -> str:
        return "".join(m.text for m in self.sent if isinstance(m, p.TextChunk) and m.port == port)


def text_of(tokens: int) -> str:
    """Prose of about that many tokens."""
    return " ".join(f"Note {n}: {FACTS[n % 3]}" for n in range(tokens // 23))


def forget() -> None:
    SESSION.keys, SESSION.pieces, SESSION.saves = [], [], {}


def memory(rig: Rig) -> None:
    rig.step([{"role": "user", "text": "Hello"}], new_tokens=1)
    config, worst = rig.entry.module.model.config, 0.0
    for part in (steps.SMALL_PART, 512, 1024):
        for tokens in (2_000, 14_000, 30_000):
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
            if "took" not in peak:
                print(f"     parts of {part}, {out['tokens']['prompt']} tokens: no room for them ({out['context']})", flush=True)
                continue
            tokens = out["tokens"]["prompt"] + 8
            room = steps.memory_bytes(config, tokens)
            took, planned = peak["took"] - room, steps.reading_bytes(config, part, tokens)
            worst = max(worst, took / planned)
            layer = max((config.per_layer_config[n] for n in range(config.num_hidden_layers)), key=lambda c: c.head_dim)  # the widest
            print(f"     hidden {config.hidden_size}, heads {layer.num_attention_heads} of {layer.head_dim}, for keys {layer.num_key_value_heads}, parts of {part}, {out['tokens']['prompt']} tokens: memory {room / 1e6:.0f} MB, reading {took / 1e6:.0f} MB beside it, planned {planned / 1e6:.0f} MB; "
                  f"{out['tokens']['read'] / out['seconds']['read']:.0f} per s", flush=True)
    check(worst <= 1, f"{rig.file.name}: reading takes at most {100 * worst:.0f} % of what is planned for it")


def same(rig: Rig) -> None:
    system = {"role": "system", "text": SYSTEM}
    questions = ["What does the sampler do?", "Make the picture larger.", "Run it.", "Why is it slow? " + text_of(1500), "Find a node that upscales a picture."]
    cases = first = equal = control = 0
    worst = usually = 0.0
    wrong: list[tuple] = []
    for question in questions:
        start = [system, {"role": "user", "text": f"{question}\n\n{GRAPH}"}]
        answer = rig.step(start, new_tokens=120)["message"]
        tools = [{"role": "tool", "text": json.dumps({"ok": True, "note": text_of(100)})} for _ in answer["calls"]] or [{"role": "user", "text": "Go on."}]
        turns = {
            "after the tools": [*start, answer, *tools],
            "a new question": [system, {"role": "user", "text": question}, {"role": "assistant", "text": answer["text"] or "Done."}, {"role": "user", "text": "And in Dutch?\n\n" + GRAPH}],
            "an edited question": [system, {"role": "user", "text": f"{question} Be exact.\n\n{GRAPH}"}], "the first again": start,
        }
        for name, talk in turns.items():
            kept, one = scored(rig, talk)
            forget()
            with mock.patch.object(steps, "PART", 300):  # read afresh in other parts: what differs from `two` is arithmetic alone
                _, three = scored(rig, talk)
            forget()
            _, two = scored(rig, talk)  # the last, so that the next case keeps what is read in the usual parts
            cases, first, equal, control = cases + 1, first + (one[0][0] == two[0][0]), equal + (apart(one, two) is None), control + (apart(three, two) is None)
            off, usual = distance(one, two), distance(three, two)
            worst, usually = max(worst, off), max(usually, usual)
            if (gap := behind(one, two)) and max(gap) > STEP:
                wrong.append((question[:30], name, gap))
            print(f"     {question[:30]!r}, {name}: kept {kept['tokens']['kept']} of {kept['tokens']['prompt']} tokens; scores of the next token off by {off:.3f}, "
                  f"in other parts by {usual:.3f}; kept against afresh: {told(one, two)}; other parts against afresh: {told(three, two)}", flush=True)
            check(kept["tokens"]["kept"] > 0, f"{name}: something was kept")
    print(f"     {first} of {cases} next tokens the same; whole answers of up to 80 tokens: {equal} of {cases} the same with what was kept, {control} of {cases} when read afresh in other parts; "
          f"scores off by at most {worst:.3f} and {usually:.3f}", flush=True)
    check(not wrong, f"{rig.file.name}: where a token differs from that of everything read afresh, the two lay within {STEP} of each other, one step of bf16: {wrong or 'all of them'}")


Scores = list[tuple[int, torch.Tensor]]  # of every token written: which, and the scores it was chosen by


def scored(rig: Rig, talk: list[dict]) -> tuple[dict, Scores]:
    seen: Scores = []
    real = steps.Writing.pick

    def pick(writing, logits, sampling):
        token = real(writing, logits, sampling)
        seen.append((token, logits.cpu()))
        return token

    with mock.patch.object(steps.Writing, "pick", pick):
        return rig.step(talk, new_tokens=80), seen


def distance(a: Scores, b: Scores) -> float:
    """How far the scores of the next token are apart, among the likeliest 64."""
    best = b[0][1].topk(64).indices
    return float((a[0][1][best] - b[0][1][best]).abs().max())


def apart(a: Scores, b: Scores) -> int | None:
    """The first token that differs."""
    return next((n for n, (x, y) in enumerate(zip(a, b, strict=False)) if x[0] != y[0]), None)


def behind(a: Scores, b: Scores) -> list[float]:
    """Where the answers part: how far the other's token lay behind the own one, in each."""
    n = apart(a, b)
    return [] if n is None else [float(s[n][1][s[n][0]] - s[n][1][o[n][0]]) for s, o in ((a, b), (b, a))]


def told(a: Scores, b: Scores) -> str:
    n, gap = apart(a, b), behind(a, b)
    if n is None:
        return "the same"
    return f"another token {n}, which lay {gap[0]:.3f} and {gap[1]:.3f} behind"


def moves(rig: Rig) -> None:
    talk = [{"role": "system", "text": SYSTEM}, {"role": "user", "text": "Explain in six sentences how a picture is made.\n\n" + GRAPH + text_of(3000)}]
    whole = rig.step(talk, new_tokens=150, tools=[])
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
        rest = rig.step(talk, new_tokens=150, tools=[], so_far=so_far)
        text, wanted = rest["message"]["text"], whole["message"]["text"]
        same = next((n for n, (x, y) in enumerate(zip(text, wanted, strict=False)) if x != y), len(wanted)) if text != wanted else None
        # Read afresh, the numbers are rounded otherwise: then the rest may be worded differently, but it has to go on from what was sent.
        check(so_far["answer"] + rig.said("answer") == text and (same is None or rest["tokens"]["read"] > 0),
              f"stopped after {1000 * stopped:.0f} ms, the model {name} ({tier}, {on_card:.0f} MB on the card): the rest came after {rest['seconds']['first']:.1f} s, "
              f"{rest['tokens']['read']} tokens read again, " + ("the same text" if same is None else f"the same text up to {same} characters, {len(so_far['answer'])} were there before:"
                                                                 f"\n       {wanted[max(0, same - 60):same + 60]!r}\n       {text[max(0, same - 60):same + 60]!r}"))
    for count in (5, 12, 26, 33, 41, 55):  # stopped after so many pieces of text, and nothing is remembered: a new worker
        pieces = []

        def cut(_message, pieces=pieces, count=count) -> None:
            pieces.append(1)
            if len(pieces) == count:
                rig.cancel.set()

        rig.on_text = cut
        try:
            rig.step(talk, new_tokens=150, tools=[])
        except g.Cancelled:
            pass
        rig.on_text = None
        so_far = {"answer": rig.said("answer")}
        SESSION.release()
        rest = rig.step(talk, new_tokens=150, tools=[], so_far=so_far)
        text, wanted = rest["message"]["text"], whole["message"]["text"]
        same = next((n for n, (x, y) in enumerate(zip(text, wanted, strict=False)) if x != y), min(len(text), len(wanted)))
        check(so_far["answer"] + rig.said("answer") == text, f"nothing remembered, {len(so_far['answer'])} characters written: it goes on after them, and the text is that "
              f"without a stop for {same} of {len(wanted)} characters" + ("" if text == wanted else f":\n       {wanted[max(0, same - 50):same + 50]!r}\n       {text[max(0, same - 50):same + 50]!r}"))
    rig.models.yield_card(0)
    gc.collect()
    torch.cuda.empty_cache()
    rig.step(talk[:1] + [{"role": "user", "text": "Hi"}], new_tokens=5)
    before = torch.cuda.memory_allocated()
    for n in range(50):
        talk = [*(talk if n % 10 else talk[:1]), {"role": "user", "text": f"Question {n}. {text_of(60 * (n % 7))}"}]
        talk.append(rig.step(talk, new_tokens=12, tools=[])["message"])
    after = torch.cuda.memory_allocated()
    check(after == before, f"{rig.file.name}: {before / 1e6:.1f} MB on the card before 50 steps, {after / 1e6:.1f} MB after; conversation {SESSION.size() / 1e6:.0f} MB in RAM")


def stops(rig: Rig) -> None:
    talk = [{"role": "system", "text": SYSTEM}, {"role": "user", "text": text_of(12_000)}]

    def stopped(after: float, activity: str) -> tuple[float, str] | None:
        """Stop `after` seconds after the first sign of `activity`: how long the step took to end, and what it was doing."""
        asked: list[float] = []

        def ask() -> None:
            asked.append(time.monotonic())
            rig.cancel.set()

        timers = []

        def seen(message) -> None:
            kind = message.activity if isinstance(message, p.Progress) else "write" if isinstance(message, p.TextChunk) else ""
            if kind == activity and not timers:
                timers.append(threading.Timer(after, ask))
                timers[0].start()

        rig.watch = seen
        try:
            rig.step(talk, new_tokens=400, tools=[])
            return None
        except g.Cancelled:
            return time.monotonic() - asked[0], next((m.activity for m in reversed(rig.sent) if isinstance(m, p.Progress)), "")
        finally:
            rig.watch = None
            for timer in timers:
                timer.cancel()

    def least() -> None:
        rig.models.unload_all()
        SESSION.release()

    def in_ram() -> None:
        rig.models.yield_card(0)

    worst = 0.0
    for name, before, activity, moments in (("loading", least, "load", (0.1, 1.0, 2.5)), ("going to the card", in_ram, "place", (0.0, 0.2, 0.6, 1.0)),
                                            ("reading", SESSION.release, "read", (0.0, 0.3, 0.8, 1.7, 3.1)), ("writing", lambda: None, "write", (0.0, 0.1, 0.5))):
        if activity == "place":
            rig.step(talk, new_tokens=1, tools=[])
        took = []
        for after in moments:
            before()
            if (one := stopped(after, activity)) is not None:
                took.append(one[0])
        print(f"     stopped while {name}: {', '.join(f'{1000 * t:.0f}' for t in took) or 'too late'} ms", flush=True)
        worst = max([worst, *took])
    out = rig.step(talk, new_tokens=20, tools=[])
    check(out["stop"] in ("length", "end"), "the next step works")
    check(worst < 1, f"{rig.file.name}: every stop within {1000 * worst:.0f} ms")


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
        talk = [{"role": "system", "text": SYSTEM}, {"role": "user", "text": text_of(tokens)}]
        try:
            out = rig.step(talk, new_tokens=40, tools=[])
        except steps.ModelOutOfMemory as err:
            gc.collect()
            left = torch.cuda.memory_allocated() - rig.models._gpu_used()
            check(left < 50e6 and not SESSION.size(), f"{tokens} tokens: {str(err).splitlines()[0]!r}; {max(0, left) / 1e6:.0f} MB left beside the model, no conversation kept")
            again = rig.step([{"role": "user", "text": "Hello"}], new_tokens=5, tools=[])
            check(again["tokens"]["written"] > 0, "the next step works")
            continue
        finally:
            logging.getLogger("graft.node").removeHandler(handler)
        t, s = out["tokens"], out["seconds"]
        free, total = torch.cuda.mem_get_info()
        print(f"     other programs hold {(total - free - torch.cuda.memory_reserved()) / 1e9:.1f} of {total / 1e9:.1f} GB", flush=True)
        if out["stop"] == "context":
            print(f"     {t['prompt']} tokens: they do not fit the {out['context']} there is room for; nothing read", flush=True)
            continue
        check(not any("out of memory" in w for w in warned),
              f"{t['prompt']} tokens: context {out['context']}, {'streamed' if out['streamed'] else 'whole'}, at most {torch.cuda.max_memory_allocated() / 1e9:.2f} GB of tensors and "
              f"{torch.cuda.max_memory_reserved() / 1e9:.2f} GB held; read {t['read'] / max(s['read'], 1e-3):.0f} per s, wrote {t['written'] / max(s['write'], 1e-3):.1f} per s")


QUESTIONS = ["What does a VAE do in a picture workflow? Two sentences.", "Write a prompt for a photo of a red fox in the snow at dawn.", "Was ist ein Seed, in einem Satz?",
             "Give three ways to make a picture sharper.", "Why does a larger picture need more memory?", "What is 12 * 14?", "Explain LoRA strength in one sentence.",
             "Rewrite as a short prompt: a cosy cabin, snowy forest, warm light in the windows, night, wide shot.", "List the nodes a text-to-image workflow needs.",
             "Is 20 steps enough for a sampler? Answer briefly."]


def answers(rig: Rig) -> None:
    for n, question in enumerate(QUESTIONS):
        out = rig.step([{"role": "system", "text": SYSTEM}, {"role": "user", "text": question}], new_tokens=200, tools=[], thinking=200 * (n % 2),
                       sampling={"temperature": 0})
        print(f"     > {question}\n{out['message']['text']}\n     ({out['stop']}, {out['tokens']['written']} tokens, {out['tokens']['thinking']} of them thinking)\n", flush=True)
        check(out["stop"] == "end" and bool(out["message"]["text"].strip()), f"question {n + 1}: answered")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=["memory", "same", "moves", "stops", "talk", "full", "answers"])
    parser.add_argument("file", type=Path)
    parser.add_argument("--mmproj", type=Path)
    parser.add_argument("--budget", type=float)
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    print(f"== {args.section}: {args.file.name}" + (f", a card of {args.budget:g} GB" if args.budget else ""), flush=True)
    addresses: list[str] = []
    sys.addaudithook(lambda event, a: addresses.append(f"{event} {a[1:]}") if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto") else None)
    globals()[args.section](Rig(args.file, args.mmproj, args.budget))
    check(not addresses, f"no connection was opened {addresses[:3] or ''}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
