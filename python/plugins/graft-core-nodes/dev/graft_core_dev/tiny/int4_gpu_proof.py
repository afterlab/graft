"""GPU proof of language models in kernel form (`components.quant.kernels`), run under the GPU lock:
`python -m graft_core_dev.tiny.int4_gpu_proof --text FILE MODEL.gguf [...] [W4A8.safetensors ...]`.

Always: our tiles are the ones torch packs on this card, and its kernel gives what the unpacked weight gives.
For a GGUF model (a Qwen LLM): the load, every layer on the inputs the text gives it against the file's weights in float32, the next
token at 1,000 places of the text and five whole answers against the same file decoded to bf16 call by call (what a node runs),
then speeds and memory. `--quick` leaves the comparison with the file out.
For a w4a8 safetensors file: the load, and every layer decoded on the card against the one decoded on the processor, bit for bit.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from graft_core.components.quant import QuantLinear
from graft_core.components.quant.formats.int4 import Int4Weight, pack
from graft_core.components.quant.formats.wxa8 import WxA8Weight
from graft_core.components.quant.spec import QuantSpec
from graft_core.loading.gguf import dequantize
from graft_core.text import generate
from graft_core.text.gguf import read_quant_state

CARD = torch.device("cuda")
READ, WRITE = 700, 300  # places of the text read in one piece, then token by token
QUESTIONS = ("Explain in five sentences how a denoising diffusion sampler turns noise into a picture.",
             "Write a JSON object with the keys name, steps, cfg and seed for a portrait workflow, then say why each value fits.",
             "Schreibe eine kurze Geschichte von einem Fuchs im Schnee, hoechstens acht Saetze.",
             "What is 17 * 23? Show the steps.", "List six differences between a LoRA and a full checkpoint.")
failed = 0


def check(ok: bool, text: str) -> None:
    global failed
    failed += not ok
    print(("ok   " if ok else "FAIL ") + text, flush=True)


def now() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def kernel_section() -> None:
    gen = torch.Generator(CARD).manual_seed(0)
    for n, k, bits, group in ((104, 512, 4, 32), (4096, 4096, 4, 32), (4096, 4096, 8, 128)):
        wide = k * bits // 4
        codes = torch.randint(0, 16, (n, wide), device=CARD, dtype=torch.uint8, generator=gen)
        ours = pack(codes)
        check(torch.equal(ours, torch._convert_weight_to_int4pack((codes[:, ::2] << 4) | codes[:, 1::2], 2)), f"[{n}, {k}] {bits} bits: the tiles torch packs")
        scale = (torch.rand(wide // group // (bits // 4), n, device=CARD, generator=gen) * 0.01 + 1e-3).bfloat16()
        if bits == 4:
            q = torch.stack((scale, scale * 0.3), -1)
        else:
            q = torch.stack((torch.cat((16 * scale, scale)), torch.cat((0 * scale, 8 * scale))), -1)
        w = Int4Weight(QuantSpec("int4" if bits == 4 else "int4x2", group_size=group, bits=bits), (n, k), {"weight": ours, "qparams": q})
        x = torch.randn(3, k, device=CARD, dtype=torch.bfloat16, generator=gen)
        want = x.float() @ w.dense(torch.float32).T
        error = float((w.matmul(x).float() - want).norm() / want.norm())
        check(error < 0.004, f"[{n}, {k}] {bits} bits: the kernel against the unpacked weight, {100 * error:.2f} %")


def w4a8_section(path: Path) -> None:
    started = now()
    llm = generate.load_llm(path)
    took = now() - started
    check(took <= 10, f"{path.name}: loaded in {took:.1f} s")
    del llm
    free()
    same = layers = 0
    for value in read_quant_state(path).values():
        if isinstance(value, WxA8Weight):
            a, b = value.decode_int8(), value.decode_int8(work=CARD)
            layers += 1
            same += all(torch.equal(x, y) for x, y in zip(a.buffers(), b.buffers(), strict=True))
    check(layers > 0 and same == layers, f"{path.name}: {same} of {layers} layers the same to the last bit from the card and from the processor")


def layers_section(path: Path, llm: generate.LLM, ids: list[int]) -> None:
    seen: dict[str, torch.Tensor] = {}
    hooks = [m.register_forward_pre_hook(lambda _m, a, n=n: seen.__setitem__(n, a[0].reshape(-1, a[0].shape[-1])[-32:].clone()))
             for n, m in llm.named_modules() if isinstance(m, QuantLinear)]
    llm.step(torch.tensor([ids[:600]]), None)
    for h in hooks:
        h.remove()
    state = read_quant_state(path)
    errors = defaultdict(list)
    for name, m in llm.named_modules():
        if not isinstance(m, QuantLinear):
            continue
        key = f"{llm.info.prefix}{name.removeprefix('model.')}.weight" if name.startswith("model.") else f"{name}.weight"
        stored = state.get(key, state.get(f"{llm.info.prefix}embed_tokens.weight"))
        x, limit = seen[name], 16384  # rows compared at a time: an output layer has a quarter of a million
        diff = bf16 = total = 0.0
        y = m(x).float()
        for lo in range(0, m.out_features, limit):
            part = dequantize(type(stored)(stored.as_tensor()[lo:lo + limit], quant_type=stored.quant_type).to(CARD), torch.float32) \
                if hasattr(stored, "quant_type") else stored[lo:lo + limit].to(CARD).float()
            want = x.float() @ part.T
            diff += float((y[:, lo:lo + limit] - want).square().sum())
            bf16 += float((F.linear(x, part.bfloat16()).float() - want).square().sum())
            total += float(want.square().sum())
        errors[m.spec.fmt].append((math.sqrt(diff / total), math.sqrt(bf16 / total), name))
    for fmt, found in errors.items():
        worst = max(found)
        middle = [100 * sorted(v)[len(found) // 2] for v in ([e[0] for e in found], [e[1] for e in found])]
        check(worst[0] < 0.01, f"{path.name}: {len(found)} {fmt} layers on real inputs, off by {middle[0]:.2f} % (median; unpacked to bf16 {middle[1]:.2f} %), "
              f"at most {', '.join(f'{100 * e[0]:.2f} % ({e[2]})' for e in sorted(found, reverse=True)[:3])}")


@torch.inference_mode()
def run_text(llm: generate.LLM, ids: list[int], answers: bool) -> dict:
    llm.cache_len = READ + WRITE + 1
    cache = llm.new_cache()
    hidden = llm.model(input_ids=torch.tensor([ids[:READ]], device=CARD), cache=cache, use_cache=True).last_hidden_state
    logits = [llm.lm_head(hidden[:, i:i + 64]).float()[0].cpu() for i in range(0, READ, 64)]
    for i in range(READ, READ + WRITE):
        logits.append(llm.step(torch.tensor([[ids[i]]]), cache).cpu())
    logits = torch.cat(logits)
    loss = F.cross_entropy(logits, torch.tensor(ids[1:READ + WRITE + 1]))
    two = logits.topk(2).values
    del cache
    said = [generate.generate_ids(llm, generate.chat_ids(llm, q, enable_thinking=False), {"greedy": True, "max_new_tokens": 160}) for q in QUESTIONS] \
        if answers else []
    return {"top": logits.argmax(-1), "gap": two[:, 0] - two[:, 1], "loss": float(loss), "said": said}


def compare_section(path: Path, ids: list[int], got: dict) -> None:
    llm = generate.load_llm(path).to(CARD)
    want = run_text(llm, ids, answers=False)
    same = got["top"] == want["top"]
    one, single = float(same[:READ].float().mean()), float(same[READ:].float().mean())
    check(min(one, single) >= 0.95, f"{path.name}: the same next token as the file in bf16 at {100 * one:.1f} % of {READ} places read at once, "
          f"{100 * single:.1f} % of {WRITE} read one by one; loss {got['loss']:.4f} against {want['loss']:.4f}; where they differ the file's first choice leads by "
          f"{float(want['gap'][~same].median()) if bool((~same).any()) else 0:.2f} (median)")
    for q, said in zip(QUESTIONS, got["said"], strict=True):  # the file's own choice after every word of our answer
        prompt = generate.chat_ids(llm, q, enable_thinking=False)
        if llm.chat_template is None and got["template"]:
            llm.chat_template = got["template"]
            prompt = generate.chat_ids(llm, q, enable_thinking=False)
        with torch.inference_mode():
            hidden = llm.model(input_ids=torch.tensor([prompt + said], device=CARD), use_cache=False).last_hidden_state[0, len(prompt) - 1:-1]
            first = torch.cat([llm.lm_head(h).argmax(-1) for h in hidden.split(64)]).cpu()
        hits = float((first == torch.tensor(said)).float().mean())
        check(hits >= 0.95, f"{path.name}: {100 * hits:.1f} % of the {len(said)} tokens of the answer to {q[:40]!r} are the file's own first choice")


@torch.inference_mode()
def speed_section(path: Path, llm: generate.LLM, ids: list[int]) -> None:
    ids = ids * (32768 // len(ids) + 1)

    def read(n: int, part: int, context: int):
        llm.cache_len = context
        cache = llm.new_cache()
        torch.cuda.reset_peak_memory_stats()
        started = now()
        for i in range(0, n, part):
            logits = llm.step(torch.tensor([ids[i:min(n, i + part)]]), cache)
        return now() - started, cache, logits

    read(256, 256, 300)
    for n, part in ((4000, 4000), (4000, 2048), (4000, 1024)):
        took = read(n, part, n + 1)[0]
        print(f"     reads {n} tokens in parts of {part}: {n / took:.0f} per s, {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    prompt = generate.chat_ids(llm, "Write a long story about a lighthouse keeper.", enable_thinking=False)
    for settings in ({"greedy": True, "max_new_tokens": 100}, {"greedy": True, "max_new_tokens": 600}, {"temperature": 0.7, "max_new_tokens": 100}):
        started = now()
        n = len(generate.generate_ids(llm, prompt, {**settings, "eos": (-1,)}))
        print(f"     writes {settings}: {n / (now() - started):.1f} per s", flush=True)
    for context in (16384, 32768):
        free()
        try:
            took, cache, logits = read(context - 64, 1024, context)
            started = now()
            for _ in range(50):
                logits = llm.step(logits.argmax(-1)[None], cache)
            print(f"     context {context}: read in {took:.1f} s, {torch.cuda.memory_allocated() / 1e9:.2f} GB held, "
                  f"{torch.cuda.max_memory_reserved() / 1e9:.2f} GB at most, {50 / (now() - started):.1f} per s at its end", flush=True)
            del cache, logits
        except torch.OutOfMemoryError:
            print(f"     context {context}: does not fit")


def gguf_section(path: Path, text: str, quick: bool) -> None:
    free()
    started = now()
    llm = generate.load_llm(path, kernels=True)
    print(f"     {path.name}: loaded in {now() - started:.1f} s, {torch.cuda.max_memory_reserved() / 1e9:.2f} GB of the card used for it, "
          f"{sum(t.numel() * t.element_size() for t in [*llm.parameters(), *llm.buffers()]) / 1e9:.2f} GB in RAM", flush=True)
    marks = [now()]
    for device in (CARD, "cpu", CARD):
        llm.to(device)
        marks.append(now())
    print(f"     to the card {marks[1] - marks[0]:.2f} s, to RAM {marks[2] - marks[1]:.2f} s, back {marks[3] - marks[2]:.2f} s; "
          f"{torch.cuda.memory_allocated() / 1e9:.2f} GB on the card", flush=True)
    ids = llm.tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= READ + WRITE:
        raise SystemExit(f"the text has {len(ids)} tokens, {READ + WRITE + 1} are needed")
    speed_section(path, llm, ids)
    free()
    if not quick:
        with torch.inference_mode():
            layers_section(path, llm, ids)
        got = {**run_text(llm, ids, answers=True), "template": llm.chat_template}
        for q, said in zip(QUESTIONS, got["said"], strict=True):
            print(f"     > {q}\n{llm.tokenizer.decode(said)}\n", flush=True)
        del llm
        free()
        compare_section(path, ids, got)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    kernel_section()
    for path in args.files:
        if path.suffix == ".gguf":
            gguf_section(path, args.text.read_text(encoding="utf-8"), args.quick)
        else:
            w4a8_section(path)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
