"""CPU checks for the MMAudio pack, no real weights needed.

    python -m graft_mmaudio_dev.check

Sequence lengths of both modes, the tokenizer, frame preparation, tiny random flow transformers (both layouts) through detect, build and a
seeded Euler sample, both vocoders and audio VAEs at their real size with random weights, the companion-file search, the weights-only
reader refusing a pickled object, and the MMAudio node itself over tiny files through the worker's own node host.
With --net FILE: dry load of a real flow transformer's tensor shapes (layout detected, no missing or unexpected keys)."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import graft as g
import torch

from graft_mmaudio import load, pipeline as pl, vocoder
from graft_mmaudio.clip.model import Clip, ClipConfig
from graft_mmaudio.clip.tokenizer import SimpleTokenizer
from graft_mmaudio.net import sequence_config as sc
from graft_mmaudio.net.networks import MMAudio
from graft_mmaudio.synchformer.synchformer import Synchformer
from graft_mmaudio.vae.vae import get_my_vae

TINY_CLIP = ClipConfig(embed_dim=32, image_size=378, patch_size=14, vision_width=80, vision_layers=1, vision_heads=1, vision_mlp=96,
                       context_length=77, vocab_size=49408, text_width=64, text_heads=1, text_layers=1)


def check(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        raise SystemExit(1)


def tiny_net(mode: str, v2: bool, seed: int = 0) -> MMAudio:
    torch.manual_seed(seed)
    seq = sc.CONFIG_16K if mode == "16k" else sc.CONFIG_44K
    net = MMAudio(latent_dim=20 if mode == "16k" else 40, clip_dim=TINY_CLIP.embed_dim, sync_dim=768, text_dim=TINY_CLIP.text_width,
                  hidden_dim=128, depth=3, fused_depth=2, num_heads=2, latent_seq_len=seq.latent_seq_len, clip_seq_len=seq.clip_seq_len,
                  sync_seq_len=seq.sync_seq_len, v2=v2)
    for p in net.parameters():  # the released files keep these at trained values; random ones keep the maths finite
        p.data.normal_(0, 0.05) if p.dim() > 1 else None
    net.latent_mean.data.zero_()
    net.latent_std.data.fill_(1.0)
    return net.eval()


def save(sd: dict[str, torch.Tensor], path: Path) -> None:
    from safetensors.torch import save_file

    save_file({k: v.detach().contiguous() for k, v in sd.items()}, str(path))


def frames(n: int, h: int = 48, w: int = 64) -> torch.Tensor:
    g_ = torch.Generator().manual_seed(1)
    return torch.rand(n, h, w, 3, generator=g_)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", help="a real flow transformer file to dry load")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="mmaudio-check-"))
    try:
        run(tmp)
        if args.net:
            real(Path(args.net))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run(tmp: Path) -> None:
    # sequence lengths (the reference's own asserts)
    check((sc.CONFIG_16K.latent_seq_len, sc.CONFIG_16K.clip_seq_len, sc.CONFIG_16K.sync_seq_len) == (250, 64, 192), "16 kHz sequence lengths")
    check((sc.CONFIG_44K.latent_seq_len, sc.CONFIG_44K.clip_seq_len, sc.CONFIG_44K.sync_seq_len) == (345, 64, 192), "44.1 kHz sequence lengths")
    s2 = pl.sequence(sc.CONFIG_16K, 2.0)
    check((s2.latent_seq_len, s2.clip_seq_len, s2.sync_seq_len) == (63, 16, 40), "2 s sequence lengths (63, 16, 40)")

    # tokenizer
    tok = SimpleTokenizer()
    t = tok("a dog barking")
    check(tuple(t.shape) == (1, 77) and int(t[0, 0]) == 49406 and 49407 in t[0].tolist() and torch.equal(t, tok("a dog barking")), "tokenizer: SOT, EOT, 77 long, repeatable")

    # frame preparation: shapes, time selection, squash vs crop
    clip_seq = pl.sequence(sc.CONFIG_16K, 2.5)
    fr = frames(10)  # 10 frames at 4 fps = 2.5 s
    cx, sx = pl.clip_input(fr, 4.0, clip_seq), pl.sync_input(fr, 4.0, clip_seq)
    check(tuple(cx.shape) == (20, 3, 384, 384) and tuple(sx.shape) == (62, 3, 224, 224), "frame preparation shapes (20 CLIP frames, 62 sync frames)")
    check(float(sx.min()) >= -1.0 and float(sx.max()) <= 1.0 and bool(torch.isfinite(cx).all()), "frame values in range")
    # the reference's Resize(224) and CenterCrop(224): long side int(224 * long / short), crop offset rounded half to even
    check(pl.sync_size(352, 640) == (224, 407) and pl.sync_crop(224, 407) == (0, 92), "640 x 352: resized to 407 x 224, cropped from column 92")
    check(pl.sync_size(640, 352) == (407, 224) and pl.sync_crop(407, 224) == (92, 0), "352 x 640 (portrait): cropped from row 92")
    check(pl.sync_size(1080, 1920) == (224, 398) and pl.sync_crop(224, 398) == (0, 87) and pl.sync_size(500, 500) == (224, 224), "1920 x 1080 and square sizes")
    # 8-bit frames as the reference reads them: resized pixels stay on the 1/255 grid
    g8 = (sx * 0.5 + 0.5) * 255.0
    check(float((g8 - g8.round()).abs().max()) < 1e-3 and tuple(pl.sync_input(frames(10, 352, 640), 4.0, clip_seq).shape) == (62, 3, 224, 224),
          "Synchformer frames are resized as 8-bit pictures")
    # the reference's read_frames: for each output time the first source frame at or after it
    check(pl.pick_frames(torch.arange(10.0).view(10, 1, 1, 1), 4.0, 8.0, 6).flatten().tolist() == [0, 1, 1, 2, 2, 3], "frames picked by time (8 per second from 4 fps)")
    def read_frames(n: int, fps: float, rate: float) -> list[int]:
        """The reference's loop (mmaudio/data/av_utils.py read_frames) over frames at j / fps s: the next time grows by 1 / rate."""
        out, nxt = [], 0.0
        for j in range(n):
            while j / fps >= nxt:
                out.append(j)
                nxt += 1 / rate
        return out

    ref25 = read_frames(121, 24.0, 25.0)
    p25 = pl.pick_indices(121, 24.0, 25.0, 126)
    check(p25[: len(ref25)] == ref25 and p25[24:26] == [24, 25] and p25[-1] == 120,
          "25 per second from a 24 fps clip: as the reference reads it (at 1 s its summed time lands past frame 24, so frame 25)")
    check(pl.pick_indices(8, 1.0, 25.0, 30) == read_frames(8, 1.0, 25.0)[:30] and pl.pick_indices(8, 1.0, 8.0, 64) == read_frames(8, 1.0, 8.0)[:57] + [7] * 7,
          "stills at 1 fps: the frames the reference takes, and the last still past the end")

    # tiny flow transformers: both layouts through detect, build, load and a seeded sample
    for mode, v2 in (("16k", False), ("44k", True)):
        net = tiny_net(mode, v2)
        sd = {k: v for k, v in net.state_dict().items() if k not in ("t_embed.freqs",)}
        var = load.detect({k: tuple(v.shape) for k, v in sd.items()})
        check(var.mode == mode and var.v2 == v2 and var.depth == 3 and var.fused_depth == 2 and var.hidden_dim == 128,
              f"detect {mode} v2={v2}: {var.name}")
        path = tmp / f"net-{mode}.safetensors"
        save(sd, path)
        rebuilt = load.build_net(load.detect({k: tuple(v.shape) for k, v in load.read_state(path).items()}), load.read_state(path))
        check(all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), rebuilt.state_dict().values())), f"build_net {mode} reloads the saved tensors")

    clip = Clip(TINY_CLIP).eval()
    for p in clip.parameters():
        p.data.normal_(0, 0.05)
    sync = Synchformer().eval()
    seq = pl.sequence(sc.CONFIG_16K, 1.0)
    f1 = frames(25)
    ce = pl.encode_clip(clip, pl.clip_input(f1, 25.0, seq))
    se = pl.encode_sync(sync, pl.sync_input(f1, 25.0, seq), seq)
    te = pl.encode_text(clip, tok, "rain on a window")
    check(tuple(ce.shape) == (1, 8, 32) and tuple(se.shape) == (1, seq.sync_seq_len, 768) and tuple(te.shape) == (1, 77, 64), f"encoders: clip {tuple(ce.shape)}, sync {tuple(se.shape)}, text {tuple(te.shape)}")
    check(abs(float(ce.norm(dim=-1).mean()) - 1.0) < 1e-4, "clip embeddings are unit length")

    net = tiny_net("16k", False)
    net.update_seq_lengths(seq.latent_seq_len, seq.clip_seq_len, seq.sync_seq_len)
    cond = net.preprocess_conditions(ce, se, te)
    empty = net.get_empty_conditions(1)
    run_ = lambda seed, cfg=4.5: pl.sample(net, cond, empty, seed=seed, steps=3, cfg=cfg, dtype=torch.float32, device=torch.device("cpu"))
    a, b, c = run_(1), run_(1), run_(2)
    check(tuple(a.shape) == (1, seq.latent_seq_len, 20) and bool(torch.isfinite(a).all()), f"sample shape {tuple(a.shape)}, finite")
    check(torch.equal(a, b) and not torch.equal(a, c), "same seed gives the same latent, another seed another")
    check(not torch.allclose(run_(1, 1.0), run_(1, 6.0)), "guidance strength changes the result")

    # vocoders and audio VAEs at real size with random weights
    for mode, mel, rate in (("16k", 80, 16000), ("44k", 128, 44100)):
        voc = vocoder.build(mode)
        state = voc.state_dict()  # carries the weight-norm parameters
        voc = vocoder.load(mode, state)
        vae = get_my_vae(mode).eval()
        sd = vae.state_dict()
        vae2 = get_my_vae(mode).eval()
        vae2.load_state_dict(sd)
        vae2.remove_weight_norm()
        lat = torch.randn(1, 8, 20 if mode == "16k" else 40)
        wave = pl.decode(vae2, voc, lat, 4000)
        check(tuple(wave.shape) == (1, 4000) and bool(torch.isfinite(wave).all()) and float(wave.abs().max()) <= 1.0, f"{mode} audio VAE + vocoder decode to {tuple(wave.shape)} samples at {rate} Hz")
        del voc, vae, vae2

    # companions
    folder = tmp / "models"
    folder.mkdir()
    netfile = folder / "net.safetensors"
    save(tiny_net("16k", False).state_dict(), netfile)
    try:
        load.find_companions(netfile, "16k")
        check(False, "missing companions refused")
    except g.UserError as e:
        check("vae" in str(e) and "clip" in str(e), "missing companion files are named")
    bad = tmp / "bad.pt"
    torch.save({"x": Clip}, bad)
    try:
        load.read_state(bad)
        check(False, "pickled object refused")
    except g.UserError:
        check(True, "a checkpoint with a pickled class is refused (weights-only load)")

    node_check(tmp, folder, netfile)


def node_check(tmp: Path, folder: Path, netfile: Path) -> None:
    """The node over tiny files, through the worker's node host (manifest check, input decoding, model manager)."""
    from graft_core_dev.tools.node_harness import NodeHost
    from graft_worker import _protocol as proto

    clip = Clip(TINY_CLIP)
    for p in clip.parameters():
        p.data.normal_(0, 0.05)
    save({k: v for k, v in clip.state_dict().items()}, folder / "open_clip_model.safetensors")
    save({k: v.half() for k, v in Synchformer().state_dict().items()}, folder / "synchformer.safetensors")
    save({k: v.half() for k, v in get_my_vae("16k").state_dict().items()}, folder / "v1-16.safetensors")
    save({k: v.half() for k, v in vocoder.build("16k").state_dict().items()}, folder / "best_netG.safetensors")
    root = Path(__file__).resolve().parents[2]
    host = NodeHost(root)
    clip_frames = frames(25)
    video = g.VideoValue(frames=clip_frames, fps=25.0)
    ref = proto.ValueDesc(ty="ModelFile<mmaudio>", repr=proto.ValueReprInline(value={"path": str(netfile), "name": netfile.name, "kind": "mmaudio"}))
    base = {"video": (video, "Video"), "model": ref, "prompt": "rain", "negative_prompt": "", "duration": 0.0,
            "steps": 2, "cfg": 4.5, "seed": 3, "precision": "fp32"}
    out = host.run("MMAudio", base)
    v, a = out.outputs["video"], out.outputs["audio"]
    check(a.sample_rate == 16000 and tuple(a.waveform.shape) == (1, 1, 16000), f"node: 1 s of mono audio at 16 kHz {tuple(a.waveform.shape)}")
    check(v.audio is not None and v.frames.shape == clip_frames.shape and v.audio.waveform.shape[-1] == 16000, "node: the video keeps its frames and carries the audio")
    again = host.run("MMAudio", base)
    check(torch.equal(again.outputs["audio"].waveform, a.waveform), "node: same seed, same audio")
    try:
        host.run("MMAudio", {**base, "video": (g.VideoValue(frames=frames(5), fps=25.0), "Video")})
        check(False, "a clip under 1 s refused")
    except Exception as e:  # the host re-raises the node's UserError
        check("at least" in str(e), "a clip under 1 s is refused with a message")


def real(path: Path) -> None:
    sd = load.read_state(path)
    var = load.detect({k: tuple(v.shape) for k, v in sd.items()})
    net = load.build_net(var, sd)
    check(True, f"real flow transformer {path.name}: {var.name}, {sum(p.numel() for p in net.parameters()) / 1e6:.0f} M parameters, loaded strictly")


if __name__ == "__main__":
    main()
    sys.exit(0)
