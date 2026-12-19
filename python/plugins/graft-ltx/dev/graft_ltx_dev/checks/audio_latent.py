"""The layout of the LTX-2.5 audio latent on both sides of Join audio-video latent, against diffusers' `LTX2Pipeline`.

The reference keeps the autoencoder's `[B, 8, T, 16]`, packs it to tokens `[B, T, 128]` (`_pack_audio_latents`: channels, then
mel bins) and normalises the 128 features of a token. Graft's audio part is the same values as `[B, 128, T]`. Checked with
the family's "sound" chain (a WAV through the tiny audio VAE, joined, kept at denoise 0, sampled, split, decoded):

- what VAE encode audio returns is the reference's packed and normalised latent;
- the transformer receives exactly those tokens on the first step;
- VAE decode audio of `[B, 128, T]` is the decoder and vocoder run on the reference's unpacked latent;
- the autoencoder's own `[B, 8, T, 16]` decodes to the same sound, and any other shape is refused by name;
- the same chain in a worker process, with the packs the app loads together: the latent keeps its shape through the join
  and the split, and the sound saved after sampling is the sound saved before it.
"""

from __future__ import annotations

import json

import torch

WAV = 2 / 32768  # two steps of a 16-bit file


def _worker(family, ctx, want: tuple[int, ...], wave: torch.Tensor) -> list[str]:
    """The sound chain in a worker process, saving the sound before the join and after the sampler; `wave` is the same sound
    made in this process."""
    import wave as wavefile

    from graft_core_dev.tiny import chain

    packs = ctx["plugin"].parent
    save = [{"id": f"save{n}", "node": "SaveAudioClip", "inputs": {"audio": {"$from": f"snd{n}.audio"}, "filename_prefix": f"sound{n}", "format": "wav"}}
            for n in (1, 2)]
    status, out = chain.run_protocol(ctx["plugin"], [*family.chains(ctx["files"])["sound"], *save],
                                     more=(packs / "graft-core-nodes", packs / "graft-media"))
    if status:
        return [f"the sound chain in a worker process: exit {status}, see {out / 'transcript.txt'}"]
    problems = []
    for step, port in (("aenc", "latent"), ("split", "audio")):
        meta = json.loads((out / f"{step}.result.json").read_text(encoding="utf-8"))[port]["meta"]
        got = (meta["batch"], meta["channels"], meta["length"])
        if got != tuple(want):
            problems.append(f"worker process: {step}.{port} is {got}, expected {tuple(want)}")
    for n in (1, 2):
        with wavefile.open(str(next((out / "files").rglob(f"sound{n}*.wav")))) as f:  # 16-bit
            pcm = torch.frombuffer(bytearray(f.readframes(f.getnframes())), dtype=torch.int16).view(-1, f.getnchannels())
        got = pcm.T.float() / 32768
        if got.shape != wave.shape[1:]:
            problems.append(f"worker process: sound {n} is {tuple(got.shape)}, expected {tuple(wave.shape[1:])}")
        elif float((got - wave[0].clamp(-1, 1)).abs().max()) > WAV:
            problems.append(f"worker process: sound {n} differs from the encoded sound by {float((got - wave[0]).abs().max()):.3g}")
    return problems


def run(family, ctx) -> list[str]:
    if family.NAME != "ltx2":
        return []
    import graft as g
    from diffusers import LTX2VideoTransformer3DModel
    from diffusers.pipelines.ltx2.pipeline_ltx2 import LTX2Pipeline as Ref
    from graft_core_dev.tiny import chain

    from graft_ltx.audio import mel, model as avae, vocoder

    problems = []
    if "sound" not in ctx["runs"]:
        return ["the sound chain did not run"]
    out = ctx["runs"]["sound"].outputs
    latent, wav = out["aenc.latent"].value.samples, out["wav.audio"].value
    module = avae.load({"path": str(ctx["files"]["avae"]), "name": "tiny"})
    mean, std = module.latents_mean, module.latents_std

    with torch.no_grad():
        from graft_core.toolkit.audio import resample_sinc as resample

        raw = module.audio_vae.encoder(mel.log_mel(resample(wav.waveform.float(), wav.sample_rate, 16000)))  # [1, 8, T, 16]
        want = Ref._normalize_audio_latents(Ref._pack_audio_latents(raw), mean, std)  # [1, T, 128]
        if tuple(latent.shape) != (1, 128, raw.shape[2]):
            return [f"the encoded audio is {tuple(latent.shape)}, expected (1, 128, {raw.shape[2]})"]
        err = float((latent.transpose(1, 2) - want).abs().max())
        if err > 1e-5:
            problems.append(f"encoded audio differs from the reference's packed latent by {err:.3g}")

        unpacked = Ref._unpack_audio_latents(Ref._denormalize_audio_latents(latent.transpose(1, 2), mean, std), raw.shape[2], 16)
        ref_wave = vocoder.run(module.vocoder, module.resampler, module.audio_vae.decoder(unpacked))
        err = float((out["snd2.audio"].value.waveform - ref_wave).abs().max())
        if err > 1e-5 or float(ref_wave.abs().max()) < 1e-4:
            problems.append(f"decoded audio differs from the reference's unpacking by {err:.3g} (peak {float(ref_wave.abs().max()):.3g})")
        own = latent.reshape(1, 8, 16, -1).transpose(2, 3)
        if not torch.equal(avae.decode(module, own), avae.decode(module, latent)):
            problems.append("the autoencoder's [B, 8, T, 16] layout decodes to another sound")
        try:
            avae.decode(module, latent.transpose(1, 2))
        except g.UserError:
            pass
        else:
            problems.append("a [B, T, 128] latent was decoded without a word")
    problems += _worker(family, ctx, tuple(latent.shape), ref_wave)

    seen: list[torch.Tensor] = []
    forward = LTX2VideoTransformer3DModel.forward

    def spy(self, *args, **kw):
        seen.append(kw["audio_hidden_states"].detach().float().clone())
        return forward(self, *args, **kw)

    LTX2VideoTransformer3DModel.forward = spy
    try:
        chain.run(chain.host_for(ctx["plugin"]), family.chains(ctx["files"])["sound"])
    finally:
        LTX2VideoTransformer3DModel.forward = forward
    if not seen:
        problems.append("the transformer was not called")
    elif tuple(seen[0].shape[1:]) != tuple(want.shape[1:]) or float((seen[0][:1] - want).abs().max()) > 0.02:  # bf16 inputs
        problems.append(f"the transformer's audio tokens {tuple(seen[0].shape)} are not the reference's packed latent")
    return problems
