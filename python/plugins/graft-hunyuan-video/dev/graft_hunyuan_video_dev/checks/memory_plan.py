"""The memory a sampler call and a VAE tile are planned with covers what they took on the card (bf16, measured with the released
weights): planned lower, idle models stay and the allocator runs out and starts over. A long encode runs in time chunks."""

from __future__ import annotations

MIB = 1 << 20
CALLS = {(1, 32, 13, 30, 53): 1577, (1, 32, 31, 30, 53): 3743, (1, 32, 13, 45, 80): 3555, (1, 32, 31, 45, 80): 8472}  # latent -> MiB
TILES = {1: 589, 5: 2250, 9: 4306, 13: 6381, 16: 7904}  # latent frames of a 256 px tile -> MiB


def run(family, ctx) -> list[str]:
    from graft_hunyuan_video import vae
    from graft_hunyuan_video.family import SPEC

    problems = []
    for shape, took in CALLS.items():
        plan = SPEC.activation(shape, 1, {}) / MIB
        if not took <= plan <= 1.5 * took:
            problems.append(f"a call on {shape} took {took} MiB and is planned with {plan:.0f}")
    for frames, took in TILES.items():
        plan = vae.workspace((1, 32, frames, 45, 80)) / MIB
        if not took <= plan:
            problems.append(f"a tile of {frames} latent frames took {took} MiB and is planned with {plan:.0f}")
    if vae.workspace((1, 32, 31, 45, 80)) != vae.workspace((1, 32, vae.TIME_TILE, 45, 80)):
        problems.append("a long decode is planned as a whole, it runs in time tiles")
    gib = 1 << 30
    for latents, budget, want in ((13, 12 * gib, 13), (31, 12 * gib, 16), (31, 7 * gib, 8), (31, 40 * gib, 31), (31, None, 31), (5, gib, 5)):
        got = vae._encode_chunk(latents, 45, 80, 2, None, budget)
        if got != want:
            problems.append(f"an encode of {latents} latent frames within {budget} bytes runs {got} at a time, not {want}")
    return problems
