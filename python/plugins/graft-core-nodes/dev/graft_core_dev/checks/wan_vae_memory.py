"""The Wan VAEs' memory estimate against measured peaks (bf16, GB of 1e9 bytes, one chunk after another on an empty card).

Too low an estimate starts a decode that runs out of memory and starts again in tiles; far too high a one tiles for nothing.
"""

from __future__ import annotations

# (decode, Wan 2.2, width, height, latent frames per chunk) -> peak GB
MEASURED = {
    (True, False, 832, 480, 1): 4.67, (True, False, 832, 480, 2): 6.83, (True, False, 832, 480, 4): 10.89,
    (True, False, 1280, 704, 1): 10.53, (True, False, 1280, 704, 2): 15.40,
    (True, True, 832, 480, 1): 4.94, (True, True, 832, 480, 2): 7.62, (True, True, 832, 480, 4): 12.43,
    (True, True, 1280, 704, 1): 11.11, (True, True, 1280, 704, 2): 17.15,
    (False, False, 832, 480, 1): 3.90, (False, False, 832, 480, 2): 6.06, (False, False, 832, 480, 4): 9.98,
    (False, False, 1280, 704, 1): 8.79, (False, False, 1280, 704, 2): 13.67,
    (False, True, 832, 480, 1): 1.78, (False, True, 832, 480, 2): 2.82, (False, True, 832, 480, 4): 4.74,
    (False, True, 1280, 704, 1): 4.00, (False, True, 1280, 704, 2): 6.36, (False, True, 1280, 704, 4): 10.69,
}


def run(family, ctx) -> list[str]:
    if family.NAME != "wan":
        return []
    from graft_core.components.vae import wan

    shared = {"dim_mult": (1, 2, 4, 4), "num_res_blocks": 2, "temporal_down": (False, True, True), "kt": 3, "has_encoder": True}
    cfgs = {False: wan.WanVaeConfig(z_dim=16, enc_dim=96, dec_dim=96, in_channels=3, out_channels=3, residual=False, **shared),
            True: wan.WanVaeConfig(z_dim=48, enc_dim=160, dec_dim=256, in_channels=12, out_channels=12, residual=True, patch=2, **shared)}
    problems = []
    for (decode, two, w, h, step), peak in MEASURED.items():
        cfg = cfgs[two]
        got = wan._cost(cfg, decode=decode, frames=step * cfg.temporal, cached=True, height=h, width=w, itemsize=2) / 1e9
        if not 0.97 * peak <= got <= 1.35 * peak:
            problems.append(f"Wan {'2.2' if two else '2.1'} VAE {'decode' if decode else 'encode'} {w}x{h}, {step} latent frames: "
                            f"estimate {got:.2f} GB, measured {peak:.2f}")
    return problems
