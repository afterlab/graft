"""Guidance methods, schedule and sampler additions (SMX lane): the guider, entry and network-call hooks of the sampler
(`sampling.guidance`, `sampling.extensions`) and the attention call site (`components.attention.set_hook`).

- `solvers.py`: samplers heun and lcm, scheduler kl_optimal (registered by `sampling.samplers` / `sampling.schedulers`);
- `site.py`: per-thread attention call-site state (layer counting, perturbation, NAG pairs, SAG capture);
- `methods.py`: the guiders and their hook / extension factories;
- `nodes.py`: the nodes (which also registers the factories).

Kept free of imports so `sampling.samplers` can import `solvers` while it is itself being imported.
"""
