Copyright 2024 Black Forest Labs

`config.json`: the FLUX.1 autoencoder (`AutoencoderKL`, 16 latent channels, scale 0.3611, shift 0.1159, no quant convs).

The architecture parameters were transcribed from the FLUX.1 reference implementation
(https://github.com/black-forest-labs/flux, `src/flux/util.py`), which is licensed under the Apache License,
Version 2.0; see `../LICENSE-Apache-2.0.txt`. Only architecture parameters are vendored here; no weights,
and nothing from the gated model repositories. Model weights carry their own licences.
