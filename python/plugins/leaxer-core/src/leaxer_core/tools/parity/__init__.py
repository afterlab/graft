"""Numerics of the SDXL parity gate: sigma tables, denoisers, SDXL text encoding and the kohya / LoCon
adapter merge.

These are standalone (no SDK). The samplers and CPU noise live in `leaxer_core.sampling.samplers` and
the prompt parser in `leaxer_core.conditioning.prompt`, because library code (`flux/`) uses them and
library code never imports the gate tools. The sampling, conditioning and LoRA node packages build on
the same formulas; this module is the reference they are checked against.
"""
