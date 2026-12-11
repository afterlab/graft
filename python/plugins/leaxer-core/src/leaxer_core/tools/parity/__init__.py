"""Numerics of the SDXL parity gate: sigma tables, denoisers, samplers, CPU noise, prompt weighting,
SDXL text encoding and the kohya / LoCon adapter merge.

These are standalone (no SDK). The sampling, conditioning and LoRA node packages build on the same
formulas; this module is the reference they are checked against.
"""
