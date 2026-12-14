"""torch.compile for repeated blocks (X5). `regional.py` holds the mechanism, `nodes.py` the Compile model node."""

from graft_core.sampling.ext.compile.regional import MODES, Spec, blocks_of, choice_for, configured, normalise, override, using

__all__ = ["MODES", "Spec", "blocks_of", "choice_for", "configured", "normalise", "override", "using"]
