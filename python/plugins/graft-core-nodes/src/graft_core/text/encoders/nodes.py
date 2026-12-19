"""Registry header rules and the model loader of the T3 text encoders (no nodes: family loaders call
`text.loader.load_text_encoder`). A `nodes` module so that the core manifest, which imports `graft_core.**.nodes`, carries the rules."""

from graft_core.text import encoders

encoders.declare_rules()
