"""SDXL loader nodes: LoadCheckpoint, LoadVAE and ClipSetLastLayer (node-catalog.md section 2, rules in 4.2 and 4.3).

`descriptors` builds the model descriptors (keys, sampling block, sizes), `loaders` registers the model
loaders that rebuild a component from its descriptor, `nodes` declares the nodes.
"""
