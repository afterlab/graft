"""Tiny-weights harness (docs/porting-a-model.md, "Checks"): writers for tiny random weight files, chains that run nodes
through the worker's code path and assert on what comes out, sparse files from captured headers for the registry
scan, and the header-only dry load. `python -m graft_core_dev.check_family <family>` runs all of it for one family.
Owner after C0: the QNT lane (writers of new quant formats go into `writers`).
"""
