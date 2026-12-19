# Snapshots (not yet)

Reserved for the two snapshot tests that come after the 0.1.0 renames (see ../README.md):

- `sdk_signatures.json`: the signature of everything in `graft.__all__` and in the toolkit.
- `nodes/<pack>.json`: the ports of every built-in node, compared with the last tag; a changed port needs a version bump.

Nothing here is read yet. A snapshot is written once the names are final and checked in by the test that reads it.
