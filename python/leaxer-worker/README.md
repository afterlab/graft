# leaxer-worker

The worker process the app launches per Python environment:
`<env>/bin/python -I -X utf8 -m leaxer_worker`. Length-prefixed msgpack frames on stdin (host →
worker) and on a private duplicate of the original stdout (worker → host); fd 1 is pointed at
stderr before anything else is imported, so stray prints from any library land in the log.
`_protocol.py` is generated from `protocol/worker.schema.json`. Contract:
`docs/contracts/worker-protocol.md`.
