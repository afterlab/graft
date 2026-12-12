"""Where the gate finds the plugins."""

from pathlib import Path

DETECT_ROOT = Path(__file__).resolve().parents[2]
CORE_ROOT = DETECT_ROOT.parent / "leaxer-core"
SUBGRAPH = DETECT_ROOT / "subgraphs" / "face_detailer.leaxer.json"
