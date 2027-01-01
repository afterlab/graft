"""What a licence allows, in one plain sentence: one table for every plugin, so one licence never reads two ways.

A declared model whose licence is in the table gets the sentence and its class in the manifest. A licence that is not in it can bring
its own (`license = { name = ..., plain = "...", terms = "limits" }`); without one Graft says "Read the licence before commercial use".
Names are compared without case. The sentences are a short help, not legal advice; the licence itself is linked beside them.
"""

from __future__ import annotations

# free: use it for anything. limits: commercial use with conditions. non_commercial: no commercial use of the model.
TERMS = ("free", "limits", "non_commercial")

_FREE = ("free", "Free to use, also commercially")
_RAIL = ("limits", "Commercial use is allowed; its list of forbidden uses applies to the pictures too")
_NON_COMMERCIAL = ("non_commercial", "Non-commercial use only")
_FLUX = ("non_commercial", "Non-commercial use only; the pictures may be used commercially")
_DINOV3 = ("limits", "Free to use, also commercially, but not for military, weapons or nuclear uses")

LICENCES: dict[str, tuple[str, str]] = {
    "apache-2.0": _FREE,
    "mit": _FREE,
    "bsd-2-clause": _FREE,
    "bsd-3-clause": _FREE,
    "cc0-1.0": _FREE,
    "cc-by-4.0": ("free", "Free to use, also commercially, when you credit its maker"),
    "cc-by-nc-4.0": _NON_COMMERCIAL,
    "agpl-3.0": ("limits", "Software you offer with it has to be open source under the same licence"),
    "creativeml-openrail-m": _RAIL,
    "openrail": _RAIL,
    "openrail++": _RAIL,
    "flux-1-dev-non-commercial-license": _FLUX,
    "flux-dev-non-commercial-license": _FLUX,
    "flux-kommunity-license": ("non_commercial", "Non-commercial use only; the pictures may be used commercially below 5 million USD yearly revenue"),
    "qwen-research": _NON_COMMERCIAL,
    "krea-2-community-license": ("limits", "Commercial use only below 1 million USD yearly revenue"),
    "krea-2-identity-edit-v2-license": ("non_commercial", "Non-commercial use only; commercial use needs a paid licence from its author"),
    "circlestone-labs-non-commercial-license": _FLUX,
    "ideogram-4-6-non-commercial": ("limits", "Free below 1 million USD yearly revenue, a licence from Ideogram above it"),
    "minimax-h3-community-license": (
        "limits", "Not for the EU, the UK, South Korea or the US; permission needed above 20 million USD yearly revenue"),
    "minimax-h3-image-community-license": (
        "limits", "Not for the EU, the UK, South Korea or the US; permission needed above 1 million USD yearly revenue or to offer it as a service"),
    "minimax-music3-community-license": (
        "limits", "A commercial product has to show the name MiniMax-Music3; permission needed above 20 million USD yearly revenue"),
    "ace-music-v1-flash-community-license": (
        "limits", "A product has to name and link ACE Music; a written licence for a music service or above 500,000 USD yearly revenue"),
    "ltx-2.x-community-license": ("limits", "A paid licence from 10 million USD yearly revenue"),
    "stable-audio-community": ("limits", "Free below 1 million USD yearly revenue, a licence from Stability AI above it"),
    "tencent-hunyuan-community": ("limits", "Not for the EU, the UK or South Korea; a licence from Tencent above 100 million monthly users"),
    "tencent hunyuan 3d 2.1 community license": (
        "limits", "Not for the EU, the UK or South Korea; a licence from Tencent above 1 million monthly users"),
    "dinov3 license": _DINOV3,
    "dinov3 license (naf: apache-2.0)": _DINOV3,
    "apple-amlr": ("non_commercial", "Research use only"),
    "apple machine learning research model license": ("non_commercial", "Research use only"),
}


def plain(name: str) -> tuple[str, str] | None:
    """The class and the sentence of a licence, or None when the table does not know it."""
    return LICENCES.get(name.strip().lower())
