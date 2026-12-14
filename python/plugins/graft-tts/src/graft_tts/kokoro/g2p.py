"""English grapheme to phoneme with bare misaki. No espeak, no phonemizer, no network: the spaCy tagger is a folder Graft
downloaded (the `en_core_web_sm` declaration in nodes.py)."""

from __future__ import annotations

from pathlib import Path

import graft as g

_CACHE: dict[tuple[str, bool], object] = {}


def english_g2p(spacy_dir: Path, british: bool):
    key = (str(spacy_dir), british)
    if key in _CACHE:
        return _CACHE[key]
    try:
        import spacy
        from misaki import en
    except ImportError as e:
        raise g.Dependency(f"misaki and spacy are needed for Kokoro: {e}") from e
    if not (spacy_dir / "meta.json").is_file():
        raise g.UserError("the spaCy English folder (en_core_web_sm) is missing its meta.json; download it from the model list")
    try:
        nlp = spacy.load(str(spacy_dir), enable=["tok2vec", "tagger"])
    except Exception as e:  # noqa: BLE001
        raise g.ModelLoadError(f"{spacy_dir.name} could not be loaded by spaCy {spacy.__version__}: {e}") from e
    # misaki's G2P.__init__ would download the spaCy model on its own; build the same object around the folder instead.
    g2p = en.G2P.__new__(en.G2P)
    g2p.version = None
    g2p.british = british
    g2p.nlp = nlp
    g2p.lexicon = en.Lexicon(british)
    g2p.fallback = None
    g2p.unk = "❓"
    _CACHE[key] = g2p
    return g2p
