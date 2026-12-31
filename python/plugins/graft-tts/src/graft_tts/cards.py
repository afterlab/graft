"""The cards of this pack in the model library (`graft.card_decl`): one for each model a person may look for, with its files as versions.
What else a model needs follows from the card's template. `by_hand` marks a version Graft never recommends by itself: an older one, or one
that does another job.
"""

import graft as g

g.declare_card(
    id="kokoro", title="Kokoro 82M", maker="hexgrad", section="speech", pick=True,
    summary="English speech in 28 voices, from a small download",
    tags=["text to speech", "voice", "small"], template="kokoro-speech",
    versions=[
        {"label": "82M", "models": ["kokoro-82m"]},
    ],
)

g.declare_card(
    id="chatterbox", title="Chatterbox", maker="Resemble AI", section="speech",
    summary="Speaks in a cloned voice with control over emotion",
    tags=["text to speech", "voice clone", "emotion"], template="chatterbox-clone",
    versions=[
        {"label": "English", "models": ["chatterbox-english"]},
        {"label": "Turbo, with laughs and coughs", "models": ["chatterbox-turbo"], "by_hand": True},
        {"label": "Multilingual, 23 languages", "models": ["chatterbox-multilingual"], "by_hand": True},
    ],
)

g.declare_card(
    id="qwen3-tts", title="Qwen3-TTS", maker="Qwen (Alibaba)", section="speech", pick=True,
    summary="Clones a voice from 3 seconds, or invents one; 10 languages",
    tags=["text to speech", "voice clone", "multilingual"], template="qwen3-tts-clone",
    versions=[
        {"label": "clone a voice, 1.7B", "models": ["qwen3-tts-1.7b-base"]},
        {"label": "clone a voice, 0.6B", "models": ["qwen3-tts-0.6b-base"]},
        {"label": "9 ready voices, 1.7B", "models": ["qwen3-tts-1.7b-customvoice"], "by_hand": True},
        {"label": "9 ready voices, 0.6B", "models": ["qwen3-tts-0.6b-customvoice"], "by_hand": True},
        {"label": "describe a voice, 1.7B", "models": ["qwen3-tts-1.7b-voicedesign"], "by_hand": True},
    ],
)

g.declare_card(
    id="voxcpm2", title="VoxCPM2", maker="OpenBMB", section="speech",
    summary="Speaks 30 languages in a voice you describe, at 48 kHz",
    tags=["text to speech", "voice design", "voice clone", "multilingual"], template="voxcpm2-voice-design",
    versions=[
        {"label": "2B", "models": ["voxcpm2"]},
    ],
)

g.declare_card(
    id="omnivoice", title="OmniVoice", maker="k2-fsa (Xiaomi)", section="speech",
    summary="Speaks more than 600 languages in the voice of a short clip",
    tags=["text to speech", "voice clone", "multilingual"], template="omnivoice-clone",
    versions=[
        {"label": "0.6B", "models": ["omnivoice"]},
    ],
)

g.declare_card(
    id="whisper", title="Whisper large-v3 turbo", maker="OpenAI", section="speech", pick=True,
    summary="Speech to text and subtitles in 99 languages",
    tags=["transcribe", "subtitles", "speech to text"], template="whisper-subtitles",
    versions=[
        {"label": "turbo", "models": ["whisper-large-v3-turbo"]},
    ],
)

g.declare_card(
    id="cohere-transcribe", title="Cohere Transcribe 2.0", maker="Cohere", section="speech",
    summary="Speech to text with the time of every word, 14 languages",
    tags=["transcribe", "subtitles", "speech to text"], template="cohere-transcribe-subtitles",
    versions=[
        {"label": "2B", "models": ["cohere-transcribe-2.0"]},
        {"label": "Nano 450M", "models": ["cohere-transcribe-2.0-nano"]},
    ],
)
