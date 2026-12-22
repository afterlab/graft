"""The release's chat template `neo1_0` (FastChat's MPT style; conversation.py) and the queries its loops build
(modeling_neo_chat.py: `_build_t2i_query`, `it2i_generate`, `interleave_gen`).

`<|im_start|>system\n{system}<|im_end|>\n` (left out when the system message is empty), then
`<|im_start|>user\n{message}<|im_end|>\n` (an empty message keeps its turn), then `<|im_start|>assistant\n`, then what the
loop appends: `<think>\n\n</think>\n\n<img>` for a picture without thinking.
"""

from __future__ import annotations

from graft_core.families.sensenova_u16 import config as C

NO_THINK = "<think>\n\n</think>\n\n"


def prompt(user: str, system: str = "", append: str = "") -> str:
    head = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    return f"{head}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{append}"


def image_tokens(tokens: int) -> str:
    """One picture of `tokens` language-model tokens in the text."""
    return C.IMG_START + C.IMG_CONTEXT * tokens + C.IMG_END


def with_pictures(text: str, token_counts: list[int]) -> str:
    """Each `<image>` placeholder, in order, as its picture's tokens."""
    for n in token_counts:
        text = text.replace("<image>", image_tokens(n), 1)
    return text


def t2i_condition(prompt_text: str) -> str:
    return prompt(prompt_text, C.SYSTEM_MESSAGE_FOR_GEN, NO_THINK + C.IMG_START)


def t2i_uncondition(negative: str = "") -> str:
    """The release's unconditional query is the empty user turn; a negative prompt takes its place."""
    return prompt(negative, "", C.IMG_START)


def edit_prompt(instruction: str, pictures: int) -> str:
    """it2i_generate: a placeholder for each picture the instruction does not place itself; with several pictures and none
    placed, `Image-k:` labels."""
    placed = instruction.count("<image>")
    if placed > pictures:
        raise ValueError(f"the instruction places {placed} pictures (<image>) but {pictures} were given")
    if pictures > placed:
        if placed == 0 and pictures > 1:
            return "".join(f"Image-{i + 1}:<image>\n" for i in range(pictures)) + instruction
        return "<image>\n" * (pictures - placed) + instruction
    return instruction


def edit_condition(instruction: str, token_counts: list[int]) -> str:
    return with_pictures(prompt(edit_prompt(instruction, len(token_counts)), C.SYSTEM_MESSAGE_FOR_GEN, NO_THINK + C.IMG_START), token_counts)


def edit_image_condition(token_counts: list[int]) -> str:
    """The pictures without the instruction (the text-unconditional side of the edit's guidance)."""
    return with_pictures(prompt("<image>" * len(token_counts), "", C.IMG_START), token_counts)


def interleave_condition(prompt_text: str, token_counts: list[int], system: str = C.SYSTEM_MESSAGE_FOR_GEN) -> str:
    """interleave_gen without thinking: a placeholder in front for each picture the prompt does not place."""
    placed = prompt_text.count("<image>")
    if placed > len(token_counts):
        raise ValueError(f"the prompt places {placed} pictures (<image>) but {len(token_counts)} were given")
    text = "<image>\n" * (len(token_counts) - placed) + prompt_text
    return with_pictures(prompt(text, system, NO_THINK), token_counts)


def interleave_text_uncondition(token_counts: list[int]) -> str:
    return with_pictures(prompt("<image>" * len(token_counts), ""), token_counts)
