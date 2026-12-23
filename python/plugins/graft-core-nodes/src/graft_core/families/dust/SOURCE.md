# Sources

Dust is Sandflow's model (`Sandflow/dust-research-v1-9b`, weights CC BY-NC 4.0). Graft runs it with its own Qwen3.5 code (Load LLM,
`graft_core.text`); nothing of the release is run.

- `prompt.py`: the prompt of the model card (`Sandflow/dust-research-v1-9b` at revision
  `a27c8b9172695616e3bfe398a56b00e039ae946d`, its README and `chat_template.jinja`): the system line, the header keys in their
  order with the version `1.x.x`, the size as `bbox` or `largest_dimension`, one picture placeholder a line, and the generation
  prompt without a `<think>` block. The header layout (compact JSON, integers without a decimal point) and the picture fit
  (`photo_size`: sides rounded to 32, then scaled into 512 x 512; alpha on white) follow Sandflow's ComfyUI nodes,
  `Sandflow-ai/comfyui-dust` at commit `f8e4e27d`, `generate/prompt.py` and `generate/views.py` (Apache-2.0), rewritten.
- `nodes.py`: the card's sampling (greedy, 15,000 tokens; then 0.2 up to 0.6 when a program does not run), the six files of
  `Sandflow/dust-research-v1-comfyui` at revision `661eb1441408f8989e78e9b1c923aac6bd4bf538` with the sizes and checksums of its
  `SHA256SUMS`. The nodes, the attempt schedule as one input and the Retry wiring of the templates are Graft's.
