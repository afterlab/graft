# Caption (Florence-2)

Caption, detect objects or read text with Microsoft's Florence-2 (MIT). Pick the model.safetensors of a Florence-2 release; its config.json and tokenizer files must sit beside it. Tasks without input: caption, detailed and more detailed captions, object detection, dense region caption, region proposal, OCR, OCR with regions. Tasks with a text input: phrase grounding (a caption), open-vocabulary detection (what to find). Region tasks take a box as x1,y1,x2,y2 pixels. Boxes come out as text lines and as JSON (pixels).

## Inputs

- **model** (`ModelFile<annotator>`): The Florence-2 model.safetensors.
- **images** (`Image`)
- **task** (`String`, default detailed_caption)
- **text** (`String`, default ""): Phrase, caption or box for the tasks that take one.
- **max_new_tokens** (`Int`, default 1024, advanced)
- **num_beams** (`Int`, default 3, advanced): Beam search width; 1 is greedy and faster.
- **device** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Texts** (`List<String>`)
- **First text** (`String`)
- **JSON (boxes and labels per image)** (`String`)

Node type `graft.core@1.1/Caption`, category `text/llm`.
