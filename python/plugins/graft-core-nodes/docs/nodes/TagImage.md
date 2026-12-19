# Tag image (WD tagger)

Booru-style tags of a picture with the WD EVA02 large tagger v3 (Apache-2.0). Pick its model.safetensors; selected_tags.csv must sit beside it. Tags above the general threshold, and character tags above the character threshold, come out most likely first as a comma-separated line (a training caption), with the rating.

## Inputs

- **model** (`ModelFile<annotator>`): The tagger's model.safetensors.
- **images** (`Image`)
- **general_threshold** (`Float`, default 0.35)
- **character_threshold** (`Float`, default 0.85)
- **exclude** (`String`, default "", advanced): Tags to leave out, one per line or comma-separated.
- **underscores** (`Bool`, default false, advanced): Keep underscores in tags (long_hair, not long hair).
- **prefix** (`String`, default "", advanced): Text put in front of the tag line (a trigger word).
- **device** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Tag lines** (`List<String>`)
- **First tag line** (`String`)
- **Rating of the first image** (`String`)

Node type `graft.core@1.1/TagImage`, category `text/llm`.
