# Face Similarity

How alike two faces are: the cosine of their ArcFace embeddings (1 = same embedding; different people are usually below 0.3, the same person above 0.5). The largest face of the reference is compared with the largest face of every image of the batch: similarity is the mean over the images with a face (0 when none has one), scores_text a JSON list with one score per image (null where no face was found).

## Inputs

- **reference** (`Image`): The face to compare with (its first image).
- **images** (`Image`): One or more images; each one's largest face is scored.
- **Face detector** (`ModelFile<annotator>`): Face detector with five keypoints: SCRFD (ONNX) from the antelopev2 set.
- **Face recognizer** (`ModelFile<annotator>`): ArcFace face recognizer (ONNX, 112 x 112 input, 512-wide embedding) from the antelopev2 set.
- **device** (`String`, default auto, advanced): Where the face models run: auto uses onnxruntime's CUDA provider when it is installed, else the CPU.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **similarity** (`Float`)
- **scores_text** (`String`)

Node type `graft.control@1.1/FaceSimilarity`, category `conditioning/identity`.
