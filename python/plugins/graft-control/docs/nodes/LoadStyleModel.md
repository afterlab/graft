# Load style model (FLUX.1 Redux)

Read a FLUX.1 Redux style model (flux1-redux-dev). It turns the tokens of a picture into extra text tokens for FLUX.1 dev, schnell, Krea dev and Kontext dev; see Apply style model.

## Inputs

- **file** (`ModelFile<style_model>`)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **style_model** (`Opaque<graft.control.style_model>`)

Node type `graft.control@1.1/LoadStyleModel`, category `loaders/style-model`.
