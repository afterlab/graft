# Loxi-Edit replace character

Replace the performer of a driving video with the character of a reference picture (a person, an anime character or an animal), keeping the motion, the expressions and the scene. The video goes through in chunks of four frames (the first five), each in four steps of the two experts; the frames are scaled to cover width x height and cut in the middle, the picture is scaled to fit and padded with white. The result has the driving video's frame rate and its sound, and 1 + 4 k of its frames. Takes the Wan 2.1 VAE (Load VAE, family wan21); no prompt.

## Inputs

- **model** (`Model<loxi_edit>`)
- **VAE** (`Vae<wan21>`): The Wan 2.1 VAE (wan_2.1_vae.safetensors).
- **video** (`Video`): The driving video: its performer's motion, expressions and scene.
- **reference** (`Image`): The character to put in the performer's place (the first picture of a batch).
- **width** (`Int`, default 480): A multiple of 16 (the release's 480 x 832).
- **height** (`Int`, default 832): A multiple of 16.
- **seed** (`Seed`, default {"mode": "fixed", "value": 43}): 43 is the release's: on a CUDA card the noise is then the release's own (its generator, in its order).
- **Max chunks** (`Int`, default 0): Stop after this many chunks (4 frames each, the first 5); 0 = the whole video.
- **Side by side** (`Bool`, default false, advanced): The fitted driving frames on the left and the result on the right, as the release writes them.

## Outputs

- **video** (`Video`)

Node type `graft.core@1.0/LoxiEditReplaceCharacter`, category `video/loxi-edit`.
