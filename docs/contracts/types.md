# Contract: type system, values, model detection

Code: `crates/graft-types` (`types.rs`, `value.rs`).

## 1. Types

| Type | Meaning |
|---|---|
| `Int`, `Float`, `String`, `Bool` | scalars |
| `Seed` | a seed spec `{mode, value}`; resolved by the core before execution, recorded in the manifest |
| `Image` | batch tensor `[B,H,W,3]` float32, RGB, sRGB-encoded, 0..1 |
| `Mask` | batch tensor `[B,H,W]` float32 0..1 |
| `Model<arch>`, `Clip<arch>`, `Vae<arch>` | model handles (descriptors; see worker protocol §Values) |
| `Conditioning<arch>` | list of conditioning entries |
| `Latent<arch>` | N-D in model space + optional noise mask: `[B,C,h,w]` image, `[B,C,T,h,w]` video, `[B,C,L]` or `[B,C,L,F]` audio, or named `parts` for a joint audio + video latent; which form is the arch's `LatentSpec` (§2), so a joint latent never meets an image sampler |
| `List<T>` | a sequence of separate values (sizes may differ) |
| `Opaque<pkg.kind>` | plugin value crossing processes only as a tensor bundle |
| `Opaque<graft.secret>` | a Secret: a variable's name, whose value the app reads from the system keychain only when a request is sent (`docs/variables.md`); fits Secret inputs only (§3). Reserved for Graft's own nodes: a plugin's node would get the name, and `python -m graft check` refuses it |
| `Opaque<graft.media.material>` | a PBR material: base colour (sRGB), normal (OpenGL or DirectX green, recorded), height, roughness, AO, optional metallic, tiling; saved as a folder of maps with `material.json`, `File<application/vnd.graft.material+json>` ([control-media.md §10](control-media.md)) |
| `File<mime>` | a file on disk; previewed when a viewer exists, otherwise opened with the system default app |
| `ModelFile<kind>` | a model file reference by SHA-256 + friendly name (`ModelRef`) |
| `ModelDir<kind>` | a model folder reference (a Hugging Face or diffusers-style repo: `config.json`, sharded safetensors, tokenizer files, sub-models) by its content hash + friendly name (`ModelRef` with `folder: true`); nodes receive the folder path |
| `Audio` | `[B,C,S]` float32 -1..1 at a `sample_rate`, optional stem `labels`; clips of different lengths or rates are a `List<Audio>` |
| `Video` | frames `[F,H,W,C]` float32 0..1 (uint8 / fp16 storage behind it) at `fps` (`fps_num/fps_den` when exact), optional `audio: Audio`, or a lazy source (a file and a frame range) the frames are read from on demand |

**Alpha convention:** there is no RGBA image type. Transparency is an `Image` (straight RGB, not premultiplied) plus a
`Mask` (alpha, 1 = opaque); RGBA VAEs encode `Image + Mask?` and decode to `Image + Mask`.

**Gaussian splats** (`graft.mesh3d`, since 0.1.4). `Opaque<graft.mesh3d.splat>` holds N 3D Gaussians as 3DGS stores them, all float32:
`means [N,3]`, `scales [N,3]` (log of the standard deviations), `quats [N,4]` (unit quaternions w x y z), `opacities [N]` (logit),
`sh0 [N,3]` and `shN [N,K,3]` (spherical harmonics, K = 0, 3, 8 or 15 for degree 0 to 3, colour innermost), and in its metadata the axis
convention (`opencv`: x right, y down, z forward; `opengl`: x right, y up, z back), the up vector, the antialiasing flag and a name. As
a file it is `File<model/x-gaussian-splat>`, one mime for both formats: the standard 3DGS binary PLY (INRIA property names, little
endian, with Graft's `comment graft axes=… up=… antialiased=…` line) and SPZ (OpenGL axes); the format is told by the header. The
splat viewer takes that mime, and a dropped or opened `.ply` or `.spz` whose header is a splat's (control-media.md §10).

**Cameras** (`graft.core`, since 0.1.4). `Opaque<graft.core.cameras>` holds the pinhole cameras of F frames in one frame of reference,
float32: `viewmats [F,4,4]` (world to camera, OpenCV axes), `intrinsics [F,3,3]` (pixels of the frames' `width` x `height`), which
frames were solved (`solved [F]`; the others lie between) and how many frames each video has (`groups`), and optionally the solved
depth and confidence `[F,h,w]` and seed points `[N,3]` with their colours `[N,3]`. Solve cameras (`graft.control`) makes it; the
splat nodes of `graft.mesh3d` read and give it. Packs reach it through `graft_core.toolkit.cameras` (provisional). As a file (Save cameras
and Load cameras, `graft.mesh3d`, since 0.1.4) it is `File<application/vnd.graft.cameras+safetensors>`: a safetensors file with `viewmats`,
`intrinsics` and `solved` (uint8), and the size, groups and name as JSON in the header entry `cameras`, beside `format` =
`graft.core.cameras`; the depth, confidence and seed points are not written.

**An Image that is not quite one.** The worker looks at the shape of every `Image` a node returns. One with another number of channels is
passed on as it is, because workflows with such nodes ran before 0.1.0, and the node gets a warning that names the output; `graft_core.toolkit.images.rgb_of`
takes the colour of any of them. One without four dimensions fails the node with the output's name. Values a little outside 0..1 are fine (a VAE
gives them): whoever needs the range clamps. Other forms may come in a later 0.1.x; a port gets only `[B,H,W,3]` unless it declares that it takes more.

**A whole asset** is `Opaque<graft.asset>` (since 0.1.5, provisional): only the Asset node gives it, and the compiler replaces it, so no value of this
type ever reaches a node ([plugin-manifest.md §3.2](plugin-manifest.md)).

**Text form** (manifests, documents, MCP, UI tooltips; `Display`/`FromStr` round-trip; serde uses it):
`Int`, `Latent<sdxl>`, `Model<A>`, `Model<A: flux1>`, `List<Image>`, `Opaque<graft.detect.detections>`,
`File<image/*>`, `ModelFile<lora>`, `ModelDir<text_encoder>`, `T`. An identifier that starts with an upper-case ASCII letter
(other than a built-in scalar name) is read as a type variable. A variable is one capital letter, with digits when a node needs more (`A`, `T2`): every
longer name is Graft's, now or in a later 0.1.x. `python -m graft check` refuses another one; an installed plugin that has one gets a warning and runs.

`ModelFile<kind>` is an addition to the type list: loaders, the model picker widget, recipe download
lists and manifests all need one hash-addressed value type for "a model file". `ModelDir<kind>` is its
folder twin for models that ship as a repo rather than one file; the two never assign to each other
(`ModelDir<k>` → `ModelFile<k>` is `Mismatch::Kind`), and the model picker of a `ModelDir` input lists
model folders only.

## 2. Architectures

Architecture ids are dotted paths; a descendant is accepted where an ancestor is required
(`flux1.dev` fits `flux1`). Plugins register them (`ArchSpec`). The core pack registers:

| id | parent | latent | notes |
|---|---|---|---|
| `sdxl` | — | 4 ch, /8 | Illustrious/NoobAI-style checkpoints are `sdxl`; prediction type (`eps`, `v`, `v_ztsnr`) is a model attribute, not an arch |
| `flux1` | — | 16 ch, /8 | text encoders, conditioning and latents are family-level; variant-dependent encoding parameters (T5 length 512 dev / 256 schnell) are `auto` inputs resolved at compile time from the variant the value reaches (`PortSpec.arch_defaults`) |
| `flux1.dev` | `flux1` | inherits | guidance-distilled (guidance embedder present) |
| `flux1.schnell` | `flux1` | inherits | timestep-distilled, no shift, no guidance |
| `flux1.krea`, `flux1.kontext` | `flux1` | inherits | guidance-distilled; told from `flux1.dev` by the file name |
| `flux1.fill`, `flux1.depth`, `flux1.canny` | `flux1` | inherits | registered; no loader produces them |

**Registry** (`ArchRegistry`, `crates/graft-types/src/arch.rs`): built from the plugin manifests'
`archs`, parents before children. A declared `parent` must equal the id's dotted prefix and must
already be registered, so the registry and the dotted rule of `ArchId::is_within` always agree; a
duplicate id, a mismatched or unknown parent and an id that is not a dotted lower-case path are
refused with an `ArchError` (reported as a plugin diagnostic). A child inherits the nearest
ancestor's `latent` layout.

`LatentSpec`: `channels`, `downscale`, and for other latents `kind` (`image` default, `video`, `audio`, `av`),
`temporal`, `frames_rule` (`4n+1`), `audio_rate` (latent frames per second), `sample_rate`, `parts` ({name: LatentSpec}),
`size_step` (the sides of a picture are a multiple of it, when that is more than `downscale`: 16 for FLUX) and `max_pixels` (the
largest size preset the family is offered); the extra fields are omitted when unset, so image archs serialise as before.

Model attributes that do not change compatibility (prediction type, dtype, quantisation, `dev`
guidance) travel in the model descriptor and `ValueMeta`, not as type parameters. Where a
family-level node must still behave per variant, it takes an input whose constant `"auto"` the compiler
resolves through `PortSpec.arch_defaults` (core-api.md §5, step 6), so typing stays family-level and
the choice is recorded.

Some packs have a `Model<...>` of an arch only their own nodes read: `Model<seedvr2_vae>` (graft.restore), `Model<hunyuan3d_vae>` and
`Model<hunyuan3d_paint_vae>` (graft.mesh3d). These are private types: the VAE nodes of graft.core cannot use them, and another plugin
must not build on them.

## 3. Assignability and unification

`assignable(src: &Type, dst: &TypeExpr, env: &mut Bindings) -> Result<Coercion, Mismatch>` is the one
rule behind wire snapping, the `Connect` edit op, validation and the compiler.
`Session::can_connect` wraps it into `Connectable { Exact | Coerces(c) | Maps | No(reason) }`, which the
canvas uses to rank snap candidates and to explain refusals.

| src → dst | result |
|---|---|
| equal | `Coercion::None` |
| `X<a>` → `X<b>` (same constructor) | ok iff `a` equals or descends from `b`, else `Mismatch::Arch` ("FLUX model cannot feed an SDXL sampler") |
| `X<a>` → `X<V: bound>` | ok iff `a` is within `bound` (when given) and on one ancestor chain with `V`'s current binding; `V` binds to the more specific of the two |
| `Int` → `Float` | `IntToFloat` |
| `Seed` → `Int` | `SeedToInt` (the resolved seed) |
| `Int` → `Seed` | `IntToSeed` (a fixed seed) |
| `File<image/png>` → `File<image/*>` | ok (mime pattern) |
| `List<T>` → `U` where `T` → `U` | `ImplicitMap`: the node is mapped over the list |
| `T` → variable `V` | binds `V := T`, or checks the existing binding; a bounded variable (`TypeParamKind::Type { one_of }`) refuses types outside its bound (`Mismatch::Bound`) |
| `Opaque<graft.secret>` (or a list of it) → variable `V` | refused (`Mismatch::Kind`): a Secret fits only a Secret input, so no Preview value, Switch or Make list carries it on |
| anything else | `Mismatch::Kind` with a readable reason |

Precedence and details (`crates/graft-types/src/assign.rs`):

- A direct fit (equal, coercion, variable binding) wins over an implicit map. A list maps into a
  non-list port only when its element fits exactly (possibly binding a variable): `List<Int>` into a
  `Float` port is refused (no coercion inside a mapped element), while `List<Int>` → `List<Float>`
  coerces every element. An unbounded variable takes a list whole (`List<Image>` → `T` binds
  `T = List<Image>`); a bounded one maps over it (`List<String>` into `Compare.a`).
- A whole-type variable that is already bound accepts what coerces into its binding (`Int` into
  `T = Float`); a `Float` meeting `T = Int` widens the binding to `Float`. A bounded variable
  refuses types outside `one_of` unless they coerce into a member (`Seed` into `Compare` binds
  `T = Int` with `SeedToInt`).
- `Mismatch::Cycle` and `Mismatch::Port` are added by the session for `can_connect` (a loop; a missing node
  or port), so snapping and `Connect` give one answer.
- Architecture conflicts (concrete, bound or binding) are `Mismatch::Arch`, with the expected type
  showing the bound or the current binding (`expected Conditioning<sdxl>, found Conditioning<flux1>`);
  whole-type conflicts are `Mismatch::Binding`, bounds `Mismatch::Bound`. A failed check leaves the
  bindings untouched.
- `Connectable` lives next to `assignable`; `connectable(src, dst, &env)` answers without
  committing bindings, and `Connectable::rank()` orders snap candidates (exact 0, coercion 1, map 2,
  refused 3). `Session::can_connect` wraps it.
- `Bindings::for_spec(spec)` seeds the `one_of` bounds and arch-variable bounds a spec declares.
  `type_node(spec, links, bound)` types one node instance: arch variables fixed by `bind` rules
  first, then the linked inputs in spec port order (variadic instances `name.N` resolve to their
  port), then every link again against the final bindings, so the result does not depend on wiring
  order. It reports per-link coercions or mismatches, whether the node is implicitly mapped, and the
  substituted input and output types (outputs `List<…>` when mapped).
- `type_node_consts(spec, links, consts, bound)` is what the session, validation and the compiler call:
  after `type_node`, a whole-type variable that no link binds takes the type of a scalar constant on a
  port declared as that bare variable (`Echo.value = 3` binds `T = Int`; `2.5` `Float`, text `String`,
  `true` `Bool`; within the variable's `one_of`), so the outputs it feeds are typed. Null, list and
  object constants never bind, and constants never appear in `links`. A link that still reads an output
  of unknown type is a compile error `type.unbound` (it would carry no value).

Whole-type variables may carry a bound in the node spec (`type_params: [{name: "T", kind: {type:
{one_of: ["Int", "Float", "String"]}}}]`, used by `Compare`); the text form of a port type stays `T`.
A type expression never contains a union: where a node accepts two different kinds of value it has two
ports (`RandomChoice.bank` and `bank_file`), and variants of one model kind are registry attributes
(`ModelFile<detector>` with subtype `bbox`/`segm`).

Bindings are per node instance. Output types substitute bindings. An arch variable that appears only
in outputs must be bound by a `TypeParam.bind` rule: `from_input(port)` (a constant, e.g.
`EmptyLatent.arch`) or `from_model_file(port)` (the registry's detected arch of the chosen file) or
`from_input_or_model_file(input, file)` (the constant input names the arch unless it is `auto`, then the file's: `LoadVAE.family`, since SD 1.x and SDXL autoencoders look alike.
On a text encoder, whose picker follows the input (`arch_from`), `auto` is the one family the file serves, else the one of the model or the encode node it is wired with; a run
writes it into the plan, and refuses with the choices when neither tells).
A missing file keeps the `arch` cached in its `ModelRef`, so a graph still types offline. A file can be of more than one
architecture (§6): the one saved in the `ModelRef` wins when the file has it.

Example (FLUX + LoRA): `LoadLoRA(model: Model<flux1.dev>, clip: Clip<flux1>)` binds `A = flux1.dev`
(both on one chain), so its outputs are `Model<flux1.dev>` and `Clip<flux1.dev>`; the clip still feeds
`TextEncodeFlux(clip: Clip<flux1>)` because `flux1.dev` is within `flux1`. A `Latent<flux1>` from
`EmptyLatent(arch = "flux1")` feeds a sampler whose `A = flux1.dev` for the same reason. An
`sdxl` and a `flux1` value can never meet on one variable.

## 4. Lists versus batches

`Image`, `Mask` and `Latent` carry a batch dimension inside one value. `List<T>` is a sequence of
separate values. Conversions are explicit nodes (`BatchToList`, `ListToBatch`). A node fed `List<T>`
where it declares `T` is implicitly mapped; several list inputs zip (equal lengths, or length 1
broadcasts); mismatched lengths are a runtime error naming both ports (`list.length`). Mapped outputs
become `List<…>` (drawn with the ring socket shape).

## 5. Constant values

Documents store constants as plain JSON, interpreted against the port type during validation
(`1` on a `Float` port is `1.0`).

| Port type / widget | JSON |
|---|---|
| `Int`, `Float`, `Bool`, `String` | number / bool / string |
| `Seed` | `{"mode": "fixed" \| "random" \| "increment", "value": <u53>}` |
| `ModelFile<kind>` | `ModelRef`: `{"sha256"?, "name", "kind", "arch"?, "size"?, "sources"?: [...]}` |
| `ModelDir<kind>` | the same `ModelRef` with `"folder": true`: `name` is the folder's root-relative path (`sentence_encoder/acme.text/mini`), `sha256` its content hash (§6); `sources` may hold `{"kind": "plugin", "plugin", "model"}` for a model a plugin declares |
| `File<mime>` | `{"path": "<relative to the document's folder, '/' separators>", "sha256"?}`; never absolute in a saved document ([graph-format.md §2](graph-format.md), portable inputs) |
| `String` + `color` widget | `"#RRGGBB"` or `"#RRGGBBAA"` |
| `String` + `curve` widget | JSON text `{"master": [[x,y],…]}` or with `"r"`, `"g"`, `"b"` channels, points in 0..1 |
| `String` + `pose` widget | OpenPose JSON `{"canvas_width", "canvas_height", "people": [{"pose_keypoints_2d": [x,y,c]×18, "hand_left_keypoints_2d", "hand_right_keypoints_2d": ×21, "face_keypoints_2d": ×70}]}` in pixels; an array of them for a batch |
| `String` + `bbox` widget | `"x0, y0, x1, y1; …"`, fractions 0..1 of the image, 4 decimals (`single`: one box) |
| `String` + `points` widget | `"x, y; …"`, fractions 0..1 of the image, 4 decimals |
| `File<image/png>` + `mask_painter` widget | the painted mask PNG saved next to the document |
| `List<T>` | JSON array of T's form |

Types with a row here are **constant-capable**. Only these may be graph interface inputs (recipes,
MCP recipe tools, `graft run --input`); `Image`, `Mask`, `Latent`, `Conditioning`, model
handles, `Opaque` and `Audio`/`Video` have no constant form, so validation reports `interface.type` and an
image input is declared as `File<image/*>` bound to a `LoadImage.file` port.

`ModelRef` resolution: by `sha256` in the registry; if absent (not hashed yet) by `name` within its
kind, then hash and pin. A reference is portable: a registry name (relative to a model root, `/`
separators) or a hash, never an absolute path or one with `..` (validation refuses it as
`type.mismatch`). A name match with a different hash is a warning ("different file than the
one this graph was made with"). A missing model keeps the graph loadable and typed, with a
`model.missing` warning in the editor and a "Locate" action (`validate` and `run` report it as an
error: the run could not load it); when a loaded plugin declares the model
([plugin-manifest.md §2](plugin-manifest.md) `models`: matched by a `plugin` source, the content hash or
the install name) the diagnostic carries `download: {plugin, model}` and the app offers "Download". Absolute model paths are never written into
documents or manifests.

An open slot: a `ModelRef` with no `sha256` whose `name` holds a `*` is a pattern for the model's name
(`*`, `*.gguf`, `*q8*`, folders included, case-insensitive) and asks for any installed file of its `kind` and `arch` (an
architecture prefix such as `flux1`, a sub-type such as `clip_l` and `t5xxl`, or a variant such as `wan21.i2v14b`: an
architecture and its sub-type). A layered Qwen-Image file never fills a
`qwen_image` slot, nor the other way round, and a Wan file fills only slots that ask for its variant or for the family.
The Wan 2.1 autoencoder has the Qwen-Image layout: a `wan21` slot prefers the file named for Wan, a `qwen_image` slot the
one named for Qwen-Image. With no `arch`, the node decides (Apply InstantID takes an InstantID adapter)
or its `family` input does (the text encoder and autoencoder of that family). Examples and templates use
them, so no file name of one machine is committed. Opening a document, validating or running a graph
replaces each slot with an installed file that fits, in this order: an eps or v-prediction file following the
node's `prediction` input or a `v-pred` tag on the graph; for a LoRA on a Wan model, one named for the same release, expert
and task (a LoRA of another width, or of the other expert, never fits); for two LoRA slots, a file the other did not take; the
family's standard release before its variants (a decoder-only or small-decoder autoencoder, or a name that says edit,
inpaint, turbo, lightning, tiny, ...); the family's own autoencoder before one that only shares its layout;
safetensors before GGUF; then the name order. A variant is asked for by its name (`*edit*`). A slot nothing fits stays
open: `model.missing` names what it needs ("needs the Qwen-Image VAE (qwen_image_vae.safetensors): no installed vae file
fits"), by the title of the declared model when Graft can download one, and a text encoder's slot always asks for the
encoder of its node's family. A bare `*` for a text encoder, VAE or another kind that only works with its own family,
with nothing that says which family, is never guessed: "choose a vae file: ...". A loader for one kind of network (Load Wan
VACE model, Load Wan HuMo model, ...) takes only that kind, and its `expert` input (high or low noise) takes only that expert of
a Wan 2.2 A14B pair, read from the file name.

## 6. Model detection (registry, header only)

The registry reads only headers: safetensors (8-byte little-endian length + JSON header) and GGUF
(magic, version, metadata, tensor infos). Pickle formats (`.pt`, `.pth`, `.ckpt`, `.bin`) are never
parsed by the registry; their kind comes from the folder (detector, SAM, upscale, annotator and `t2i_adapter`
folders, files named `EVA02_CLIP_L_*` in `clip_vision`, and `ip-adapter.*` or a name with `instantid` in `identity` or
`instantid`: kind `identity_adapter`, subtype `instantid`; unsupported elsewhere) and their format is shown as plain information. No approval is
asked for them in the app, the CLI or MCP: the nodes read them weights-only and refuse a file that holds anything else. `.onnx` graphs are never parsed either (they run
no arbitrary code; onnxruntime executes them): kind from the folder, unsupported outside `annotators/`.
Model folders (a folder, not a root, with a `config.json` or `model_index.json` and at least one weights
file at any depth) are indexed twice: each weights file as before, and the folder as a whole (§6a). Key prefixes
`model.diffusion_model.` are optional in the rules below. Every entry records the rule that matched
(shown as the "why" tooltip in the model browser).

| Detected | Rule |
|---|---|
| SDXL checkpoint | `conditioner.embedders.1.model.transformer.resblocks.*` and `label_emb.0.0.weight` with 2816 inputs (the base UNet; the refiner's 2560 is listed unsupported, so are a UNet-only file without text encoders and an inpainting or editing checkpoint, whose `input_blocks.0.0.weight` takes 8 or 9 channels; SD 1.x alike). The embedded VAE (`first_stage_model.*`) gives the checkpoint the VAE capabilities by the VAE rule below, which its `vae` output carries (`caps_from: ckpt`) |
| v-prediction | marker key `v_pred`; **zero-terminal-SNR** when `ztsnr` is also present |
| EDM v-prediction | `edm_vpred.sigma_max` (recorded; not supported) |
| FLUX.1 transformer | `double_blocks.0.img_attn.qkv.weight`; **dev** when `guidance_in.in_layer.weight` exists, else **schnell**; fill/depth by `img_in.weight` input width |
| weight dtype | header dtypes `F8_E4M3`, `F8_E5M2`, `BF16`, `F16`, `F32`; GGUF tensor types (`Q8_0`, `Q4_K`, `IQ2_XS`, `TQ1_0`, `MXFP4`, `NVFP4`, …). A safetensors file whose raw dtype is `I8`, `U8` or `F8_*` carries a quantisation badge instead (`int8_convrot`, `int8`, `w4a8`, `w6a8`, `nvfp4`, `mxfp8`, `fp8_scaled`, or `a+b` for a mixed file, most layers first), read from the per-layer `comfy_quant` configs (a few small reads), the `_quantization_metadata` header entry, the legacy `scaled_fp8` marker, or the scale tensors' names |
| SD-family VAE (4 ch) | `decoder.conv_in.weight` shape `[512, 4, 3, 3]` (prefixes `first_stage_model.` / `vae.` optional); capability `decoder`, and `encoder` when `encoder.*` exists and either `quant_conv.*` exists or the file has no `post_quant_conv.*` (the quant conv mixes the encoder's moments: a file with the post quant conv but without the quant conv would encode through random weights) |
| autoencoders told apart by name | the SD 1.x autoencoder has the SDXL shapes and the SD 3 one FLUX.1's: a file name with `ft-mse`, `ft-ema`, `840000`, `560000`, `sd15`, `v1-5` (and no `xl`) gives arch `sd15`; `sd3` is listed unsupported |
| FLUX autoencoder (16 ch) | `decoder.conv_in.weight` shape `[512, 16, 3, 3]`; capability `encoder` by the same rule (this autoencoder has no quant convs at all, so `encoder.*` suffices; the registry and the core pack's loader use one rule). Other autoencoders (3-D convolutions, other channel counts) are listed unsupported |
| CLIP-L text encoder | `text_model.encoder.layers.*`, hidden 768; subtype `clip_l` (other hidden sizes are listed unsupported) |
| T5-XXL encoder | `encoder.block.0.layer.0.SelfAttention.q.weight` (safetensors) or GGUF arch `t5`/`t5encoder`, `d_model` 4096; subtype `t5xxl`, or `umt5_xxl` when the token embedding has umT5's 256384 rows |
| LoRA kohya / LoCon / LoHa / LoKr | `lora_unet_*` / `lora_te{1,2}_*` with `.lora_down.weight`; LoCon when a convolution (kernel > 1) down weight exists; LoHa `hada_w1_a`; LoKr `lokr_w1`. Architecture: `lora_te2_*` keys or cross-attention (`attn2 … to_k`) down weights with 2048 inputs mean `sdxl`; 768 inputs (SD 1.x) or no telling key leaves `arch: None` and the file unsupported |
| FLUX LoRA | kohya `lora_unet_double_blocks_*`; XLabs `double_blocks.N.processor.*_lora*`; diffusers/ai-toolkit `transformer.transformer_blocks.N.attn.to_q.lora_A.weight` at width 3072 |
| ControlNet | diffusers `controlnet_cond_embedding.conv_in.weight` + `add_embedding.linear_1.weight` with 2816 inputs → `sdxl` (subtype `sdxl_union` with `task_embedding` or `control_type_proj.*`); LDM `input_hint_block.0.weight` + `zero_convs.0.0.weight` + `label_emb.0.0.weight` (2816) → `sdxl`; XLabs `input_hint_block` + `double_blocks.0.img_attn.qkv.weight` + `controlnet_blocks.0.weight` → `flux1`, subtype `flux_xlabs`; diffusers FLUX `controlnet_x_embedder.weight` + `transformer_blocks.0.attn.to_q.weight` → `flux1`, subtype `flux_diffusers` (capability `modes` with `controlnet_mode_embedder.weight`). Prefixes `control_model.` / `controlnet.` optional. Other families are listed unsupported. Rules run before the checkpoint and transformer rules |
| IP-Adapter | `ip_adapter.1.to_k_ip.weight` with 2048 inputs + `image_proj.proj.weight` → `sdxl_base`, + `image_proj.latents` and `image_proj.proj_in.weight` → `sdxl_plus` (arch `sdxl`); XLabs `double_blocks.0.processor.ip_adapter_double_stream_k_proj.weight` + `ip_adapter_proj_model.*` → `flux1`, `flux_xlabs` |
| InstantID adapter | the SDXL plus layout with `image_proj.proj_in.weight` taking 512 inputs (a face embedding) → `identity_adapter`, arch `sdxl`, subtype `instantid` |
| CLIP vision | `vision_model.encoder.layers.0.self_attn.q_proj.weight` + `visual_projection.weight`; subtype by hidden width `vit_h` 1280, `vit_l` 1024, `vit_g` 1664, `vit_b` 768 (checked before the text-encoder rules: a full CLIP file has both towers) |
| annotator | Depth Anything V2: `backbone.embeddings.patch_embeddings.projection.weight` + `neck.`/`head.` (Hugging Face layout) or `pretrained.blocks.0.attn.qkv.weight` + `depth_head.`; `.onnx` and pickles under `annotators/`: kind from the folder, subtype from the name (`dwpose_det` for a `det` or `yolo*` stem, `dwpose_pose` for a `pose` stem or a pose model in a `*pose*` folder; `hed`, `lineart_coarse`, `lineart` by stem; else unset) |
| detector (ultralytics, pickle) | kind `detector` from the folder hint, `subtype` `bbox` or `segm` from the folder (`ultralytics/bbox`, `ultralytics/segm`); one type `ModelFile<detector>`, the subtype is a registry attribute shown as a badge |
| plugin rule | `PluginManifest.model_rules` ([plugin-manifest.md §2](plugin-manifest.md)): a rule whose tensors (and shapes) are all present gives kind, arch, subtype and capabilities (a `lora` rule only for a file with adapter tensors), with the rule `plugin <name>: <description>`. Every matching rule counts, see "More than one answer" below |
| Wan transformers | rules of the core pack (`families/wan/rules.py`), first match wins: the networks with branches of their own (Animate, S2V, InfiniteTalk, HuMo, SCAIL-2, VACE, Fun) before the plain ones. `subtype` is the variant: `t2v1_3b` and `t2v14b` by width, `i2v14b` by its CLIP projection, `flf2v14b` by its position table, `a14b_i2v` (36 input channels without a CLIP projection), `ti2v5b`. By file name only: `a14b_t2v` and `vace_a14b` (`wan2.2`, `a14b`, `high_noise`, `low_noise`), `magref14b`, `fun14b`. The `arch` stays `wan21` or `wan22`, so wires between variants fit |
| anything else | kind from folder hint, `arch: None`, `unsupported: "<fingerprint>"`: tensor count, dominant dtype and the two most common tensor-name patterns (digits collapsed), never a file name |

**More than one answer.** The index keeps each kind and architecture the rules (and a declared download) give a file: one
entry, the others in `detected.also`. First is Graft's own rule, then the plugins' in name order and the order of their rules;
among plugins, a rule that names a child architecture goes before its family (`wan22.relayvsr` before `wan22`).

- **A workflow keeps what it saved.** A `ModelRef` means the saved `arch` when the file has it, whatever comes first, so a rule
  of a later Graft or plugin never changes a workflow that works.
- **Without a saved `arch`** (written by hand or by an agent), the loader decides: what fits its input and its type variable, of those
  what its own plugin calls the file, then the order above. An open slot fills the same way and saves what it took.
- **Pickers** and `graft models list --kind` list the file under each. Left out are a family beside its own child, and what a later
  rule of the same source says, because the first rule of a source is the right one; a workflow that saved one of those keeps it.

Two cases that community model folders present and the rules must handle:

- **Non-SDXL files in checkpoint folders.** Community checkpoint folders may contain a UNet-only DiT model of
  another family (keys like `blocks.N.adaln_modulation_*`). It matches no SDXL rule and is listed as
  unsupported, never offered as SDXL; loaders refuse it with a clear message.
- **"Decoder-only" VAEs are of two kinds.** Some community files marketed as decoder-only still carry
  a full key set (a stock encoder plus a fine-tuned decoder); others truly lack `encoder.*`. The
  loader handles both; capability `encoder` is set only when the file can really encode (rule above), and
  `VAEEncode.vae` declares `requires: ["encoder"]`, so wiring a truly decoder-only VAE into an
  encode is a compile-time error (`vae.no_encoder`) instead of random encoder weights.

Detection details. The dominant dtype is the one holding most parameters; a GGUF `general.file_type`
only refines a K-quant name (`Q4_K` → `Q4_K_S`) when the tensors agree. A GGUF file with no `general.*` metadata is read from its tensor table alone. The header decides the kind;
the folder hint (ComfyUI layout: `checkpoints`, `diffusion_models`/`unet`, `vae`, `loras`, `clip`/`text_encoders`,
`upscale_models`, `sams`, `ultralytics/bbox|segm`, `luts`, `controlnet`, `ipadapter`, `clip_vision`,
`annotators` → `annotator`) decides it for pickles, `.cube` files and files no
rule recognises, so a FLUX transformer in a `checkpoints` folder is a `diffusion_model` (never offered as a
checkpoint) while an unrecognised file there stays kind `checkpoint` and unsupported. A header that is
damaged or cut short (an interrupted download) yields `unsupported` with the reason instead of failing
the scan. Header reads are bounded (safetensors headers over 100 MiB, GGUF counts and strings beyond sane
limits, tensor offsets past the end of the file are refused). Hidden files and folders (`.cache`, download
locks) are never indexed. The persisted index records the detection rule version, so a rule change
re-detects every file while keeping the hashes; it is written atomically and readable by its owner only.

### 6a. Model folders

A model folder entry (`FileFormat::Folder`, `ModelEntry.folder`: file count, shard count, sub-model
folders, the `config.json` `model_type · architectures[0]` or pipeline `_class_name`) has:

- **size**: the sum of its files; **stamp**: (total size, newest file mtime), so any change re-detects it.
- **content hash**: SHA-256 over the lines `"<sha256>  <relative path>\n"` of every non-hidden file, sorted
  by path (the `sha256sum` listing of the folder). It is computed on the background hashing thread like a
  file's (hashes of shards already indexed as files are reused). A plugin declaration lists every file's
  sha256, so the hash of a declared folder is known before it is downloaded.
- **detection**: plugin folder rules (`model_rules` with `folder: true`, plugin-manifest.md §2) see the
  folder's `config.json` (else `model_index.json`), its file list, and the tensors of every safetensors and
  GGUF shard as one header (names in a sub-model folder carry its path: `text_encoder/…`). No built-in node
  loads folders, so without a matching rule a folder a plugin declares takes that declaration's kind and arch
  (rule `declared by plugin <p>: <id>`); anything else gets the folder hint's kind (else `folder`) and
  `unsupported`: "model folder (<config>, N shards, M tensors) that no plugin rule recognises". A shard whose
  header cannot be read (an unfinished copy) makes the folder unsupported with that reason. An unsupported
  folder that holds a recognised weights file (a diffusers-layout ControlNet, a CLIP vision folder) is not
  listed: that file is its one entry.
- Sub-model folders inside a model folder are part of it, never listed as folders of their own. Hidden files
  and folders (unfinished downloads) are never part of a folder.

Hashing: SHA-256 (interoperable with community hashes) on a background thread, cached by
`(path, size, mtime)` in the persisted index, so large files are hashed once. A run that needs an
unhashed file hashes it first (node activity `hash`). The hashes of files that vanished stay in the index, unlisted
(`gone`: 90 days, at most 20,000 files), and are taken again when path, size and time are the same: a drive that was
away is not read anew. A model folder that is not there is looked for every 30 s, then scanned and watched.
