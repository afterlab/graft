//! Importers (lane UIQ): settings other tools write into their images, ComfyUI workflows converted
//! into Graft graphs, and the canvas's image drop and paste (`canvas::{drop,paste}`).
//!
//! - `a1111`: the A1111 / Forge / Civitai "parameters" text.
//! - `exif`: where JPEG and WebP files keep that text.
//! - `comfy`: ComfyUI workflow and API JSON, as files, text or PNG chunks.
//! - `comfy_graph`: a ComfyUI workflow rebuilt with Graft nodes, with a report of what was not.
//! - `graph`: the Graft graph built from the settings for the matching family.
//!
//! Mounts: `install` runs once at start-up and `menu_items` adds rows to the menu named by the
//! section (`crate::mounts`).

pub(crate) mod a1111;
pub(crate) mod comfy;
pub(crate) mod comfy_graph;
pub(crate) mod exif;
pub(crate) mod graph;
mod spread;

use gpui_kit::*;
use graft_registry::models::{ModelEntry, ModelQuery, ModelRegistry};
use graft_types::{ModelRef, NodeTypeRef};
use serde_json::{Value, json};
use std::path::Path;

use crate::editor::Catalog;
use crate::mounts::Section;
use a1111::Params;
use graph::{Base, HiresPlan, Plan, Upscale};

/// `Params::version` of settings read from a ComfyUI file (A1111 writes "v1.10.1", Forge "f2.0.1...").
pub(crate) const COMFY: &str = "ComfyUI";

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

/// What an image carries besides its pixels.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Found {
    /// A Graft graph (opened by the shell as a workflow).
    Graft,
    Settings(Params),
    Comfy(comfy::ComfyDoc),
    Plain,
}

/// Extensions the canvas takes as images (what Load Image reads).
pub(crate) fn is_image_path(path: &Path) -> bool {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    matches!(
        ext.as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif" | "tif" | "tiff"
    )
}

fn from_png(meta: crate::viewer::png_meta::PngMeta) -> Found {
    if meta.graph.is_some() {
        return Found::Graft;
    }
    if let Some(p) = meta.parameters.as_deref().and_then(a1111::parse) {
        return Found::Settings(p);
    }
    match meta
        .comfy_workflow
        .as_deref()
        .and_then(comfy::recognise)
        .or_else(|| meta.comfy_prompt.as_deref().and_then(comfy::recognise))
    {
        Some(doc) => Found::Comfy(doc),
        None => Found::Plain,
    }
}

fn from_text(text: Option<String>) -> Found {
    text.as_deref()
        .and_then(a1111::parse)
        .map_or(Found::Plain, Found::Settings)
}

/// The metadata of the image file at 'path' (unreadable metadata reads as none).
pub(crate) fn inspect_file(path: &Path) -> Found {
    if let Ok(meta) = crate::viewer::png_meta::read_png_meta(path) {
        return from_png(meta);
    }
    let text = std::fs::File::open(path).ok().and_then(|f| {
        exif::settings_text(std::io::BufReader::new(f))
            .ok()
            .flatten()
    });
    from_text(text)
}

/// The ComfyUI workflow in the file at 'path': a .json of its editor or its API, or a picture made with it.
pub(crate) fn comfy_in(path: &Path) -> Option<comfy::ComfyDoc> {
    match is_image_path(path) {
        true => match inspect_file(path) {
            Found::Comfy(doc) => Some(doc),
            _ => None,
        },
        false => comfy::recognise_file(path),
    }
}

/// The same for image bytes (a pasted image).
pub(crate) fn inspect_bytes(bytes: &[u8]) -> Found {
    if let Ok(meta) = crate::viewer::png_meta::read_png_meta_bytes(bytes) {
        return from_png(meta);
    }
    from_text(
        exif::settings_text(std::io::Cursor::new(bytes))
            .ok()
            .flatten(),
    )
}

/// A ComfyUI workflow rebuilt as a Graft graph, with what could not be carried over.
pub(crate) struct ComfyImported {
    pub doc: graft_graph::GraphDoc,
    pub converted: usize,
    pub total: usize,
    pub report: Vec<String>,
}

/// The ComfyUI workflow 'doc' (from 'source', a file name or "the clipboard") converted with the
/// installed nodes; model files are looked up in the registry.
pub(crate) fn import_comfy(
    doc: &comfy::ComfyDoc,
    source: &str,
    catalog: &std::sync::Arc<Catalog>,
    models: Option<&ModelRegistry>,
) -> Result<ComfyImported, String> {
    let types: Vec<comfy_graph::NodeType> = catalog
        .entries()
        .iter()
        .filter_map(|e| {
            Some(comfy_graph::NodeType {
                ty: e.ty.to_string(),
                spec: serde_json::to_value(&e.spec).ok()?,
            })
        })
        .collect();
    let model = |kind: &str, name: &str| {
        find_model(models, &[kind], name, None).map(|e| comfy_graph::ModelHit {
            arch: e.exact_arch(),
            reference: ref_of(&e),
        })
    };
    let env = comfy_graph::Env {
        types: &types,
        model: &model,
    };
    let c = comfy_graph::convert(&doc.value, source, &env)?;
    let mut doc = graft_graph::GraphDoc::load(&c.graph.to_string()).map_err(|e| e.to_string())?;
    spread::spread(&mut doc, catalog);
    Ok(ComfyImported {
        doc,
        converted: c.converted,
        total: c.total,
        report: c.report,
    })
}

pub(crate) fn file_label(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    )
}

/// A graph built from imported settings, with what could not be carried over.
pub(crate) struct Imported {
    pub doc: graft_graph::GraphDoc,
    pub family: String,
    pub notes: Vec<String>,
}

/// The full type ref of node 'id', graft.core's first.
fn type_of(catalog: &Catalog, id: &str) -> Option<String> {
    let core = |e: &&crate::editor::Entry| matches!(&e.ty, NodeTypeRef::Plugin { plugin, .. } if plugin.as_str() == "graft.core");
    let all = catalog.entries();
    all.iter()
        .filter(|e| e.spec.id == id)
        .find(core)
        .or_else(|| all.iter().find(|e| e.spec.id == id))
        .map(|e| e.ty.to_string())
}

fn choices(catalog: &Catalog, id: &str, port: &str) -> Vec<String> {
    catalog
        .entries()
        .iter()
        .find(|e| e.spec.id == id)
        .and_then(|e| e.spec.inputs.iter().find(|i| i.name.as_str() == port))
        .map(|i| i.constraints.choices.clone())
        .unwrap_or_default()
}

/// The first wanted id the node offers; when none, 'fallback' (or the first choice).
fn pick(offered: &[String], wanted: &[&str], fallback: &str) -> (String, bool) {
    if offered.is_empty() {
        return (
            wanted.first().copied().unwrap_or(fallback).to_owned(),
            !wanted.is_empty(),
        );
    }
    if let Some(w) = wanted.iter().find(|w| offered.iter().any(|o| o == *w)) {
        return ((*w).to_owned(), wanted.first() == Some(w));
    }
    let f = if offered.iter().any(|o| o == fallback) {
        fallback.to_owned()
    } else {
        offered[0].clone()
    };
    (f, false)
}

fn stem(name: &str) -> &str {
    let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
    file.rsplit_once('.').map_or(file, |(s, _)| s)
}

/// An installed model of one of 'kinds' named 'name' (file stem, any case, with or without the
/// extension), or whose SHA-256 starts with 'hash' (A1111's short hash is its first 10 digits).
fn find_model(
    models: Option<&ModelRegistry>,
    kinds: &[&str],
    name: &str,
    hash: Option<&str>,
) -> Option<ModelEntry> {
    let files = models?.list(&ModelQuery::default());
    let list: Vec<ModelEntry> = files.iter().flat_map(ModelEntry::roles).collect();
    let of_kind = |e: &&ModelEntry| kinds.contains(&e.detected.kind.as_str());
    if let Some(h) = hash.filter(|h| h.len() >= 8 && h.chars().all(|c| c.is_ascii_hexdigit()))
        && let Some(e) = list.iter().filter(of_kind).find(|e| {
            e.sha256
                .as_ref()
                .is_some_and(|s| s.as_str().to_ascii_lowercase().starts_with(h))
        })
    {
        return Some(e.clone());
    }
    let want = stem(name.trim());
    list.iter()
        .filter(of_kind)
        .find(|e| stem(&e.name).eq_ignore_ascii_case(want))
        .cloned()
}

fn ref_of(e: &ModelEntry) -> Value {
    let r = ModelRef {
        sha256: e.sha256.clone(),
        name: e.name.clone(),
        kind: e.detected.kind.clone(),
        arch: e.detected.arch.clone(),
        size: Some(e.size),
        folder: e.is_folder(),
        sources: Vec::new(),
    };
    serde_json::to_value(r).unwrap_or(Value::Null)
}

/// A reference to a model that is not installed: its file name, so the missing-model list names it.
fn named_ref(name: &str, kind: &str, arch: Option<&str>) -> Value {
    let file = if Path::new(name).extension().is_some() {
        name.to_owned()
    } else {
        format!("{name}.safetensors")
    };
    let mut v = json!({ "name": file, "kind": kind });
    if let Some(a) = arch {
        v["arch"] = json!(a);
    }
    v
}

fn any_ref(kind: &str, arch: &str) -> Value {
    json!({ "name": "*", "kind": kind, "arch": arch })
}

fn family_label(arch: &str) -> String {
    match arch {
        a if a.starts_with("flux1.schnell") => "FLUX.1 schnell".into(),
        a if a.starts_with("flux1") => "FLUX.1".into(),
        a if a.starts_with("sdxl") => "SDXL".into(),
        "sd15" => "SD 1.5".into(),
        a => a.to_owned(),
    }
}

/// The family when the model file is not installed: name hints, Forge's FLUX.1 guidance, then the size.
fn guess_arch(p: &Params) -> String {
    let name = p.model.as_deref().unwrap_or("").to_ascii_lowercase();
    if p.distilled_cfg.is_some() || name.contains("flux") {
        return if name.contains("schnell") {
            "flux1.schnell"
        } else {
            "flux1.dev"
        }
        .into();
    }
    if ["xl", "pony", "illustrious", "noob"]
        .iter()
        .any(|h| name.contains(h))
    {
        return "sdxl".into();
    }
    if ["sd15", "sd1.5", "v1-5", "1.5"]
        .iter()
        .any(|h| name.contains(h))
    {
        return "sd15".into();
    }
    let (w, h) = p.size.unwrap_or((512, 512));
    if u64::from(w) * u64::from(h) >= 700_000 {
        "sdxl"
    } else {
        "sd15"
    }
    .into()
}

/// The checkpoint loader and text encoder for 'arch', by the types the installed nodes declare:
/// the encoder takes 'Clip<family>' and a text; the loader reads a checkpoint file into model, CLIP
/// and VAE (one naming the arch in its outputs first, then LoadCheckpoint).
fn checkpoint_nodes(catalog: &Catalog, arch: &str) -> Option<(String, String, bool)> {
    let fits = |ty: &str, ctor: &str| {
        ty.strip_prefix(ctor)
            .and_then(|t| t.strip_prefix('<'))
            .and_then(|t| t.strip_suffix('>'))
            .is_some_and(|f| arch == f || arch.starts_with(&format!("{f}.")))
    };
    let entries = catalog.entries();
    let encoder = entries
        .iter()
        .filter(|e| {
            e.spec
                .inputs
                .iter()
                .any(|i| i.name.as_str() == "clip" && fits(&i.ty.to_string(), "Clip"))
                && e.spec.inputs.iter().any(|i| i.name.as_str() == "text")
        })
        .min_by_key(|e| !e.spec.category.starts_with("conditioning"))?;
    let sizes = ["width", "height", "target_width", "target_height"]
        .iter()
        .all(|n| encoder.spec.inputs.iter().any(|i| i.name.as_str() == *n));
    let loaders: Vec<_> = entries
        .iter()
        .filter(|e| {
            e.spec
                .inputs
                .iter()
                .any(|i| i.ty.to_string() == "ModelFile<checkpoint>")
                && ["model", "clip", "vae"]
                    .iter()
                    .all(|o| e.spec.outputs.iter().any(|p| p.name.as_str() == *o))
        })
        .collect();
    let loader = loaders
        .iter()
        .find(|e| {
            e.spec
                .outputs
                .iter()
                .any(|o| fits(&o.ty.to_string(), "Model"))
        })
        .or_else(|| loaders.iter().find(|e| e.spec.id == "LoadCheckpoint"))
        .or_else(|| loaders.first())?;
    Some((loader.ty.to_string(), encoder.ty.to_string(), sizes))
}

fn round8(v: f64) -> u32 {
    ((v / 8.0).round() as u32).max(8) * 8
}

/// A Graft graph for the settings 'p' (from 'source', a file name or "the clipboard"), for the family
/// of its model: the installed file when the registry has it, else a guess, said in the notes.
pub(crate) fn import_settings(
    p: &Params,
    source: &str,
    catalog: &Catalog,
    models: Option<&ModelRegistry>,
) -> Result<Imported, String> {
    let mut notes = Vec::new();
    let model_name = p.model.clone().unwrap_or_default();
    let entry = (!model_name.is_empty())
        .then(|| {
            find_model(
                models,
                &["checkpoint", "diffusion_model"],
                &model_name,
                p.model_hash.as_deref(),
            )
        })
        .flatten();
    let arch = match entry.as_ref().and_then(|e| e.detected.arch.clone()) {
        Some(a) => a.as_str().to_owned(),
        None => {
            let a = guess_arch(p);
            if model_name.is_empty() {
                notes.push(format!(
                    "The settings name no model; {} was assumed.",
                    family_label(&a)
                ));
            } else if entry.is_none() {
                notes.push(format!(
                    "Model {model_name} is not installed; it looks like {}.",
                    family_label(&a)
                ));
            }
            a
        }
    };
    let flux = arch.starts_with("flux1");

    let mut types = std::collections::BTreeMap::new();
    for id in graph::TYPES {
        if let Some(t) = type_of(catalog, id) {
            types.insert(*id, t);
        }
    }

    let base = if flux {
        let unet = match &entry {
            Some(e) if e.detected.kind.as_str() == "diffusion_model" => ref_of(e),
            Some(e) => {
                notes.push(format!("{} is a single-file FLUX checkpoint; the workflow loads a FLUX diffusion model file instead.", e.name));
                any_ref("diffusion_model", &arch)
            }
            None => named_ref(&model_name, "diffusion_model", Some(&arch)),
        };
        let module = |hint: &str, kind: &str| {
            p.modules
                .iter()
                .find(|m| m.to_ascii_lowercase().contains(hint))
                .and_then(|m| find_model(models, &[kind], m, None))
                .map(|e| ref_of(&e))
        };
        Base::Flux {
            unet: if model_name.is_empty() {
                any_ref("diffusion_model", &arch)
            } else {
                unet
            },
            clip_l: module("clip_l", "text_encoder")
                .unwrap_or_else(|| any_ref("text_encoder", "clip_l")),
            t5: module("t5", "text_encoder").unwrap_or_else(|| any_ref("text_encoder", "t5xxl")),
            vae: module("ae", "vae").unwrap_or_else(|| any_ref("vae", "flux1")),
            guidance: p.distilled_cfg.unwrap_or(3.5),
        }
    } else {
        let (loader, encoder, encoder_sizes) =
            checkpoint_nodes(catalog, &arch).ok_or_else(|| {
                format!(
                    "Graft has no text encoder node for {} models yet",
                    family_label(&arch)
                )
            })?;
        let ckpt = match &entry {
            Some(e) => ref_of(e),
            None if model_name.is_empty() => any_ref("checkpoint", &arch),
            None => named_ref(&model_name, "checkpoint", Some(&arch)),
        };
        Base::Checkpoint {
            loader,
            encoder,
            encoder_sizes,
            ckpt,
            clip_skip: p.clip_skip,
        }
    };
    if !flux && p.clip_skip.is_some_and(|s| s > 1) && !types.contains_key("ClipSetLastLayer") {
        notes.push("Clip skip was not applied (no ClipSetLastLayer node).".into());
    }

    // Sampler and schedule from the choices the Sampler node offers.
    let a_sampler = p.sampler.clone().unwrap_or_else(|| "Euler".into());
    let (wanted, implied) = a1111::sampler_ids(&a_sampler);
    let sampler_choices = choices(catalog, "Sampler", "sampler");
    // A ComfyUI file names the sampler by the id Graft uses too ("dpmpp_2m").
    let (sampler, exact) = if wanted.is_empty() && sampler_choices.contains(&a_sampler) {
        (a_sampler.clone(), true)
    } else {
        pick(&sampler_choices, &wanted, "euler")
    };
    if !exact {
        notes.push(format!(
            "Sampler {a_sampler} has no exact Graft match; {sampler} is used."
        ));
    }
    let schedule = p.schedule.clone().or_else(|| implied.map(|s| s.to_owned()));
    let wanted = a1111::scheduler_ids(schedule.as_deref(), &sampler);
    let scheduler_choices = choices(catalog, "Sampler", "scheduler");
    let (scheduler, exact) = match schedule.as_ref() {
        Some(s) if scheduler_choices.contains(s) => (s.clone(), true),
        _ => pick(&scheduler_choices, &wanted, "normal"),
    };
    if !exact && let Some(s) = &schedule {
        notes.push(format!(
            "Schedule {s} has no exact Graft match; {scheduler} is used."
        ));
    }

    // Latent arch and size preset.
    let arch_choices = choices(catalog, "EmptyLatent", "arch");
    let latent_arch = arch_choices
        .iter()
        .filter(|c| arch == **c || arch.starts_with(&format!("{c}.")))
        .max_by_key(|c| c.len())
        .cloned()
        .or_else(|| {
            arch_choices.is_empty().then(|| {
                if flux {
                    "flux1".to_owned()
                } else {
                    arch.clone()
                }
            })
        })
        .ok_or_else(|| {
            format!(
                "Graft has no empty latent for {} models yet",
                family_label(&arch)
            )
        })?;
    let (w, h) = p.size.unwrap_or((1024, 1024));
    let size = format!("{w}x{h}");
    let preset = if choices(catalog, "EmptyLatent", "preset").contains(&size) {
        size
    } else {
        "custom".to_owned()
    };

    // LoRAs and VAE.
    let mut loras = Vec::new();
    for tag in &p.loras {
        let lora = match find_model(models, &["lora"], &tag.name, None) {
            Some(e) => ref_of(&e),
            None => {
                notes.push(format!("LoRA {} is not installed.", tag.name));
                named_ref(&tag.name, "lora", None)
            }
        };
        loras.push((lora, tag.unet, tag.te));
    }
    let vae = match p
        .vae
        .as_deref()
        .filter(|v| !flux && !matches!(*v, "" | "None" | "Automatic"))
    {
        Some(name) => match find_model(models, &["vae"], name, None) {
            Some(e) => Some(ref_of(&e)),
            None => {
                notes.push(format!(
                    "VAE {name} is not installed; the checkpoint's own VAE is used."
                ));
                None
            }
        },
        None => None,
    };

    // Hires pass or image to image.
    let steps = p.steps.unwrap_or(20);
    let hires = p.hires.as_ref().map(|hr| {
        let size = hr.resize.unwrap_or((round8(f64::from(w) * hr.scale), round8(f64::from(h) * hr.scale)));
        let methods = choices(catalog, "LatentUpscale", "method");
        let latent = |name: &str| {
            let n = name.to_ascii_lowercase();
            let want = if n.contains("nearest") { "nearest" } else if n.contains("bicubic") { "bicubic" } else { "bilinear" };
            Upscale::Latent(pick(&methods, &[want], "bicubic").0)
        };
        let upscale = match hr.upscaler.as_deref() {
            None => latent("bilinear"),
            Some(u) if u.starts_with("Latent") => latent(u),
            Some(u) => match find_model(models, &["upscale"], u, None) {
                Some(e) => Upscale::Model(ref_of(&e)),
                None => {
                    notes.push(format!("Hires upscaler {u} is not installed; the hires pass upscales the latent."));
                    latent("bicubic")
                }
            },
        };
        HiresPlan { upscale, size, steps: hr.steps.unwrap_or(steps), denoise: p.denoise.unwrap_or(0.7) }
    });
    let img2img = (hires.is_none())
        .then_some(p.denoise)
        .flatten()
        .filter(|d| *d < 1.0);
    if img2img.is_some() {
        notes
            .push("These are image-to-image settings: pick the source image in Load Image.".into());
    }
    if !p.other.is_empty() {
        let keys: Vec<&str> = p.other.iter().map(|(k, _)| k.as_str()).collect();
        notes.push(format!("Not carried over: {}.", keys.join(", ")));
    }

    let from = match &p.version {
        Some(v) if v == COMFY => format!("{source} (ComfyUI)"),
        Some(v) if v.starts_with('f') => format!("{source} (Forge)"),
        Some(_) => format!("{source} (A1111)"),
        None => source.to_owned(),
    };
    let family = family_label(&arch);
    let mut description = format!("{family} settings imported from {from}.");
    for n in &notes {
        description.push(' ');
        description.push_str(n);
    }
    let title = format!("Settings of {}", stem(source));
    let plan = Plan {
        title,
        description,
        base,
        types,
        sampler,
        scheduler,
        latent_arch,
        preset,
        loras,
        vae,
        hires,
        img2img,
    };
    let json = graph::build(p, &plan)?;
    let doc = graft_graph::GraphDoc::load(&json.to_string()).map_err(|e| e.to_string())?;
    Ok(Imported { doc, family, notes })
}
