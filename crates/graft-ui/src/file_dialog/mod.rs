//! File dialogs that list the file types Graft reads and writes. File > Open offers Graft workflows
//! (`.graft`, and the older names that still open), workflow bundles (`.zip`) and PNGs that carry a
//! workflow, then "All files"; Save As offers only Graft workflows (`<name>.graft`); the other dialogs end
//! with "All files". On Linux the desktop portal's file chooser draws the dialog, on Windows the shell's file
//! dialog. When neither can be shown (no portal running, another platform), GPUI's own prompt is used,
//! without filters.

use gpui_kit::*;
use graft_types::docfile;
use std::path::{Path, PathBuf};

#[cfg(target_os = "linux")]
mod portal;
#[cfg(target_os = "linux")]
use portal as native;
#[cfg(windows)]
mod win;
#[cfg(windows)]
use win as native;

/// What a dialog is for: it decides the title, the filters and the extension a saved file gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Purpose {
    /// File > Open and the start screen: workflows, bundles and PNGs with a workflow.
    OpenWorkflow,
    /// File > Import…: a ComfyUI workflow, or a picture that carries a workflow.
    Import,
    /// File > Save As: a workflow, `<name>.graft`.
    SaveWorkflow,
    /// File > Export Workflow: a bundle, `<name>.zip`.
    SaveBundle,
    /// The SVG viewer's Save as SVG.
    SaveSvg,
    /// The SVG viewer's Save as PNG.
    SavePng,
    /// The material viewer's Save all maps: `<name>.json`, the maps beside it.
    SaveMaterial,
    /// A loader node's file (Load image, Load video, ...): that kind's file types first.
    OpenMedia(crate::media::MediaKind),
    /// The Assistant's "Choose a file…": a language model the user has already.
    OpenLanguageModel,
    /// The Assistant's "Attach files".
    OpenAttachments,
    /// The splat viewer's Save as PLY or SPZ.
    SaveSplat { spz: bool },
    /// A copy of a result, whatever kind of file it is.
    SaveCopy,
    /// The files of an asset: any kind.
    AddAssetFiles,
    /// The same file of an asset, moved somewhere else ("Find file…").
    FindAssetFile,
    /// Assets somebody exported, or the card of a character.
    OpenAssets,
    /// Export of assets: `<name>.assets.zip`.
    SaveAssets,
}

/// The files most assets are made of; everything else is under All files.
const ASSET_FILES: &[&str] = &[
    "*.png", "*.jpg", "*.jpeg", "*.webp", "*.gif", "*.bmp", "*.tif", "*.tiff", "*.wav", "*.flac",
    "*.mp3", "*.ogg", "*.opus", "*.m4a", "*.mp4", "*.m4v", "*.webm", "*.mkv", "*.mov", "*.txt",
    "*.md",
];

/// What the Assistant's dialog lists first; other text files are under All files.
const ATTACHED: &[&str] = &[
    "*.png", "*.jpg", "*.jpeg", "*.webp", "*.gif", "*.bmp", "*.tif", "*.tiff", "*.txt", "*.md",
    "*.json", "*.csv", "*.py", "*.js", "*.ts", "*.rs", "*.toml", "*.yaml", "*.yml", "*.xml",
    "*.html", "*.css", "*.svg", "*.log",
];

/// One entry of a dialog's file-type list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Filter {
    pub label: String,
    /// Glob patterns such as `*.graft`; `*` matches every file.
    pub globs: Vec<String>,
}

fn filter(label: &str, globs: &[&str]) -> Filter {
    Filter {
        label: label.to_owned(),
        globs: globs.iter().map(|g| (*g).to_owned()).collect(),
    }
}

/// Graft workflows by every name that opens: `.graft` and the first releases' `.graft.json`.
fn workflows() -> Filter {
    let globs: Vec<String> = [docfile::SUFFIX, docfile::OLD_SUFFIX]
        .iter()
        .map(|s| format!("*{s}"))
        .collect();
    Filter {
        label: format!("Graft workflow ({})", globs.join(", ")),
        globs,
    }
}

/// The file types a loader of `kind` reads (`None`: any file).
fn media_filter(kind: crate::media::MediaKind) -> Option<Filter> {
    use crate::media::MediaKind::*;
    Some(match kind {
        Image | Mask => filter(
            "Images (*.png, *.jpg, *.jpeg, *.webp)",
            &["*.png", "*.jpg", "*.jpeg", "*.webp"],
        ),
        Video => filter(
            "Videos (*.mp4, *.webm, *.mkv, *.mov)",
            &["*.mp4", "*.m4v", "*.webm", "*.mkv", "*.mov"],
        ),
        Audio => filter(
            "Audio (*.wav, *.flac, *.mp3, *.ogg)",
            &["*.wav", "*.flac", "*.mp3", "*.ogg", "*.opus"],
        ),
        Text | Json => filter(
            "Text (*.txt, *.md, *.csv, *.json)",
            &["*.txt", "*.log", "*.md", "*.csv", "*.json"],
        ),
        Svg => filter("SVG (*.svg)", &["*.svg"]),
        Material => filter("Material (*.json)", &["*.json"]),
        _ => return None,
    })
}

impl Purpose {
    /// The filters in the order the dialog lists them; the first one is selected.
    pub(crate) fn filters(self) -> Vec<Filter> {
        let bundle = || filter("Workflow bundle (*.zip)", &["*.zip"]);
        let png = || filter("PNG with workflow (*.png)", &["*.png"]);
        let all = filter("All files", &["*"]);
        match self {
            Self::OpenWorkflow => vec![workflows(), bundle(), png(), all],
            // A workflow is always written as `.graft`, whatever older name it was opened by.
            Self::SaveWorkflow => vec![filter(
                &format!("Graft workflow (*{})", docfile::SUFFIX),
                &[&format!("*{}", docfile::SUFFIX)],
            )],
            Self::Import => vec![
                filter(
                    "ComfyUI workflow or picture (*.json, *.png)",
                    &["*.json", "*.png"],
                ),
                all,
            ],
            Self::SaveBundle => vec![bundle(), all],
            Self::SaveSvg => vec![filter("SVG (*.svg)", &["*.svg"]), all],
            Self::SavePng => vec![filter("PNG (*.png)", &["*.png"]), all],
            Self::SaveMaterial => vec![filter("Material (*.json)", &["*.json"]), all],
            Self::OpenMedia(kind) => media_filter(kind).into_iter().chain([all]).collect(),
            Self::SaveSplat { spz: false } => {
                vec![filter("Gaussian splat PLY (*.ply)", &["*.ply"])]
            }
            Self::SaveSplat { spz: true } => vec![filter("Gaussian splat SPZ (*.spz)", &["*.spz"])],
            Self::SaveCopy | Self::FindAssetFile => vec![all],
            Self::AddAssetFiles => {
                let mut known = filter("Pictures, sounds, videos and texts", ASSET_FILES);
                let loud = ASSET_FILES.iter().map(|g| g.to_uppercase());
                known.globs.extend(loud);
                vec![known, all]
            }
            Self::OpenAssets => vec![
                filter(
                    "Assets (*.assets.zip, character.json)",
                    &["*.assets.zip", "character.json"],
                ),
                all,
            ],
            Self::SaveAssets => vec![filter("Assets (*.assets.zip)", &["*.assets.zip"])],
            Self::OpenAttachments => {
                let mut read = filter("Pictures and text", ATTACHED);
                read.globs.extend(ATTACHED.iter().map(|g| g.to_uppercase()));
                vec![read, all]
            }
            Self::OpenLanguageModel => vec![
                filter(
                    "Language models (*.gguf, *.safetensors)",
                    &["*.gguf", "*.safetensors"],
                ),
                all,
            ],
        }
    }

    pub(crate) fn title(self) -> &'static str {
        match self {
            Self::OpenWorkflow => "Open Workflow",
            Self::Import => "Import a ComfyUI Workflow or a Picture",
            Self::SaveWorkflow => "Save Workflow As",
            Self::SaveBundle => "Export Workflow",
            Self::SaveSvg => "Save as SVG",
            Self::SavePng => "Save as PNG",
            Self::SaveMaterial => "Save Material",
            Self::OpenMedia(crate::media::MediaKind::Image) => "Choose an Image",
            Self::OpenMedia(crate::media::MediaKind::Video) => "Choose a Video",
            Self::OpenMedia(crate::media::MediaKind::Audio) => "Choose an Audio File",
            Self::OpenMedia(crate::media::MediaKind::Svg) => "Choose an SVG File",
            Self::OpenMedia(crate::media::MediaKind::Material) => "Choose a Material",
            Self::OpenMedia(_) => "Choose a File",
            Self::OpenLanguageModel => "Choose a Model",
            Self::OpenAttachments => "Attach Files",
            Self::SaveSplat { .. } => "Save Splat As",
            Self::SaveCopy => "Save a Copy",
            Self::AddAssetFiles => "Choose Files",
            Self::FindAssetFile => "Find the File",
            Self::OpenAssets => "Import Assets",
            Self::SaveAssets => "Export Assets",
        }
    }

    /// The extension (without the dot) a saved file gets when the name typed has none.
    pub(crate) fn extension(self) -> &'static str {
        match self {
            Self::SaveBundle => "zip",
            Self::SavePng => "png",
            Self::SaveSvg => "svg",
            Self::SaveMaterial => "json",
            Self::OpenMedia(_)
            | Self::OpenLanguageModel
            | Self::OpenAttachments
            | Self::Import
            | Self::AddAssetFiles
            | Self::FindAssetFile
            | Self::OpenAssets
            | Self::SaveCopy => "",
            Self::SaveAssets => "assets.zip",
            Self::SaveSplat { spz } => {
                if spz {
                    "spz"
                } else {
                    "ply"
                }
            }
            Self::OpenWorkflow | Self::SaveWorkflow => docfile::EXT,
        }
    }
}

/// Asks for files to open, starting in `dir`. Resolves `None` when the dialog was cancelled or could
/// not be shown.
#[cfg_attr(not(any(target_os = "linux", windows)), allow(unused_variables))]
pub(crate) fn open_files(
    purpose: Purpose,
    multiple: bool,
    dir: &Path,
    cx: &mut App,
) -> Task<Option<Vec<PathBuf>>> {
    let (dir, window) = (dir.to_path_buf(), cx.active_window());
    cx.spawn(async move |cx| {
        // A test answers the plain one; it never opens a dialog on the desktop it runs on.
        #[cfg(any(target_os = "linux", windows))]
        if !cfg!(test) {
            match native::open(purpose, multiple, &dir, window, cx).await {
                Ok(paths) => return paths,
                Err(e) => {
                    tracing::info!("no file dialog with filters ({e:#}); using the plain one")
                }
            }
        }
        let options = PathPromptOptions {
            files: true,
            directories: false,
            multiple,
            prompt: None,
        };
        match cx.update(|cx| cx.prompt_for_paths(options)).await {
            Ok(Ok(paths)) => paths,
            Ok(Err(e)) => {
                cx.update(|cx| say_none(&e, cx));
                None
            }
            Err(_) => None,
        }
    })
}

/// Asks where to save, starting in `dir` with `name` filled in. A name typed without an extension
/// gets the purpose's (`.graft` for a workflow). Resolves `None` when cancelled.
#[cfg_attr(not(any(target_os = "linux", windows)), allow(unused_variables))]
pub(crate) fn save_file(
    purpose: Purpose,
    dir: &Path,
    name: &str,
    cx: &mut App,
) -> Task<Option<PathBuf>> {
    let (dir, name, window) = (dir.to_path_buf(), name.to_owned(), cx.active_window());
    cx.spawn(async move |cx| {
        #[cfg(any(target_os = "linux", windows))]
        if !cfg!(test) {
            match native::save(purpose, &dir, &name, window, cx).await {
                Ok(path) => return path.map(|p| with_extension(p, purpose)),
                Err(e) => {
                    tracing::info!("no file dialog with filters ({e:#}); using the plain one")
                }
            }
        }
        match cx
            .update(|cx| cx.prompt_for_new_path(&dir, Some(&name)))
            .await
        {
            Ok(Ok(path)) => path.map(|p| with_extension(p, purpose)),
            Ok(Err(e)) => {
                cx.update(|cx| say_none(&e, cx));
                None
            }
            Err(_) => None,
        }
    })
}

/// Neither dialog came up: without a word a button would seem to do nothing.
fn say_none(why: &anyhow::Error, cx: &mut App) {
    tracing::warn!("no file dialog: {why:#}");
    let text = match cfg!(target_os = "linux") {
        true => {
            "The file dialog of your system did not open. Install or start its desktop portal (xdg-desktop-portal)."
        }
        false => "The file dialog of your system did not open.",
    };
    crate::snack::show(crate::bridge::Severity::Error, text, Vec::new(), cx);
}

fn with_extension(path: PathBuf, purpose: Purpose) -> PathBuf {
    if path.extension().is_some() {
        path
    } else {
        path.with_extension(purpose.extension())
    }
}
