//! The canvas paste hook (C0-ui, SM21; lane UIQ fills it): Paste asks the clipboard for media before
//! it looks for Graft nodes. An image (copied from a browser or an image editor) is saved into the
//! inputs folder and becomes a Load Image node at the pointer; copied image files are taken like a
//! drop; A1111 / Forge / Civitai settings text ("Copy generation data") opens as a new workflow; a
//! copied ComfyUI workflow is explained.

use gpui_kit::*;

use super::view::CanvasView;
use crate::import::{self, a1111, comfy};

/// What Paste takes from the clipboard instead of Graft nodes.
#[allow(clippy::large_enum_variant)]
enum Media {
    Image(Image),
    Files(Vec<std::path::PathBuf>),
    Settings(a1111::Params),
    Comfy(comfy::ComfyDoc),
}

fn media(item: &ClipboardItem) -> Option<Media> {
    for entry in item.entries() {
        match entry {
            // SVG is not an image Load Image reads.
            ClipboardEntry::Image(img) if img.format != ImageFormat::Svg => {
                return Some(Media::Image(img.clone()));
            }
            ClipboardEntry::ExternalPaths(paths) => {
                let images: Vec<_> = paths
                    .paths()
                    .iter()
                    .filter(|p| import::is_image_path(p))
                    .cloned()
                    .collect();
                if !images.is_empty() {
                    return Some(Media::Files(images));
                }
            }
            _ => {}
        }
    }
    let text = item.text()?;
    // Graft nodes on the clipboard are the ordinary paste.
    if graft_graph::Fragment::from_json(&text).is_ok() {
        return None;
    }
    if let Some(p) = a1111::parse(&text) {
        return Some(Media::Settings(p));
    }
    comfy::recognise(&text).map(Media::Comfy)
}

impl CanvasView {
    /// Paste media from the system clipboard at the drop point; 'true' when it did, so Paste stops.
    pub(super) fn paste_media(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(found) = cx.read_from_clipboard().as_ref().and_then(media) else {
            return false;
        };
        let at = self.drop_point();
        match found {
            Media::Image(img) => {
                let file = super::drop::write_new(
                    &img.bytes,
                    &self.inputs_dir(),
                    "pasted",
                    img.format.extension(),
                );
                match file {
                    Ok(path) => self.add_load_images(&[path], at, cx),
                    Err(e) => self.notice(format!(
                        "Could not save the pasted image into the inputs folder: {e}"
                    )),
                }
            }
            Media::Files(paths) => self.take_images(paths, at, cx),
            Media::Settings(p) => self.open_settings(&p, "the clipboard", cx),
            Media::Comfy(doc) => {
                let msg = import::explain_comfy("The clipboard", &doc, self.editor.catalog());
                self.notice(msg);
            }
        }
        cx.notify();
        true
    }

    /// Whether the clipboard holds media Paste would take (the Paste row's enabled state).
    pub(super) fn clipboard_has_media(cx: &App) -> bool {
        cx.read_from_clipboard().as_ref().and_then(media).is_some()
    }
}
