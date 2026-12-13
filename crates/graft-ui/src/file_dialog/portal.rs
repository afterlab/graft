//! Linux: the desktop portal's file chooser (`org.freedesktop.portal.FileChooser`) with file-type
//! filters, parented to the Graft window. An error means the portal could not be reached; the caller
//! then falls back to GPUI's prompt.

use ashpd::WindowIdentifier;
use ashpd::desktop::file_chooser::{FileFilter, OpenFileRequest, SaveFileRequest, SelectedFiles};
use gpui_kit::*;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use std::path::{Path, PathBuf};

use super::{Filter, Purpose};

fn to_portal(filter: &Filter) -> FileFilter {
    filter
        .globs
        .iter()
        .fold(FileFilter::new(&filter.label), |f, glob| f.glob(glob))
}

/// The portal's handle for the window the dialog belongs to (Wayland or X11), when there is one.
async fn parent(window: Option<AnyWindowHandle>, cx: &mut AsyncApp) -> Option<WindowIdentifier> {
    let handles = cx
        .update_window(window?, |_, window, _| {
            let w = HasWindowHandle::window_handle(window).ok()?.as_raw();
            let d = HasDisplayHandle::display_handle(window).ok()?.as_raw();
            Some((w, d))
        })
        .ok()??;
    match handles {
        // SAFETY: the surface and the display come from the live GPUI window and its connection,
        // which outlive the dialog request.
        (RawWindowHandle::Wayland(w), RawDisplayHandle::Wayland(d)) => unsafe {
            WindowIdentifier::from_wayland_raw(w.surface.as_ptr(), d.display.as_ptr()).await
        },
        (RawWindowHandle::Xlib(x), _) => Some(WindowIdentifier::from_xid(x.window)),
        (RawWindowHandle::Xcb(x), _) => Some(WindowIdentifier::from_xid(x.window.get().into())),
        _ => None,
    }
}

/// The files picked; `None` when the dialog was cancelled or failed after it was shown.
fn picked(response: ashpd::Result<SelectedFiles>) -> Option<Vec<PathBuf>> {
    match response {
        Ok(files) => Some(
            files
                .uris()
                .iter()
                .filter_map(|uri| url::Url::parse(uri.as_str()).ok())
                .filter_map(|uri| uri.to_file_path().ok())
                .collect(),
        ),
        Err(ashpd::Error::Response(_)) => None,
        Err(e) => {
            tracing::warn!("the file dialog failed: {e}");
            None
        }
    }
}

pub(super) async fn open(
    purpose: Purpose,
    multiple: bool,
    dir: &Path,
    window: Option<AnyWindowHandle>,
    cx: &mut AsyncApp,
) -> anyhow::Result<Option<Vec<PathBuf>>> {
    let filters = purpose.filters();
    let request = OpenFileRequest::default()
        .identifier(parent(window, cx).await)
        .modal(true)
        .title(purpose.title())
        .multiple(multiple)
        .current_folder(dir)?
        .filters(filters.iter().map(to_portal))
        .current_filter(filters.first().map(to_portal))
        .send()
        .await?;
    Ok(picked(request.response()).filter(|paths| !paths.is_empty()))
}

pub(super) async fn save(
    purpose: Purpose,
    dir: &Path,
    name: &str,
    window: Option<AnyWindowHandle>,
    cx: &mut AsyncApp,
) -> anyhow::Result<Option<PathBuf>> {
    let filters = purpose.filters();
    let request = SaveFileRequest::default()
        .identifier(parent(window, cx).await)
        .modal(true)
        .title(purpose.title())
        .current_folder(dir)?
        .current_name(name)
        .filters(filters.iter().map(to_portal))
        .current_filter(filters.first().map(to_portal))
        .send()
        .await?;
    Ok(picked(request.response()).and_then(|paths| paths.into_iter().next()))
}
