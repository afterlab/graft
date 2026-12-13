//! Windows: the shell's file dialog (IFileOpenDialog / IFileSaveDialog) with file-type filters, owned
//! by the Graft window. It runs on a thread of its own with COM set up, so the window keeps pumping
//! messages while the dialog is open. An error means the dialog could not be created; the caller then
//! falls back to GPUI's prompt.

use gpui_kit::*;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use std::path::{Path, PathBuf};
use windows::Win32::Foundation::{ERROR_CANCELLED, HWND};
use windows::Win32::System::Com::{
    CLSCTX_ALL, COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoCreateInstance, CoInitializeEx,
    CoTaskMemFree, CoUninitialize,
};
use windows::Win32::UI::Shell::Common::COMDLG_FILTERSPEC;
use windows::Win32::UI::Shell::{
    FOS_ALLOWMULTISELECT, FOS_FILEMUSTEXIST, FOS_OVERWRITEPROMPT, FileOpenDialog, FileSaveDialog,
    IFileDialog, IFileOpenDialog, IFileSaveDialog, IShellItem, SHCreateItemFromParsingName,
    SIGDN_FILESYSPATH,
};
use windows::core::{HRESULT, HSTRING, PCWSTR};

use super::{Filter, Purpose};

/// The window's HWND as a number (an HWND cannot cross threads).
fn owner(window: Option<AnyWindowHandle>, cx: &mut AsyncApp) -> Option<isize> {
    cx.update_window(
        window?,
        |_, window, _| match HasWindowHandle::window_handle(window).ok()?.as_raw() {
            RawWindowHandle::Win32(h) => Some(h.hwnd.get()),
            _ => None,
        },
    )
    .ok()
    .flatten()
}

/// Runs `dialog` on a thread of its own with COM initialised there; resolves its result.
async fn on_dialog_thread<T: Send + 'static>(
    dialog: impl FnOnce() -> anyhow::Result<T> + Send + 'static,
) -> anyhow::Result<T> {
    let (tx, rx) = async_channel::bounded(1);
    std::thread::Builder::new()
        .name("graft-file-dialog".into())
        .spawn(move || {
            // SAFETY: COM is initialised and released on this thread, around the dialog only.
            let init =
                unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) };
            let result = if init.is_ok() {
                dialog()
            } else {
                Err(windows::core::Error::from(init).into())
            };
            if init.is_ok() {
                unsafe { CoUninitialize() };
            }
            tx.send_blocking(result).ok();
        })?;
    rx.recv().await?
}

/// Sets the file-type list; the first entry is selected. Windows writes "every file" as `*.*`.
fn set_types(dialog: &IFileDialog, filters: &[Filter]) -> windows::core::Result<()> {
    let names: Vec<HSTRING> = filters
        .iter()
        .map(|f| HSTRING::from(f.label.as_str()))
        .collect();
    let specs: Vec<HSTRING> = filters
        .iter()
        .map(|f| {
            HSTRING::from(
                f.globs
                    .iter()
                    .map(|g| if g == "*" { "*.*" } else { g.as_str() })
                    .collect::<Vec<_>>()
                    .join(";"),
            )
        })
        .collect();
    let types: Vec<COMDLG_FILTERSPEC> = names
        .iter()
        .zip(&specs)
        .map(|(n, s)| COMDLG_FILTERSPEC {
            pszName: PCWSTR(n.as_ptr()),
            pszSpec: PCWSTR(s.as_ptr()),
        })
        .collect();
    // SAFETY: the strings the specs point to live until the end of this function; the dialog copies them.
    unsafe {
        dialog.SetFileTypes(&types)?;
        dialog.SetFileTypeIndex(1)
    }
}

/// Shows the dialog; `false` when the user cancelled it.
fn show(dialog: &IFileDialog, owner: Option<isize>) -> windows::core::Result<bool> {
    // SAFETY: `owner` is the live Graft window (or none).
    match unsafe { dialog.Show(owner.map(|h| HWND(h as *mut _))) } {
        Ok(()) => Ok(true),
        Err(e) if e.code() == HRESULT::from_win32(ERROR_CANCELLED.0) => Ok(false),
        Err(e) => Err(e),
    }
}

/// Opens the dialog in `dir` (an absolute folder); a folder the shell cannot parse is left out.
fn start_in(dialog: &IFileDialog, dir: &Path) {
    if !dir.is_absolute() {
        return;
    }
    // SAFETY: plain COM calls on the dialog thread.
    unsafe {
        if let Ok(folder) =
            SHCreateItemFromParsingName::<_, _, IShellItem>(&HSTRING::from(dir.as_os_str()), None)
        {
            dialog.SetFolder(&folder).ok();
        }
    }
}

fn path_of(item: &IShellItem) -> anyhow::Result<PathBuf> {
    // SAFETY: the name is allocated by the shell and freed here once copied.
    unsafe {
        let name = item.GetDisplayName(SIGDN_FILESYSPATH)?;
        let text = name.to_string();
        CoTaskMemFree(Some(name.0 as _));
        Ok(PathBuf::from(text?))
    }
}

pub(super) async fn open(
    purpose: Purpose,
    multiple: bool,
    dir: &Path,
    window: Option<AnyWindowHandle>,
    cx: &mut AsyncApp,
) -> anyhow::Result<Option<Vec<PathBuf>>> {
    let owner = owner(window, cx);
    let (filters, title, dir) = (purpose.filters(), purpose.title(), dir.to_path_buf());
    on_dialog_thread(move || {
        // SAFETY: plain COM calls on the dialog thread.
        let dialog: IFileOpenDialog =
            unsafe { CoCreateInstance(&FileOpenDialog, None, CLSCTX_ALL)? };
        unsafe {
            let mut options = dialog.GetOptions()? | FOS_FILEMUSTEXIST;
            if multiple {
                options |= FOS_ALLOWMULTISELECT;
            }
            dialog.SetOptions(options)?;
            dialog.SetTitle(&HSTRING::from(title))?;
        }
        start_in(&dialog, &dir);
        set_types(&dialog, &filters)?;
        if !show(&dialog, owner)? {
            return Ok(None);
        }
        let results = unsafe { dialog.GetResults()? };
        let mut paths = Vec::new();
        for i in 0..unsafe { results.GetCount()? } {
            paths.push(path_of(&unsafe { results.GetItemAt(i)? })?);
        }
        Ok(Some(paths).filter(|p| !p.is_empty()))
    })
    .await
}

pub(super) async fn save(
    purpose: Purpose,
    dir: &Path,
    name: &str,
    window: Option<AnyWindowHandle>,
    cx: &mut AsyncApp,
) -> anyhow::Result<Option<PathBuf>> {
    let owner = owner(window, cx);
    let (filters, title, ext) = (purpose.filters(), purpose.title(), purpose.extension());
    let (dir, name) = (dir.to_path_buf(), name.to_owned());
    on_dialog_thread(move || {
        // SAFETY: plain COM calls on the dialog thread.
        let dialog: IFileSaveDialog =
            unsafe { CoCreateInstance(&FileSaveDialog, None, CLSCTX_ALL)? };
        unsafe {
            dialog.SetOptions(dialog.GetOptions()? | FOS_OVERWRITEPROMPT)?;
            dialog.SetTitle(&HSTRING::from(title))?;
            // A name typed without an extension gets the selected type's (`.graft` for a workflow).
            dialog.SetDefaultExtension(&HSTRING::from(ext))?;
            dialog.SetFileName(&HSTRING::from(name.as_str()))?;
        }
        start_in(&dialog, &dir);
        set_types(&dialog, &filters)?;
        if !show(&dialog, owner)? {
            return Ok(None);
        }
        Ok(Some(path_of(&unsafe { dialog.GetResult()? })?))
    })
    .await
}
