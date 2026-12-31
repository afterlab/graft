//! Copy Image and Copy File Path. The picture goes to the clipboard as a plain PNG, without the workflow a Graft file
//! carries. The window library writes pictures on Windows and macOS only: on Linux the desktop's own clipboard program
//! takes them (wl-copy, or xclip under X11).

use gpui_kit::*;
use std::path::{Path, PathBuf};

use crate::bridge::Severity;
use crate::snack::{self, Action};

pub fn copy_paths(paths: &[PathBuf], cx: &mut App) {
    let lines: Vec<String> = paths.iter().map(|p| graft_types::fs_util::canonicalize(p).unwrap_or_else(|_| p.clone()).display().to_string()).collect();
    cx.write_to_clipboard(ClipboardItem::new_string(lines.join("\n")));
    let said = if lines.len() == 1 { "Copied the file path.".to_owned() } else { format!("Copied {} file paths.", lines.len()) };
    snack::show(Severity::Info, said, Vec::new(), cx);
}

fn png_of(path: &Path) -> Result<Vec<u8>, String> {
    let picture = super::item::decode_rgba(path)?;
    let mut png = std::io::Cursor::new(Vec::new());
    picture.write_to(&mut png, image::ImageFormat::Png).map_err(|e| e.to_string())?;
    Ok(png.into_inner())
}

pub fn copy_image(path: &Path, cx: &mut App) {
    let path = path.to_path_buf();
    cx.spawn(async move |cx| {
        let file = path.clone();
        let png = cx.background_executor().spawn(async move { png_of(&file) }).await;
        let put = match png {
            Ok(png) => put(png, cx).await,
            Err(e) => Err(e),
        };
        cx.update(|cx| match put {
            Ok(()) => snack::show(Severity::Info, "Copied the picture.", Vec::new(), cx),
            Err(why) => {
                let instead = Action::new("Copy File Path", move |_, cx| copy_paths(std::slice::from_ref(&path), cx));
                snack::show(Severity::Warn, format!("The picture was not copied: {why}"), vec![instead], cx);
            }
        });
    })
    .detach();
}

#[cfg(any(test, not(target_os = "linux")))]
async fn put(png: Vec<u8>, cx: &mut AsyncApp) -> Result<(), String> {
    cx.update(|cx| cx.write_to_clipboard(ClipboardItem::new_image(&Image::from_bytes(ImageFormat::Png, png))));
    Ok(())
}

#[cfg(all(target_os = "linux", not(test)))]
async fn put(png: Vec<u8>, cx: &mut AsyncApp) -> Result<(), String> {
    cx.background_executor().spawn(async move { native::put(&png) }).await
}

#[cfg(all(target_os = "linux", not(test)))]
mod native {
    use std::io::{ErrorKind, Write};
    use std::process::{Command, Stdio};

    pub fn put(png: &[u8]) -> Result<(), String> {
        let wayland = std::env::var_os("WAYLAND_DISPLAY").is_some_and(|d| !d.is_empty());
        let wl: (&str, &[&str]) = ("wl-copy", &["--type", "image/png"]);
        let x11: (&str, &[&str]) = ("xclip", &["-selection", "clipboard", "-t", "image/png", "-i"]);
        // Under Wayland most desktops carry the X11 clipboard over.
        let programs = if wayland { vec![wl, x11] } else { vec![x11] };
        for (program, args) in &programs {
            match hand_over(program, args, png) {
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                done => return done.map_err(|e| format!("{program}: {e}")),
            }
        }
        let missing = if wayland { "wl-copy (package wl-clipboard)" } else { "xclip" };
        Err(format!("Linux needs the program {missing} for pictures, and it is not installed."))
    }

    fn hand_over(program: &str, args: &[&str], png: &[u8]) -> std::io::Result<()> {
        // It goes on in the background to answer whoever pastes: its output is not waited for.
        let mut child = Command::new(program).args(args).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()?;
        let written = child.stdin.take().expect("piped").write_all(png);
        let status = child.wait()?;
        written?;
        if status.success() { Ok(()) } else { Err(std::io::Error::other(format!("it ended with {status}"))) }
    }
}
