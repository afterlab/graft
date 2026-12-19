//! The installer's side of the program. Velopack runs `graft` with a hook argument while it installs,
//! updates or removes Graft; [`startup`] handles those runs and exits, and returns at once for every other
//! one. On Windows the hooks take the user's files out of folders about to be deleted
//! ([`graft_core::program_folder`]) and register the `.graft` file type for the user (and remove it on uninstall); a
//! Linux AppImage moves its Python side to a folder that stays put.

use graft_core::program_folder;

/// The first thing `main` does. A downloaded update is never applied here: the app applies one only when
/// asked and with nothing running (Help > Check for Updates, the status bar's notice).
pub fn startup() {
    #[cfg(target_os = "linux")]
    stable_runtime();
    let app = velopack::VelopackApp::build().set_auto_apply_on_startup(false);
    #[cfg(windows)]
    let app = app
        .on_after_install_fast_callback(|_| {
            program_folder::after_setup();
            filetype::register();
        })
        .on_before_update_fast_callback(|_| {
            let _ = program_folder::before_update();
        })
        .on_after_update_fast_callback(|_| {
            // First: the updater deletes the old program's folder when this ends, or after 15 seconds.
            program_folder::while_updating();
            filetype::register();
        })
        .on_before_uninstall_fast_callback(|_| {
            program_folder::before_removal();
            filetype::unregister();
        });
    let mut app = app;
    app.run();
    program_folder::at_start();
}

/// Linux AppImage: the program runs from a mount that moves on every start, but a Python environment installs
/// the SDK and the worker from a path that has to stay put. The bundled `python/` and `examples/` are copied once
/// per version to `~/.local/share/graft-app/<version>/` and used from there (`GRAFT_PYTHON_ROOT`); copies of
/// other versions are removed, after what the user saved in them has moved out. Any failure leaves the bundled folders in use.
#[cfg(target_os = "linux")]
fn stable_runtime() {
    use graft_core::program_folder::FILE_LIST;
    use std::path::{Path, PathBuf};

    fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(to)?;
        for entry in std::fs::read_dir(from)? {
            let entry = entry?;
            let target = to.join(entry.file_name());
            if entry.file_type()?.is_dir() {
                copy_dir(&entry.path(), &target)?;
            } else {
                std::fs::copy(entry.path(), &target)?;
            }
        }
        Ok(())
    }

    /// Relative path and size of every file: a rebuilt package of the same version is copied again.
    fn fingerprint(dir: &Path, rel: &Path, out: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let rel = rel.join(entry.file_name());
            match entry.metadata() {
                Ok(m) if m.is_dir() => fingerprint(&entry.path(), &rel, out),
                Ok(m) => out.push(format!("{} {}", rel.display(), m.len())),
                Err(_) => {}
            }
        }
    }

    if std::env::var_os("APPIMAGE").is_none() {
        return;
    }
    let Some(bundle) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
    else {
        return;
    };
    if !bundle.join("python/graft-worker").is_dir() {
        return;
    }
    let data = std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")));
    let Some(share) = data else {
        return;
    };
    let base = share.join("graft-app");
    if std::env::var_os("GRAFT_PYTHON_ROOT").is_some_and(|root| chosen_by_user(&root, &base)) {
        return;
    }
    let version = env!("CARGO_PKG_VERSION");
    let dest = base.join(version);
    let mut files = Vec::new();
    for part in ["python", "examples"] {
        fingerprint(&bundle.join(part), Path::new(part), &mut files);
    }
    let print = files.join("\n");
    let stamp = dest.join(".bundle");
    if std::fs::read_to_string(&stamp).ok().as_deref() != Some(print.as_str()) {
        let tmp = base.join(format!(".{version}-{}", std::process::id()));
        let copied = ["python", "examples"]
            .iter()
            .filter(|part| bundle.join(part).is_dir())
            .try_for_each(|part| copy_dir(&bundle.join(part), &tmp.join(part)))
            // The list of these files: by it the next version knows what is the user's.
            .and_then(|()| match bundle.join(FILE_LIST) {
                list if list.is_file() => std::fs::copy(list, tmp.join(FILE_LIST)).map(|_| ()),
                _ => Ok(()),
            })
            .and_then(|()| std::fs::write(tmp.join(".bundle"), &print))
            .and_then(|()| {
                if dest.exists() && !program_folder::leave_version(&dest, &share) {
                    return Err(std::io::Error::other("the old copy is still there"));
                }
                std::fs::rename(&tmp, &dest)
            });
        if copied.is_err() {
            let _ = std::fs::remove_dir_all(&tmp);
            return;
        }
    }
    if let Ok(entries) = std::fs::read_dir(&base) {
        for entry in entries.flatten() {
            // Only what is a copy: whatever else is in here is not Graft's.
            if entry.file_name() != version && entry.path().join(".bundle").is_file() {
                program_folder::leave_version(&entry.path(), &share);
            }
        }
    }
    // SAFETY: this runs first in `main`, before any thread exists that could read the environment.
    unsafe { std::env::set_var("GRAFT_PYTHON_ROOT", dest.join("python")) };
}

/// Whether `GRAFT_PYTHON_ROOT` is the user's. A folder under `base` was set by [`stable_runtime`] of the Graft that
/// started this one: the version before an update, whose updater starts the new one with its environment.
#[cfg(target_os = "linux")]
fn chosen_by_user(root: &std::ffi::OsStr, base: &std::path::Path) -> bool {
    !root.is_empty() && !std::path::Path::new(root).starts_with(base)
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::chosen_by_user;
    use std::path::Path;

    #[test]
    fn the_python_folder_of_the_version_before_an_update_is_not_the_users_choice() {
        let base = Path::new("/data/graft-app");
        let chosen = |root: &str| chosen_by_user(root.as_ref(), base);
        assert!(!chosen("/data/graft-app/0.1.0-alpha.7/python"));
        assert!(!chosen(""));
        assert!(chosen("/src/graft/python"));
    }
}

/// `.graft` opens in Graft: the keys go under HKCU\Software\Classes, so no administrator rights are needed.
#[cfg(windows)]
mod filetype {
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, KEY_SET_VALUE, REG_OPTION_NON_VOLATILE, REG_SZ, RegCloseKey,
        RegCreateKeyExW, RegDeleteTreeW, RegSetValueExW,
    };
    use windows::Win32::UI::Shell::{SHCNE_ASSOCCHANGED, SHCNF_IDLIST, SHChangeNotify};
    use windows::core::PCWSTR;

    const PROG_ID: &str = "Graft.Workflow";

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(Some(0)).collect()
    }

    /// Sets the default value of `Software\Classes\<key>` in the current user's hive.
    fn set_default(key: &str, value: &str) {
        let path = wide(&format!("Software\\Classes\\{key}"));
        let data = wide(value);
        let bytes: Vec<u8> = data.iter().flat_map(|u| u.to_le_bytes()).collect();
        let mut hkey = HKEY::default();
        // SAFETY: the strings are NUL-terminated and outlive the calls; the key is closed after use.
        unsafe {
            let created = RegCreateKeyExW(
                HKEY_CURRENT_USER,
                PCWSTR(path.as_ptr()),
                None,
                PCWSTR::null(),
                REG_OPTION_NON_VOLATILE,
                KEY_SET_VALUE,
                None,
                &mut hkey,
                None,
            );
            if created != ERROR_SUCCESS {
                return;
            }
            let _ = RegSetValueExW(hkey, PCWSTR::null(), None, REG_SZ, Some(&bytes));
            let _ = RegCloseKey(hkey);
        }
    }

    fn changed() {
        // SAFETY: SHCNE_ASSOCCHANGED takes no items.
        unsafe { SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, None, None) };
    }

    pub fn register() {
        let Ok(exe) = std::env::current_exe() else {
            return;
        };
        let exe = exe.display().to_string();
        set_default(".graft", PROG_ID);
        set_default(PROG_ID, "Graft workflow");
        set_default(&format!("{PROG_ID}\\DefaultIcon"), &format!("\"{exe}\",0"));
        set_default(
            &format!("{PROG_ID}\\shell\\open\\command"),
            &format!("\"{exe}\" \"%1\""),
        );
        changed();
    }

    pub fn unregister() {
        for key in [PROG_ID, ".graft"] {
            let path = wide(&format!("Software\\Classes\\{key}"));
            // SAFETY: the path is NUL-terminated and outlives the call.
            let _ = unsafe { RegDeleteTreeW(HKEY_CURRENT_USER, PCWSTR(path.as_ptr())) };
        }
        changed();
    }
}
