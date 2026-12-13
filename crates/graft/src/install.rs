//! The installer's side of the program. Velopack runs `graft` with a hook argument while it installs,
//! updates or removes Graft; [`startup`] handles those runs and exits, and returns at once for every other
//! one. On Windows the hooks register the `.graft` file type for the user (and remove it on uninstall).

/// The first thing `main` does. A downloaded update is never applied here: the app applies one only when
/// asked and with nothing running (Help > Check for Updates, the status bar's notice).
pub fn startup() {
    let app = velopack::VelopackApp::build().set_auto_apply_on_startup(false);
    #[cfg(windows)]
    let app = app
        .on_after_install_fast_callback(|_| filetype::register())
        .on_after_update_fast_callback(|_| filetype::register())
        .on_before_uninstall_fast_callback(|_| filetype::unregister());
    let mut app = app;
    app.run();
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
