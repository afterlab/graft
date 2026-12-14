//! The OS sleep inhibitor: held while a [`Hold`] lives.

/// A running hold; dropping it lets the computer sleep again.
pub(super) struct Hold(imp::Inner);

impl Hold {
    /// `None` when the platform gave none (the run goes on; the computer may sleep).
    pub(super) fn start() -> Option<Self> {
        match imp::start() {
            Ok(inner) => Some(Self(inner)),
            Err(e) => {
                tracing::debug!("could not keep the computer awake: {e}");
                None
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command, Stdio};

    pub(super) struct Inner(Child);

    /// A `systemd-inhibit` that holds a lock for as long as `tail` follows this process (it ends with us even if we crash).
    pub(super) fn start() -> Result<Inner, String> {
        let me = std::process::id().to_string();
        Command::new("systemd-inhibit")
            .args([
                "--what=idle:sleep",
                "--who=Graft",
                "--why=A workflow is running",
                "--mode=block",
                "tail",
                "--pid",
                &me,
                "-f",
                "/dev/null",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0)
            .spawn()
            .map(Inner)
            .map_err(|e| e.to_string())
    }

    impl Drop for Inner {
        fn drop(&mut self) {
            // Its own process group: end the inhibitor and the `tail` under it.
            let group = format!("-{}", self.0.id());
            let _ = Command::new("kill")
                .args(["-TERM", "--", &group])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            let _ = self.0.wait();
        }
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use std::process::{Child, Command, Stdio};

    pub(super) struct Inner(Child);

    /// `caffeinate` blocks idle sleep and exits with this process.
    pub(super) fn start() -> Result<Inner, String> {
        Command::new("caffeinate")
            .args(["-i", "-w", &std::process::id().to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map(Inner)
            .map_err(|e| e.to_string())
    }

    impl Drop for Inner {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

#[cfg(windows)]
mod imp {
    use std::sync::mpsc::{Sender, channel};
    use windows::Win32::System::Power::{
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED, SetThreadExecutionState,
    };

    /// The thread that holds the state ends (and clears it) when this sender is dropped.
    pub(super) struct Inner(#[allow(dead_code)] Sender<()>);

    pub(super) fn start() -> Result<Inner, String> {
        let (tx, rx) = channel::<()>();
        std::thread::Builder::new()
            .name("keep-awake".into())
            .spawn(move || {
                // The execution state belongs to the thread that sets it.
                unsafe { SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) };
                let _ = rx.recv();
                unsafe { SetThreadExecutionState(ES_CONTINUOUS) };
            })
            .map_err(|e| e.to_string())?;
        Ok(Inner(tx))
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
mod imp {
    pub(super) struct Inner;

    pub(super) fn start() -> Result<Inner, String> {
        Err("not supported on this platform".into())
    }
}
