//! Launching a worker: command line and environment, handshake (hello → init → ready), start-up
//! progress. A start has no deadline unless `startup_timeout` is set: a first start may sit in
//! an antivirus scan or a cold import for minutes, and that is reported as progress.

use super::{
    conn::{Conn, CrashStats, Shared},
    process,
    types::*,
};
use crate::env::EnvInfo;
use graft_protocol::*;
use graft_types::WorkerKind;
use std::{
    process::{Command, Stdio},
    sync::{Arc, Mutex, atomic::AtomicBool, mpsc as std_mpsc},
    time::Duration,
};
use tokio::sync::mpsc;

/// Where Ultralytics keeps its settings.
const YOLO_FOLDER: &str = "YOLO_CONFIG_DIR";

impl WorkerLaunch {
    /// The launch for an environment; kinds other than `python` are declared but refused here.
    pub(crate) fn for_env(info: &EnvInfo) -> Result<Self, WorkerError> {
        match info.kind {
            WorkerKind::Python => Ok(WorkerLaunch::Python {
                python: info.python.clone(),
                env_dir: info.dir.clone(),
            }),
            other => Err(WorkerError::Unsupported(other)),
        }
    }

    /// `<env>/bin/python -I -X utf8 -m graft_worker` with Graft's worker environment.
    pub fn command(&self, config: &WorkersConfig) -> Result<Command, WorkerError> {
        let WorkerLaunch::Python { python, env_dir } = self;
        if !python.is_file() {
            return Err(WorkerError::Spawn(format!(
                "{} does not exist; build the environment first",
                python.display()
            )));
        }
        let mut cmd = Command::new(python);
        cmd.args(["-I", "-X", "utf8", "-m", "graft_worker"])
            .current_dir(env_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for var in [
            "PYTHONPATH",
            "PYTHONHOME",
            "PYTHONSTARTUP",
            "VIRTUAL_ENV",
            "CONDA_PREFIX",
        ] {
            cmd.env_remove(var);
        }
        if let Some((var, value)) = crate::cpu::worker_env()
            && std::env::var_os(var).is_none()
        {
            cmd.env(var, value);
        }
        // Cards in the order nvidia-smi gives them (by PCI bus), as Graft reads them to choose sizes; CUDA's own order
        // puts the fastest first, so with two cards "the first" could be another card. A value of the user stays.
        if std::env::var_os("CUDA_DEVICE_ORDER").is_none() {
            cmd.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        }
        // Ultralytics writes its settings when it is imported, without this into the user's own folder of settings.
        if std::env::var_os(YOLO_FOLDER).is_none() {
            cmd.env(YOLO_FOLDER, &config.dirs.cache);
        }
        cmd.envs(
            config
                .extra_env
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str())),
        );
        cmd.envs(
            crate::lock(&config.live_env)
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str())),
        );
        // Configs are vendored and nothing gated is fetched: nodes never download silently.
        cmd.envs([
            ("PYTHONNOUSERSITE", "1"),
            ("PYTHONUTF8", "1"),
            ("HF_HUB_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
            // ultralytics asks the name server for one.one.one.one when it is imported (its online check), also
            // when a worker starts only for the Assistant: nothing of Graft's goes out unasked.
            ("YOLO_OFFLINE", "true"),
            ("GRAFT_WORKER", "1"),
        ]);
        if cfg!(target_os = "linux") {
            cmd.env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True");
        }
        crate::platform::prepare(&mut cmd);
        Ok(cmd)
    }
}

pub(crate) struct LaunchArgs<'a> {
    pub shared: &'a Arc<Shared>,
    pub stats: &'a Arc<Mutex<CrashStats>>,
    pub info: &'a EnvInfo,
    pub worker_id: String,
    pub shm_prefix: &'a str,
}

/// Spawn, handshake and wait for `ready`; gives the worker and the plugins it left out. A worker that dies
/// during start-up counts as a crash.
pub(crate) async fn launch(
    a: LaunchArgs<'_>,
) -> Result<(Arc<Conn>, Vec<PluginFailure>), WorkerError> {
    let config = &a.shared.config;
    let cmd = WorkerLaunch::for_env(a.info)?.command(config)?;
    let child = process::spawn(cmd)
        .await
        .map_err(|e| WorkerError::Spawn(e.to_string()))?;
    let (hs_tx, mut hs_rx) = mpsc::unbounded_channel();
    let (frames_tx, frames_rx) = std_mpsc::channel();
    let kill = Arc::new(AtomicBool::new(false));
    let conn = Arc::new(Conn::new(
        a.info.id.clone(),
        a.worker_id.clone(),
        a.shm_prefix,
        child.id(),
        a.shared.clone(),
        a.stats.clone(),
        hs_tx,
        frames_tx,
        kill.clone(),
    ));
    process::start_io(conn.clone(), child, frames_rx, kill);
    conn.note(&format!(
        "started worker {} (pid {})",
        a.worker_id, conn.pid
    ));
    conn.startup_tick();

    let init = Init {
        worker_id: a.worker_id.clone(),
        env_id: a.info.id.0.clone(),
        plugins: a
            .info
            .plugins
            .iter()
            .map(|p| PluginLoad {
                name: p.name.clone(),
                version: p.version.clone(),
                root: p.root.to_string_lossy().into_owned(),
                manifest_hash: p.manifest_hash.clone(),
                interface_hash: p.interface_hash.clone(),
            })
            .collect(),
        settings: crate::lock(&config.settings).clone(),
        dirs: config.dirs.clone(),
        path_map: Vec::new(),
        shm_prefix: a.shm_prefix.to_string(),
        log_level: config.log_level.clone(),
    };
    let second = Duration::from_secs(1);
    let mut ticker = tokio::time::interval_at(tokio::time::Instant::now() + second, second);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            msg = hs_rx.recv() => match msg {
                Some(WorkerMsg::Hello(hello)) => {
                    if let Err(e) = check_hello(&hello) {
                        conn.note(&e.to_string());
                        conn.stop().await;
                        return Err(e);
                    }
                    conn.on_hello(&hello);
                    conn.send(&HostMsg::Init(init.clone()))?;
                }
                Some(WorkerMsg::Ready(ready)) => {
                    for warning in &ready.warnings {
                        conn.note(&format!("plugin warning: {warning}"));
                    }
                    for f in &ready.failed {
                        conn.note(&format!("plugin {} is left out: {}", f.plugin, f.error.message));
                    }
                    conn.note(&format!("ready after {:.1} s with {} node types", conn.elapsed().as_secs_f64(), ready.nodes.len()));
                    conn.on_ready();
                    tokio::spawn(conn.clone().supervise());
                    return Ok((conn, ready.failed));
                }
                Some(WorkerMsg::InitFailed { error }) => {
                    conn.note(&format!("init failed: {}", error.message));
                    conn.stop().await;
                    return Err(WorkerError::Init(error));
                }
                Some(_) => {}
                None => {
                    conn.wait_dead(Duration::from_secs(5)).await;
                    return Err(conn.crash_error());
                }
            },
            _ = ticker.tick() => {
                conn.startup_tick();
                if let Some(limit) = config.startup_timeout.filter(|l| conn.elapsed() > *l) {
                    conn.note(&format!("not ready after {limit:?}; killing the worker"));
                    conn.stop().await;
                    return Err(WorkerError::StartupTimeout(limit));
                }
            }
        }
    }
}

/// A major protocol mismatch is refused with an actionable message.
fn check_hello(hello: &Hello) -> Result<(), WorkerError> {
    if hello.protocol != PROTOCOL_ID || hello.version.0 != PROTOCOL_VERSION.0 {
        return Err(WorkerError::Protocol(format!(
            "the worker speaks {} {}.{} but this app speaks {PROTOCOL_ID} {}.{}: the environment needs an SDK update (rebuild it)",
            hello.protocol,
            hello.version.0,
            hello.version.1,
            PROTOCOL_VERSION.0,
            PROTOCOL_VERSION.1
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On any machine: the worker gets the variable exactly where the processor needs it.
    #[test]
    fn a_worker_is_started_with_what_its_processor_needs() {
        let launch = WorkerLaunch::Python {
            python: std::env::current_exe().unwrap(),
            env_dir: std::env::temp_dir(),
        };
        let config = WorkersConfig::new(WorkerDirs {
            temp: String::new(),
            cache: String::new(),
            outputs: String::new(),
        });
        let cmd = launch.command(&config).unwrap();
        let wanted = crate::cpu::worker_env()
            .filter(|(var, _)| std::env::var_os(var).is_none())
            .map(|(_, value)| std::ffi::OsStr::new(value));
        let got = cmd
            .get_envs()
            .find(|(var, _)| *var == "ONEDNN_MAX_CPU_ISA")
            .and_then(|(_, value)| value);
        println!("ONEDNN_MAX_CPU_ISA for a worker here: {got:?}");
        assert_eq!(got, wanted);
    }
}

#[cfg(test)]
mod card_order_tests {
    use super::*;

    /// The worker numbers the cards as nvidia-smi does, which is how Graft chooses what fits; a value of the user stays.
    #[test]
    fn a_worker_numbers_the_cards_as_nvidia_smi_does() {
        let launch = WorkerLaunch::Python {
            python: std::env::current_exe().unwrap(),
            env_dir: std::env::temp_dir(),
        };
        let config = WorkersConfig::new(WorkerDirs {
            temp: String::new(),
            cache: String::new(),
            outputs: String::new(),
        });
        let cmd = launch.command(&config).unwrap();
        let got = cmd
            .get_envs()
            .find(|(var, _)| *var == "CUDA_DEVICE_ORDER")
            .and_then(|(_, value)| value);
        match std::env::var_os("CUDA_DEVICE_ORDER") {
            None => assert_eq!(got, Some(std::ffi::OsStr::new("PCI_BUS_ID"))),
            Some(_) => assert_eq!(got, None, "the user's own value is inherited, not replaced"),
        }
    }
}

#[cfg(test)]
mod offline_tests {
    use super::*;

    /// Libraries that look for the network by themselves are told not to: a worker sends nothing unasked.
    #[test]
    fn no_library_of_a_worker_looks_for_the_network_by_itself() {
        let launch = WorkerLaunch::Python {
            python: std::env::current_exe().unwrap(),
            env_dir: std::env::temp_dir(),
        };
        let config = WorkersConfig::new(WorkerDirs {
            temp: String::new(),
            cache: String::new(),
            outputs: String::new(),
        });
        let cmd = launch.command(&config).unwrap();
        let env = |name: &str| {
            cmd.get_envs()
                .find(|(var, _)| *var == name)
                .and_then(|(_, value)| value)
                .map(|v| v.to_string_lossy().into_owned())
        };
        assert_eq!(env("HF_HUB_OFFLINE").as_deref(), Some("1"));
        assert_eq!(env("TRANSFORMERS_OFFLINE").as_deref(), Some("1"));
        assert_eq!(env("YOLO_OFFLINE").as_deref(), Some("true"));
    }

    /// Ultralytics keeps its settings in Graft's own folder, unless the user has chosen one.
    #[test]
    fn a_library_writes_its_settings_into_grafts_folder() {
        let launch = WorkerLaunch::Python {
            python: std::env::current_exe().unwrap(),
            env_dir: std::env::temp_dir(),
        };
        let config = WorkersConfig::new(WorkerDirs {
            temp: String::new(),
            cache: "/graft/worker/cache".into(),
            outputs: String::new(),
        });
        let cmd = launch.command(&config).unwrap();
        let set = (cmd.get_envs())
            .find(|(var, _)| *var == YOLO_FOLDER)
            .and_then(|(_, value)| value);
        match std::env::var_os(YOLO_FOLDER) {
            None => assert_eq!(set, Some(std::ffi::OsStr::new("/graft/worker/cache"))),
            Some(_) => assert_eq!(set, None, "the user's own folder is inherited"),
        }
    }
}
