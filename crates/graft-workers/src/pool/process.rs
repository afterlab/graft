//! The worker process and its four plain threads: writer (frames to stdin), reader (frames from
//! stdout), stderr (lines into the ring) and waiter (exit status, kill requests). Plain threads keep
//! pipe IO off the async runtime and let the waiter own the `Child`, so a kill can never hit a
//! reused pid. Processes are forked from one long-lived spawner thread because Linux's
//! parent-death signal follows the forking thread, not the process.

use super::conn::Conn;
use graft_protocol::{DEFAULT_MAX_FRAME, FrameError, WorkerMsg, read_frame};
use std::{
    io::{self, BufRead, BufReader, Write},
    process::{Child, Command},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc as std_mpsc,
    },
    thread,
    time::{Duration, Instant},
};
use tokio::sync::oneshot;

type SpawnRequest = (Command, oneshot::Sender<io::Result<Child>>);

static SPAWNER: OnceLock<std_mpsc::Sender<SpawnRequest>> = OnceLock::new();

/// Fork the worker from the spawner thread and adopt it (Windows Job Object).
pub(crate) async fn spawn(cmd: Command) -> io::Result<Child> {
    let spawner = SPAWNER.get_or_init(|| {
        let (tx, rx) = std_mpsc::channel::<SpawnRequest>();
        thread::Builder::new()
            .name("graft-spawner".into())
            .spawn(move || {
                for (mut cmd, reply) in rx {
                    let result =
                        cmd.spawn()
                            .and_then(|child| match crate::platform::adopt(&child) {
                                Ok(()) => Ok(child),
                                Err(e) => {
                                    let mut child = child;
                                    let _ = child.kill();
                                    let _ = child.wait();
                                    Err(e)
                                }
                            });
                    let _ = reply.send(result);
                }
            })
            .expect("spawn the worker spawner thread");
        tx
    });
    let (tx, rx) = oneshot::channel();
    spawner
        .send((cmd, tx))
        .map_err(|_| io::Error::other("worker spawner thread is gone"))?;
    rx.await
        .map_err(|_| io::Error::other("worker spawner thread is gone"))?
}

/// How long a worker may live on after closing its stdout before it is killed.
const STDOUT_CLOSED_GRACE: Duration = Duration::from_secs(2);
const POLL: Duration = Duration::from_millis(20);

/// Start the IO threads. `frames` feeds the writer; `kill` is the shared kill request flag.
pub(crate) fn start_io(
    conn: Arc<Conn>,
    mut child: Child,
    frames: std_mpsc::Receiver<Vec<u8>>,
    kill: Arc<AtomicBool>,
) {
    let (stdin, stdout, stderr) = (child.stdin.take(), child.stdout.take(), child.stderr.take());
    let name = |what: &str| format!("graft-{what}-{}", conn.env);

    let writer_kill = kill.clone();
    let _ = thread::Builder::new().name(name("writer")).spawn(move || {
        let Some(mut stdin) = stdin else { return };
        for bytes in frames {
            if stdin.write_all(&bytes).and_then(|_| stdin.flush()).is_err() {
                writer_kill.store(true, Ordering::SeqCst);
                break;
            }
        }
        // Dropping stdin closes it: the worker exits on EOF (orphan safety on every OS).
    });

    let (reader_done_tx, reader_done) = std_mpsc::channel::<()>();
    let reader_conn = conn.clone();
    let _ = thread::Builder::new().name(name("reader")).spawn(move || {
        if let Some(mut stdout) = stdout {
            loop {
                match read_frame::<_, WorkerMsg>(&mut stdout, DEFAULT_MAX_FRAME) {
                    Ok(Some(msg)) => reader_conn.on_msg(msg),
                    Ok(None) => break,
                    // The payload was consumed whole: skip it, the stream is still in sync.
                    Err(FrameError::Decode(e)) => reader_conn.note(&format!(
                        "ignoring a worker frame that does not decode: {e}"
                    )),
                    Err(e) => {
                        reader_conn.note(&format!("worker stream ended: {e}"));
                        break;
                    }
                }
            }
        }
        let _ = reader_done_tx.send(());
    });

    let (stderr_done_tx, stderr_done) = std_mpsc::channel::<()>();
    let stderr_conn = conn.clone();
    let _ = thread::Builder::new().name(name("stderr")).spawn(move || {
        if let Some(stderr) = stderr {
            let mut reader = BufReader::new(stderr);
            let mut buf = Vec::new();
            while matches!(reader.read_until(b'\n', &mut buf), Ok(n) if n > 0) {
                let line = String::from_utf8_lossy(&buf);
                stderr_conn.on_stderr(line.trim_end_matches(['\r', '\n']));
                buf.clear();
            }
        }
        let _ = stderr_done_tx.send(());
    });

    let _ = thread::Builder::new().name(name("waiter")).spawn(move || {
        let mut stdout_closed_at: Option<Instant> = None;
        let status = loop {
            if stdout_closed_at.is_none() && reader_done.try_recv().is_ok() {
                stdout_closed_at = Some(Instant::now());
            }
            if kill.load(Ordering::SeqCst)
                || stdout_closed_at.is_some_and(|t| t.elapsed() > STDOUT_CLOSED_GRACE)
            {
                let _ = child.kill();
            }
            match child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) => thread::sleep(POLL),
                Err(_) => break child.wait().ok(),
            }
        };
        // Let the reader route frames written just before exit and the stderr ring fill up.
        if stdout_closed_at.is_none() {
            let _ = reader_done.recv_timeout(Duration::from_secs(2));
        }
        let _ = stderr_done.recv_timeout(Duration::from_secs(1));
        conn.finalize(status);
    });
}
