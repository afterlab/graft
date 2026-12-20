//! A program as a child process that talks over stdin and stdout, without a window, and ends with its session.

use super::Trouble;
use graft_types::process::hide_console;
use std::{
    collections::VecDeque,
    process::Stdio,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
};

/// Lines of its errors that are kept for the details of a failure.
const LINES: usize = 20;
/// Once its stdin is closed it may put things away for this long.
const GOODBYE: Duration = Duration::from_secs(2);

/// Dropped, the program ends.
pub(super) struct Program {
    child: Option<Child>,
    errors: Arc<Mutex<VecDeque<String>>>,
}

pub(super) fn start(command: &mut Command) -> Result<(Program, ChildStdin, ChildStdout), Trouble> {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    hide_console(command.as_std_mut());
    let name = command
        .as_std()
        .get_program()
        .to_string_lossy()
        .into_owned();
    let mut child = command
        .spawn()
        .map_err(|e| Trouble::failed(format!("{name} could not be started: {e}")))?;
    let (Some(stdin), Some(stdout), Some(stderr)) =
        (child.stdin.take(), child.stdout.take(), child.stderr.take())
    else {
        return Err(Trouble::failed(format!("{name} could not be started")));
    };
    let errors: Arc<Mutex<VecDeque<String>>> = Arc::default();
    let kept = errors.clone();
    tokio::spawn(async move {
        let mut lines = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let mut kept = kept.lock().unwrap_or_else(PoisonError::into_inner);
            if kept.len() == LINES {
                kept.pop_front();
            }
            kept.push_back(line);
        }
    });
    let program = Program {
        child: Some(child),
        errors,
    };
    Ok((program, stdin, stdout))
}

impl Program {
    /// What to say when its output ended before its session did.
    pub async fn ended(&mut self, name: &str) -> Trouble {
        let code = match &mut self.child {
            Some(child) => tokio::time::timeout(GOODBYE, child.wait()).await,
            None => return Trouble::failed(format!("{name} stopped")),
        };
        // The last lines may still be on their way.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let said: Vec<String> = {
            let kept = self.errors.lock().unwrap_or_else(PoisonError::into_inner);
            kept.iter().cloned().collect()
        };
        let mut detail = match code {
            Ok(Ok(status)) => status.to_string(),
            _ => String::new(),
        };
        if !said.is_empty() {
            detail = format!("{detail}\n{}", said.join("\n")).trim().to_owned();
        }
        Trouble::Failed {
            message: format!("{name} stopped unexpectedly"),
            detail: Some(detail).filter(|d| !d.is_empty()),
        }
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let Some(mut child) = self.child.take() else {
            return;
        };
        // Its stdin is closed by now: both programs take that as the end and close their own children.
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        runtime.spawn(async move {
            if tokio::time::timeout(GOODBYE, child.wait()).await.is_err() {
                let _ = child.kill().await;
            }
        });
    }
}
