use super::*;

impl Conn {
    /// Pings while busy, `Unresponsive` after a silent stretch, idle shutdown. Ends with the process.
    pub(crate) async fn supervise(self: Arc<Self>) {
        let cfg = &self.shared.config;
        let tick = cfg
            .ping_interval
            .min(cfg.idle_timeout)
            .min(Duration::from_secs(1))
            .max(Duration::from_millis(50));
        let mut dead = self.dead.subscribe();
        loop {
            tokio::select! {
                _ = tokio::time::sleep(tick) => {}
                _ = dead.wait_for(|d| *d) => return,
            }
            let (ping, idle) = {
                let mut st = lock(&self.st);
                let now = Instant::now();
                if st.exit.is_some() || st.intent != Intent::Run {
                    return;
                }
                let mut ping = None;
                if !st.tasks.is_empty() {
                    if now.duration_since(st.last_ping) >= cfg.ping_interval {
                        st.last_ping = now;
                        st.next_nonce += 1;
                        ping = Some(st.next_nonce);
                    }
                    if now.duration_since(st.last_pong) > cfg.unresponsive_after
                        && matches!(st.lifecycle, WorkerLifecycle::Busy { .. })
                    {
                        self.set_lifecycle(&mut st, WorkerLifecycle::Unresponsive);
                    }
                }
                // A model the user keeps loaded holds the worker: its idle shutdown would drop it.
                let kept = st.models.as_ref().is_some_and(|m| {
                    m.entries
                        .iter()
                        .any(|e| e.residency == Residency::KeepLoaded)
                });
                let idle = !kept
                    && st.tasks.is_empty()
                    && st.reqs.is_empty()
                    && now.duration_since(st.last_activity) >= cfg.idle_timeout;
                (ping, idle)
            };
            if let Some(nonce) = ping {
                let _ = self.send(&HostMsg::Ping { nonce });
            }
            if idle {
                self.note(&format!(
                    "idle for {:.0} s; shutting the worker down",
                    cfg.idle_timeout.as_secs_f64()
                ));
                self.stop().await;
                return;
            }
        }
    }

    /// The process ended (waiter thread): fail everything in flight cleanly, record a crash.
    pub(crate) fn finalize(&self, status: Option<std::process::ExitStatus>) {
        let (code, how) = status
            .map(crate::platform::describe_exit)
            .unwrap_or((None, "unknown exit status".into()));
        let tail = self.stderr_tail(STDERR_DETAIL);
        let mut st = lock(&self.st);
        st.exit = Some((code, how.clone()));
        st.handshake = None;
        let intent = st.intent;
        let tasks = std::mem::take(&mut st.tasks);
        let reqs = std::mem::take(&mut st.reqs);
        let env = &self.env;
        let message = match intent {
            Intent::Run => {
                format!("The worker for environment {env} died ({how}) while running this task.")
            }
            Intent::CancelKill(t) => format!(
                "The worker was killed because task {t} did not stop within the cancel grace."
            ),
            Intent::Stop => "The worker was stopped before this task finished.".to_string(),
        };
        let crashed = |kind| ErrorInfo {
            kind,
            message: message.clone(),
            detail: Some(tail.join("\n")),
            hint: Some("The next run starts a new worker.".into()),
        };
        for (_, mut slot) in tasks {
            let outcome = if slot.cancel_requested {
                TaskOutcome::Cancelled
            } else {
                TaskOutcome::Failed(crashed(ErrorKind::WorkerCrashed))
            };
            if let Some(done) = slot.done.take() {
                let _ = done.send(outcome);
            }
        }
        for (_, tx) in reqs {
            let _ = tx.send(Err(crashed(ErrorKind::WorkerCrashed)));
        }
        let is_crash = intent == Intent::Run;
        let next = if is_crash {
            WorkerLifecycle::Crashed {
                exit: code,
                last_stderr: tail,
            }
        } else {
            WorkerLifecycle::Stopped
        };
        self.set_lifecycle(&mut st, next);
        drop(st);
        self.note(&format!("worker pid {} exited ({how})", self.pid));
        let swept = self.xfer.close();
        if swept > 0 {
            self.note(&format!(
                "removed {swept} shared-memory segment(s) the worker left behind"
            ));
        }
        if is_crash && lock(&self.stats).record() {
            self.note(&format!(
                "{} crashes within {} s: environment stopped until the next run",
                CrashStats::LIMIT,
                CrashStats::WINDOW.as_secs()
            ));
            self.shared.envs.set_disabled(&self.env, true);
            self.shared
                .lifecycle
                .send((self.env.clone(), WorkerLifecycle::Disabled));
        }
        self.dead.send_replace(true);
    }
}
