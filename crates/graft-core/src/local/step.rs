//! The steps of the assistant: what has to be true of the Python environment before the runtime runs one.

use super::LocalEngine;
use crate::{StepEvent, StepRequest, StepRun, StepRunner};
use graft_protocol::{ErrorInfo, ErrorKind};
use graft_workers::EnvState;

/// The pack a step runs in.
const CORE: &str = "graft.core";

impl StepRunner for LocalEngine {
    /// Never builds an environment: that takes the user's consent (the setup). One that was stopped after repeated
    /// crashes is started again, as a run does.
    fn run_step(&self, req: StepRequest) -> StepRun {
        let envs = &self.runtime.workers.envs;
        let env = envs.env_of(CORE).and_then(|env| envs.info(&env));
        match env.map(|env| (env.id, env.state)) {
            Some((_, EnvState::Ready)) => {}
            Some((id, EnvState::Disabled)) => self.runtime.workers.enable(&id),
            _ => {
                let (out, run) = StepRun::scripted();
                out.send(StepEvent::Failed {
                    error: ErrorInfo {
                        kind: ErrorKind::Dependency,
                        message: "Graft's Python parts are not set up yet".into(),
                        detail: None,
                        hint: None,
                    },
                });
                return run;
            }
        }
        // The caller may be the window, which has no tokio runtime.
        let _engine = self.handle.enter();
        self.runtime.run_step(req)
    }
}
