//! Small helpers shared by the facade: errors, locks, id generation (file helpers come from
//! `graft_types::fs_util`).

use crate::CoreError;
pub(crate) use graft_types::fs_util::{rfc3339_now, write_atomic};
use std::{fmt::Display, sync::Mutex, sync::MutexGuard};

/// Lock a std mutex, recovering the data if a panicking task poisoned it (every critical section
/// leaves the state consistent).
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn io_err(what: impl Display, e: impl Display) -> CoreError {
    CoreError::Io {
        message: format!("{what}: {e}"),
    }
}

pub(crate) fn other(message: impl Into<String>) -> CoreError {
    CoreError::Other {
        message: message.into(),
    }
}

/// A short unique id with a one-letter prefix (`d3f9a1c07b2e`).
pub(crate) fn short_id(prefix: char) -> String {
    let u = uuid::Uuid::now_v7().simple().to_string();
    format!("{prefix}{}", &u[u.len() - 12..])
}
