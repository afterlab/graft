//! Credential-store facade over the OS keychain (Secret Service on Linux, Credential Manager on
//! Windows, Keychain on macOS). Secrets live only there: documents, config files, logs and events never
//! hold one, and nothing in this module prints a secret (`Debug` shows the service name only).
//! No prototype node uses it; it is the one place a later API-key setting would go through.

use std::sync::{Mutex, MutexGuard, PoisonError};

use keyring::Error as KeyError;

/// Held for one whole keychain operation, a delete together with the read that confirms it. The keychains do
/// not order calls that come from several threads at once: on Windows a secret deleted on one thread could be
/// read again after another thread had saved a different one.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn one_at_a_time() -> MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Clone, Debug, thiserror::Error)]
pub enum CredentialError {
    /// No keychain service answers (no Secret Service running, locked and no prompt available, no
    /// session bus). Nothing was stored or read.
    #[error(
        "the OS keychain is not available: {0}. Start a Secret Service provider (for example GNOME Keyring or KeePassXC) and unlock it, then try again"
    )]
    Unavailable(String),
    #[error("keychain error: {0}")]
    Backend(String),
    #[error("{0}")]
    Invalid(String),
}

fn map(e: KeyError) -> CredentialError {
    match e {
        KeyError::NoStorageAccess(inner) => CredentialError::Unavailable(inner.to_string()),
        KeyError::PlatformFailure(inner) => {
            let text = inner.to_string();
            // A missing service surfaces as a platform failure on some backends.
            if text.contains("org.freedesktop.secrets")
                || text.contains("ServiceUnknown")
                || text.contains("No such file")
                || text.contains("DBUS_SESSION_BUS_ADDRESS")
            {
                CredentialError::Unavailable(text)
            } else {
                CredentialError::Backend(text)
            }
        }
        other => CredentialError::Backend(other.to_string()),
    }
}

#[derive(Clone, Debug)]
pub struct CredentialStore {
    service: String,
}

impl Default for CredentialStore {
    fn default() -> Self {
        Self::new("graft")
    }
}

impl CredentialStore {
    /// `service` groups the entries in the keychain (`graft` for the app).
    pub fn new(service: impl Into<String>) -> Self {
        Self {
            service: service.into(),
        }
    }

    fn entry(&self, account: &str) -> Result<keyring::Entry, CredentialError> {
        if account.trim().is_empty() || account.len() > 256 || account.contains('\0') {
            return Err(CredentialError::Invalid(
                "a credential name is 1 to 256 characters without NUL".into(),
            ));
        }
        keyring::Entry::new(&self.service, account).map_err(map)
    }

    pub fn set(&self, account: &str, secret: &str) -> Result<(), CredentialError> {
        let entry = self.entry(account)?;
        let _turn = one_at_a_time();
        entry.set_password(secret).map_err(map)
    }

    /// `Ok(None)` when nothing is stored under this name.
    pub fn get(&self, account: &str) -> Result<Option<String>, CredentialError> {
        let entry = self.entry(account)?;
        let _turn = one_at_a_time();
        read(&entry)
    }

    /// True when an entry existed and was removed.
    pub fn delete(&self, account: &str) -> Result<bool, CredentialError> {
        let entry = self.entry(account)?;
        let _turn = one_at_a_time();
        let remove = || match entry.delete_credential() {
            Ok(()) => Ok(true),
            Err(KeyError::NoEntry) => Ok(false),
            Err(e) => Err(map(e)),
        };
        if cfg!(windows) {
            // The Credential Manager is another process, and other programs write to it too.
            delete_until_gone(remove, || Ok(read(&entry)?.is_none()))
        } else {
            remove()
        }
    }

    /// The calls block on the keychain service, so the UI uses these on the blocking pool.
    pub async fn set_async(&self, account: String, secret: String) -> Result<(), CredentialError> {
        let me = self.clone();
        blocking(move || me.set(&account, &secret)).await
    }

    pub async fn get_async(&self, account: String) -> Result<Option<String>, CredentialError> {
        let me = self.clone();
        blocking(move || me.get(&account)).await
    }

    pub async fn delete_async(&self, account: String) -> Result<bool, CredentialError> {
        let me = self.clone();
        blocking(move || me.delete(&account)).await
    }
}

fn read(entry: &keyring::Entry) -> Result<Option<String>, CredentialError> {
    match entry.get_password() {
        Ok(secret) => Ok(Some(secret)),
        Err(KeyError::NoEntry) => Ok(None),
        Err(e) => Err(map(e)),
    }
}

/// Deletes until a read finds nothing. A secret that stays is an error, never a quiet success.
fn delete_until_gone(
    mut remove: impl FnMut() -> Result<bool, CredentialError>,
    mut gone: impl FnMut() -> Result<bool, CredentialError>,
) -> Result<bool, CredentialError> {
    let mut removed = false;
    for attempt in 0..10u64 {
        if attempt > 0 {
            std::thread::sleep(std::time::Duration::from_millis(20 * attempt));
        }
        removed |= remove()?;
        if gone()? {
            return Ok(removed);
        }
    }
    Err(CredentialError::Backend(
        "the entry is still there after it was deleted; remove it in the Credential Manager".into(),
    ))
}

async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, CredentialError> + Send + 'static,
) -> Result<T, CredentialError> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| CredentialError::Backend(e.to_string()))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_secret_that_lingers_is_deleted_again() {
        let mut reads = 0;
        let removed = delete_until_gone(
            || Ok(true),
            || {
                reads += 1;
                Ok(reads == 3)
            },
        );
        assert!(removed.unwrap());
        assert_eq!(reads, 3);
    }

    #[test]
    fn nothing_to_delete_is_not_an_error() {
        assert!(!delete_until_gone(|| Ok(false), || Ok(true)).unwrap());
    }

    #[test]
    fn a_secret_that_stays_is_an_error() {
        assert!(delete_until_gone(|| Ok(true), || Ok(false)).is_err());
    }
}
