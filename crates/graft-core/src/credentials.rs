//! Credential-store facade over the OS keychain (Secret Service on Linux, Credential Manager on
//! Windows, Keychain on macOS). Secrets live only there: documents, config files, logs and events never
//! hold one, and nothing in this module prints a secret (`Debug` shows the service name only).
//! No prototype node uses it; it is the one place a later API-key setting would go through.

use keyring::Error as KeyError;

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
        self.entry(account)?.set_password(secret).map_err(map)
    }

    /// `Ok(None)` when nothing is stored under this name.
    pub fn get(&self, account: &str) -> Result<Option<String>, CredentialError> {
        match self.entry(account)?.get_password() {
            Ok(secret) => Ok(Some(secret)),
            Err(KeyError::NoEntry) => Ok(None),
            Err(e) => Err(map(e)),
        }
    }

    /// True when an entry existed and was removed.
    pub fn delete(&self, account: &str) -> Result<bool, CredentialError> {
        match self.entry(account)?.delete_credential() {
            Ok(()) => Ok(true),
            Err(KeyError::NoEntry) => Ok(false),
            Err(e) => Err(map(e)),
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

async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, CredentialError> + Send + 'static,
) -> Result<T, CredentialError> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| CredentialError::Backend(e.to_string()))?
}
