//! Variables as the nodes see them: a name that is plain text or a secret. The app gives the store
//! (`graft_core::Variables`: plain values in a file, secrets in the system keychain); tests give
//! [`MemoryVariables`]. The real system environment is never read.

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, Mutex, RwLock},
};

/// What a variable is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VarKind {
    Plain(String),
    /// The value lives in the keychain; it is sent only to these sites (hosts, `host:port` or addresses).
    Secret {
        send_to: Vec<String>,
    },
}

/// The store the nodes read. Errors are one sentence for the user and never hold a secret.
pub trait Variables: Send + Sync {
    /// The variable named `name`; `None` when there is none.
    fn lookup(&self, name: &str) -> Result<Option<VarKind>, String>;
    /// A secret's value, read at the moment of sending; `None` when nothing is stored for it.
    fn secret_value(&self, name: &str) -> Result<Option<String>, String>;
}

static INSTALLED: RwLock<Option<Arc<dyn Variables>>> = RwLock::new(None);

/// Gives the nodes the app's variables (called once when the engine starts).
pub fn install(vars: Arc<dyn Variables>) {
    *INSTALLED.write().unwrap_or_else(|e| e.into_inner()) = Some(vars);
}

pub(crate) fn installed() -> Result<Arc<dyn Variables>, String> {
    INSTALLED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .ok_or_else(|| "variables are not available in this program".to_owned())
}

/// The message for a name nothing is stored under; the app recognises it with [`not_set_name`].
pub fn not_set(name: &str) -> String {
    format!("{name} is not set. Add it in Preferences > Variables.")
}

/// The variable name of a [`not_set`] message (the app offers a button to Preferences > Variables).
pub fn not_set_name(message: &str) -> Option<&str> {
    let i = message.find(" is not set. Add it in Preferences > Variables.")?;
    let head = &message[..i];
    let name = head.rsplit([' ', ':']).next().unwrap_or(head);
    valid_name(name).then_some(name)
}

/// A variable name: a letter or _, then letters, digits or _ (like an environment variable), at most 128.
pub fn valid_name(name: &str) -> bool {
    let mut chars = name.chars();
    name.len() <= 128
        && chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// A secret's value with its name; `Debug` and `Display` show the name only.
#[derive(Clone)]
pub struct Secret {
    pub name: String,
    value: String,
    send_to: Vec<String>,
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Secret({})", self.name)
    }
}

impl Secret {
    /// A value to hide under a secret's name (a derived form, such as basic sign-in's `user:password`).
    pub(crate) fn internal(name: &str, value: &str) -> Secret {
        Secret {
            name: name.to_owned(),
            value: value.to_owned(),
            send_to: Vec::new(),
        }
    }

    pub fn value(&self) -> &str {
        &self.value
    }

    /// Refuses before anything is sent when `host` (and `port`) is not one of the secret's sites.
    pub fn check_site(&self, host: &str, port: Option<u16>) -> Result<(), String> {
        if self.send_to.is_empty() {
            return Err(format!(
                "{} has no \"Only send to\" site: add the site it is for in Preferences > Variables",
                self.name
            ));
        }
        if self.send_to.iter().any(|s| site_matches(s, host, port)) {
            return Ok(());
        }
        Err(format!(
            "{} may only be sent to {}, not to {host}: Graft sent nothing",
            self.name,
            self.send_to.join(", ")
        ))
    }
}

/// `example.com`, `example.com:8443`, `https://example.com/…` against a request's host and port. The host
/// compares without case; a site with a port matches that port only.
pub fn site_matches(site: &str, host: &str, port: Option<u16>) -> bool {
    let s = site.trim();
    let s = s.split_once("://").map_or(s, |(_, rest)| rest);
    let s = s.split(['/', '?', '#']).next().unwrap_or_default();
    let s = s.rsplit_once('@').map_or(s, |(_, h)| h);
    let (h, p) = match s.strip_prefix('[') {
        Some(v6) => match v6.split_once(']') {
            Some((h, rest)) => (h, rest.strip_prefix(':')),
            None => return false,
        },
        None => match s.rsplit_once(':') {
            Some((h, p)) if !h.contains(':') => (h, Some(p)),
            _ => (s, None),
        },
    };
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if h.is_empty() || !h.eq_ignore_ascii_case(host) {
        return false;
    }
    match p {
        None => true,
        Some(p) => p.parse::<u16>().ok().is_some_and(|p| Some(p) == port),
    }
}

/// Reads the variable behind a Secret socket (its value carries the name only).
pub fn resolve_secret(vars: &dyn Variables, name: &str) -> Result<Secret, String> {
    match vars.lookup(name)? {
        None => Err(not_set(name)),
        Some(VarKind::Plain(_)) => Err(format!(
            "{name} is a plain variable, not a secret: mark it Secret in Preferences > Variables (and give it its \"Only send to\" site)"
        )),
        Some(VarKind::Secret { send_to }) => match vars.secret_value(name)? {
            Some(value) if !value.is_empty() => Ok(Secret {
                name: name.to_owned(),
                value,
                send_to,
            }),
            _ => Err(not_set(name)),
        },
    }
}

/// Replaces every secret value (and its Base64 forms) in `text` with `[NAME]`: server answers and error
/// messages pass through this before anyone sees them.
pub fn redact(text: &str, secrets: &[&Secret]) -> String {
    let mut out = text.to_owned();
    for s in secrets {
        if s.value.len() < 4 {
            continue;
        }
        let mark = format!("[{}]", s.name);
        out = out.replace(&s.value, &mark);
        out = out.replace(&crate::base64(s.value.as_bytes()), &mark);
    }
    out
}

/// An in-memory store (tests, and programs without a keychain).
#[derive(Default)]
pub struct MemoryVariables {
    vars: Mutex<BTreeMap<String, (VarKind, Option<String>)>>,
}

impl MemoryVariables {
    pub fn set_plain(&self, name: &str, value: &str) {
        self.vars
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name.to_owned(), (VarKind::Plain(value.to_owned()), None));
    }

    pub fn set_secret(&self, name: &str, value: &str, send_to: &[&str]) {
        let send_to = send_to.iter().map(|s| (*s).to_owned()).collect();
        self.vars.lock().unwrap_or_else(|e| e.into_inner()).insert(
            name.to_owned(),
            (VarKind::Secret { send_to }, Some(value.to_owned())),
        );
    }
}

impl Variables for MemoryVariables {
    fn lookup(&self, name: &str) -> Result<Option<VarKind>, String> {
        Ok(self
            .vars
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .map(|(k, _)| k.clone()))
    }

    fn secret_value(&self, name: &str) -> Result<Option<String>, String> {
        Ok(self
            .vars
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .and_then(|(_, v)| v.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sites_match_by_host_and_port() {
        assert!(site_matches("example.com", "EXAMPLE.com", Some(443)));
        assert!(site_matches("https://example.com/api", "example.com", None));
        assert!(site_matches("localhost:8080", "localhost", Some(8080)));
        assert!(!site_matches("localhost:8080", "localhost", Some(9090)));
        assert!(!site_matches("example.com", "example.com.evil.net", None));
        assert!(!site_matches("example.com", "api.example.com", None));
        assert!(!site_matches("", "example.com", None));
        assert!(site_matches("[::1]:3000", "[::1]", Some(3000)));
    }

    #[test]
    fn names_and_messages() {
        assert!(valid_name("ISEKAI_KEY") && valid_name("_x1"));
        assert!(!valid_name("1X") && !valid_name("A-B") && !valid_name(""));
        let msg = format!("n_http: {}", not_set("ISEKAI_KEY"));
        assert_eq!(not_set_name(&msg), Some("ISEKAI_KEY"));
        assert_eq!(not_set_name("something else"), None);
    }

    #[test]
    fn secrets_resolve_check_and_redact() {
        let vars = MemoryVariables::default();
        vars.set_secret("KEY", "sk-live-123456", &["api.example.com"]);
        vars.set_plain("URL", "https://api.example.com");
        let s = resolve_secret(&vars, "KEY").unwrap();
        assert_eq!(format!("{s:?}"), "Secret(KEY)");
        assert!(s.check_site("api.example.com", Some(443)).is_ok());
        let refused = s.check_site("evil.example.net", None).unwrap_err();
        assert!(refused.contains("KEY may only be sent to api.example.com"));
        assert!(!refused.contains("sk-live"));
        assert!(
            resolve_secret(&vars, "URL")
                .unwrap_err()
                .contains("not a secret")
        );
        assert_eq!(resolve_secret(&vars, "NOPE").unwrap_err(), not_set("NOPE"));
        let echoed = format!(
            "bad key sk-live-123456 / {}",
            crate::base64(b"sk-live-123456")
        );
        assert_eq!(redact(&echoed, &[&s]), "bad key [KEY] / [KEY]");
    }
}
