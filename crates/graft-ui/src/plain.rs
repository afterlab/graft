//! What went wrong, in words for anybody, and the one thing that helps. A library's own words ("Http error: io: failed to
//! lookup address information", "fatal: unable to access …") go to the Log, never to a dialog or a notice.

use gpui_kit::*;

use crate::actions;
use crate::bridge::Severity;
use crate::prefs::Page;
use crate::shell::Shell;
use crate::snack;

/// The one action offered beside a problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Help {
    Network,
    Log,
}

impl Help {
    pub fn label(self) -> &'static str {
        match self {
            Help::Network => "Network Settings…",
            Help::Log => "Open Log",
        }
    }

    pub fn action(self) -> Box<dyn Action> {
        match self {
            Help::Network => Box::new(actions::ShowPreferences {
                page: Page::Network,
            }),
            Help::Log => Box::new(actions::ShowLog),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Trouble {
    pub text: String,
    pub help: Option<Help>,
}

const NO_CONNECTION: &[&str] = &[
    "failed to lookup",
    "could not resolve",
    "dns error",
    "name or service not known",
    "no such host",
    "network is unreachable",
    "connection refused",
    "connection reset",
    "failed to connect",
    "couldn't connect",
    "could not connect",
    "error sending request",
    "tcp connect error",
    // The same from Windows.
    "actively refused",
    "unreachable network",
    "unreachable host",
    "forcibly closed",
];
const TOO_SLOW: &[&str] = &["timed out", "timeout", "did not properly respond"];
const NOT_THERE: &[&str] = &[
    "repository not found",
    "does not exist",
    "could not read username",
    "authentication failed",
    "not appear to be a git repository",
    "404",
];
const NO_FILE: &[&str] = &[
    "no such file",
    "cannot find the file",
    "cannot find the path",
];
const NO_ACCESS: &[&str] = &[
    "permission denied",
    "access is denied",
    "read-only file system",
];
const NO_ROOM: &[&str] = &["no space left", "not enough space"];
/// How the raw words of a library look.
const RAW: &[&str] = &[
    "fatal:",
    "error:",
    "::",
    " io: ",
    "git ls-remote",
    "git fetch",
    "os error",
    "{",
    "panicked",
];

/// The problem `raw` in plain words; a sentence that is plain already stays as it is.
pub(crate) fn trouble(raw: &str) -> Trouble {
    let low = raw.to_lowercase();
    let has = |list: &[&str]| list.iter().any(|w| low.contains(w));
    let said = |text: &str, help| Trouble {
        text: text.to_owned(),
        help: Some(help),
    };
    if has(NO_CONNECTION) {
        return said(
            "No connection. Check the network and try again.",
            Help::Network,
        );
    }
    if has(TOO_SLOW) {
        return said(
            "The server did not answer in time. Try again in a moment.",
            Help::Network,
        );
    }
    if low.contains("work offline") {
        return Trouble {
            text: raw.to_owned(),
            help: Some(Help::Network),
        };
    }
    if has(NOT_THERE) {
        return said(
            "There is nothing at that address, or it is private.",
            Help::Log,
        );
    }
    if has(NO_FILE) {
        return said("The file or folder is not there any more.", Help::Log);
    }
    if has(NO_ACCESS) {
        return said("Graft may not read or change files there.", Help::Log);
    }
    if has(NO_ROOM) {
        return said("The disk is full.", Help::Log);
    }
    if has(RAW) {
        return said("It did not work. The Log has the reason.", Help::Log);
    }
    Trouble {
        text: raw.to_owned(),
        help: None,
    }
}

impl Shell {
    /// Something the user asked for did not work: what, why in plain words, and the button that helps. The raw words go
    /// to the Log.
    pub(crate) fn failed(
        &mut self,
        what: &str,
        error: &dyn std::fmt::Display,
        cx: &mut Context<Self>,
    ) {
        let raw = error.to_string();
        let said = trouble(&raw);
        self.bridge.update(cx, |b, cx| {
            b.note(Severity::Error, "app", format!("{what}: {raw}"), cx)
        });
        let help = said.help.unwrap_or(Help::Log);
        let button = snack::Action::new(help.label(), move |window, cx| {
            window.dispatch_action(help.action(), cx)
        });
        let text = format!("{what}. {}", said.text);
        snack::show(Severity::Error, text, vec![button], cx);
    }
}

#[cfg(test)]
mod tests {
    use super::{Help, trouble};

    #[test]
    fn a_librarys_words_never_reach_the_user() {
        let said = |raw: &str| (trouble(raw).text, trouble(raw).help);
        for raw in [
            "Network error: Http error: io: failed to lookup address information: Name or service not known",
            "git ls-remote: fatal: unable to access 'https://github.com/a/b/': Could not resolve host: github.com",
            "Network error: Http error: io: No such host is known. (os error 11001)",
            "Network error: Http error: io: No connection could be made because the target machine actively refused it. (os error 10061)",
            "io: A socket operation was attempted to an unreachable network. (os error 10051)",
            "io: An existing connection was forcibly closed by the remote host. (os error 10054)",
        ] {
            assert_eq!(
                said(raw),
                (
                    "No connection. Check the network and try again.".into(),
                    Some(Help::Network)
                ),
                "{raw}"
            );
        }
        assert_eq!(
            said("git ls-remote: remote: Repository not found.\nfatal: repository 'x' not found").1,
            Some(Help::Log)
        );
        assert_eq!(
            said("git ls-remote: fatal: bad object").0,
            "It did not work. The Log has the reason."
        );
        assert_eq!(
            said("/a/b.graft: No such file or directory (os error 2)").0,
            "The file or folder is not there any more."
        );
        assert_eq!(
            said("/a: Permission denied (os error 13)").0,
            "Graft may not read or change files there."
        );
        // What the engine says in plain words already stays.
        let plain = "It has no graft-plugin.toml, so it is not a Graft plugin.";
        assert_eq!(said(plain), (plain.into(), None));
    }
}
