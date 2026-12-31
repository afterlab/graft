//! What went wrong, in words for anybody, and the one thing that helps. A library's own words ("Http error: io: failed to
//! lookup address information", "fatal: unable to access …") go to the Log, never to a dialog or a notice.

use gpui_kit::*;

use crate::actions;
use crate::prefs::Page;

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
];
const TOO_SLOW: &[&str] = &["timed out", "timeout"];
const NOT_THERE: &[&str] = &[
    "repository not found",
    "does not exist",
    "could not read username",
    "authentication failed",
    "not appear to be a git repository",
    "404",
];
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
    if has(RAW) {
        return said("It did not work. The Log has the reason.", Help::Log);
    }
    Trouble {
        text: raw.to_owned(),
        help: None,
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
        // What the engine says in plain words already stays.
        let plain = "It has no graft-plugin.toml, so it is not a Graft plugin.";
        assert_eq!(said(plain), (plain.into(), None));
    }
}
