//! Preferences > Network: work offline, a Hugging Face mirror and a Python package index mirror
//! (`graft_core::sources::network`), and every host Graft connects to and when.

use gpui_kit::*;
use graft_core::sources::{NetworkSettings, network};

use super::rows::{Row, Section, section};
use super::PrefsWindow;
use crate::dialog::form::{Field, Form, Problem};

/// Names of sites, not settings.
pub(super) const HOSTS_TITLE: &str = "Where Graft connects";

/// Every host Graft itself connects to, and when.
const HOSTS: [(&str, &str); 6] = [
    (
        "huggingface.co (or your mirror)",
        "Model downloads you start: models a plugin declares, links you paste. Your Hugging Face token goes only to huggingface.co, only for gated or private models.",
    ),
    (
        "civitai.com",
        "Installs you start from a Civitai link, model information you look up, and Find on Civitai for a missing model (only its fingerprint is sent). Your Civitai key goes only there.",
    ),
    ("github.com", "The background update check and updates you install, plugins you install from git, and the uv tool on the first Python setup."),
    ("pypi.org, download.pytorch.org (or your mirror)", "Python packages when an environment is set up or updated, after you agree to the download."),
    ("The link you paste", "Only that file, only when you click Download."),
    ("Nothing else", "No telemetry, no analytics, no crash reports, no usage statistics. Workers run with Hugging Face offline: nodes never download on their own."),
];

/// An address packages or models come from instead of the usual one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mirror {
    HuggingFace,
    Python,
}

impl Mirror {
    pub fn row(self) -> &'static str {
        match self {
            Mirror::HuggingFace => "hf-mirror",
            Mirror::Python => "pypi-mirror",
        }
    }

    fn title(self) -> &'static str {
        match self {
            Mirror::HuggingFace => "Hugging Face mirror",
            Mirror::Python => "Python package mirror",
        }
    }

    /// The usual address, shown while no mirror is set.
    fn usual(self) -> &'static str {
        match self {
            Mirror::HuggingFace => network::DEFAULT_HF_ENDPOINT,
            Mirror::Python => "https://pypi.org/simple",
        }
    }

    fn of(self, net: &mut NetworkSettings) -> &mut Option<String> {
        match self {
            Mirror::HuggingFace => &mut net.hf_endpoint,
            Mirror::Python => &mut net.pypi_index,
        }
    }
}

impl PrefsWindow {
    pub(super) fn network_page(&self, cx: &Context<Self>) -> Vec<Section> {
        let connection = [self
            .row("offline", "Work offline", "Graft downloads nothing: no models, no update checks, and Python is set up from what is already on this computer.", cx)
            .words("internet connection airplane")
            .switch(self.net.offline, |this, on, cx| this.save_network("offline", cx, |n| n.offline = on))
            .reset(self.net.offline, |this, _, cx| this.save_network("offline", cx, |n| n.offline = false))];
        let mirrors = [
            self.mirror_row(Mirror::HuggingFace, "The address models are downloaded from.", cx).words("HF_ENDPOINT endpoint proxy url server"),
            self.mirror_row(Mirror::Python, "The address Python packages are downloaded from.", cx).words("pypi index uv UV_DEFAULT_INDEX proxy url server pip"),
        ];
        let hosts = HOSTS.iter().map(|(host, when)| self.row(*host, *host, *when, cx).words("privacy telemetry internet"));
        vec![section("Connection", connection), section("Mirrors", mirrors), section(HOSTS_TITLE, hosts)]
    }

    fn mirror_row(&self, mirror: Mirror, about: &'static str, cx: &Context<Self>) -> Row {
        let set = mirror.of(&mut self.net.clone()).clone();
        self.row(mirror.row(), mirror.title(), about, cx)
            .reset(set.is_some(), move |this, _, cx| this.save_network(mirror.row(), cx, |n| *mirror.of(n) = None))
            .path(set.unwrap_or_else(|| mirror.usual().to_owned()))
            .button("Change…", true, move |this, window, cx| this.change_mirror(mirror, window, cx))
    }

    pub(super) fn change_mirror(&mut self, mirror: Mirror, window: &mut Window, cx: &mut Context<Self>) {
        let (view, now) = (cx.entity(), mirror.of(&mut self.net.clone()).clone().unwrap_or_default());
        Form::new(mirror.title())
            .about("Leave it empty for the usual address.")
            .field(Field::new("address", "Address").value(now).hint(mirror.usual()))
            .open(window, cx, move |values, _, cx| {
                Task::ready(match network::check_url(values.text("address")) {
                    Ok(url) => {
                        view.update(cx, |this, cx| this.save_network(mirror.row(), cx, |n| *mirror.of(n) = url));
                        Ok(())
                    }
                    Err(why) => Err(Problem::at("address", why)),
                })
            });
    }

    /// Changes the network settings: downloads and update checks read them at every start, Python gets them now.
    pub(super) fn save_network(&mut self, row: &'static str, cx: &mut Context<Self>, change: impl FnOnce(&mut NetworkSettings)) {
        let mut next = self.net.clone();
        change(&mut next);
        let kept = next.save().map_err(|e| e.to_string());
        if kept.is_ok() {
            if let Some(engine) = self.engine(cx) {
                engine.set_network(&next);
            }
            self.net = next;
        }
        self.done(row, kept, cx);
    }
}
