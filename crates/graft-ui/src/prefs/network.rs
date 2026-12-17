//! Preferences > Network: work offline, a Hugging Face mirror and a Python package index mirror
//! (`graft_core::sources::network`), and every host Graft connects to and when.

use gpui_kit::component::setting::SettingGroup;
use gpui_kit::*;
use graft_core::sources::{NetworkSettings, network};
use graft_tokens as tk;

use super::rows::section;
use super::{Field, PrefsWindow};

/// Every host Graft itself connects to, and when.
const HOSTS: [(&str, &str); 6] = [
    (
        "huggingface.co (or your mirror)",
        "Model downloads you start: starter models, links you paste, models a plugin declares. Your Hugging Face token goes only to huggingface.co, only for gated or private models.",
    ),
    (
        "civitai.com",
        "Installs you start from a Civitai link or version, model information you look up, and Find on Civitai for a workflow's missing model (only its sha256 is sent). The Civitai key, if you set one, goes only there.",
    ),
    ("github.com", "The background update check and updates you install, plugins you install from git, and the uv tool on the first Python setup."),
    ("pypi.org, download.pytorch.org (or your mirror)", "Python packages when an environment is set up or updated, after you agree to the download."),
    ("The link you paste", "Only that file, only when you click Download."),
    ("Nothing else", "No telemetry, no analytics, no crash reports, no usage statistics. Workers run with Hugging Face offline: nodes never download on their own."),
];

impl PrefsWindow {
    pub(super) fn network_page(&self, cx: &Context<Self>) -> Vec<SettingGroup> {
        let connection = [self
            .row("offline", "Work offline", "Graft downloads nothing: no model installs and lookups, no update checks, and Python is set up from what is already on this computer.", cx)
            .words("internet connection airplane")
            .switch(self.net.offline, |this, on, cx| this.save_network("offline", cx, |n| n.offline = on))];
        let mirrors = [
            self.row("hf-mirror", "Hugging Face mirror", "The address models are downloaded from. Empty: huggingface.co.", cx).words("HF_ENDPOINT endpoint proxy url server").field(&self.fields[&Field::HfMirror]),
            self.row("pypi-mirror", "Python package mirror", "The package index Python environments are set up from. Empty: pypi.org.", cx).words("pypi index uv UV_DEFAULT_INDEX proxy url server pip").field(&self.fields[&Field::PypiMirror]),
        ];
        let hosts = HOSTS.iter().map(|(host, when)| self.row(*host, *host, *when, cx).words("privacy telemetry internet"));
        vec![section("Connection", connection), section("Mirrors", mirrors), section("Where Graft connects", hosts)]
    }

    /// Changes the network settings: downloads and update checks read them at every start, Python gets them now.
    pub(super) fn save_network(&mut self, row: &'static str, cx: &mut Context<Self>, change: impl FnOnce(&mut NetworkSettings)) {
        let mut next = self.net.clone();
        change(&mut next);
        match next.save() {
            Ok(()) => {
                if let Some(engine) = self.engine(cx) {
                    engine.set_network(&next);
                }
                self.net = next;
                self.said.remove(row);
                cx.notify();
            }
            Err(e) => self.say(row, format!("cannot save {}: {e}", network::settings_path().display()), tk::ColorRole::Error, cx),
        }
    }

    pub(super) fn save_mirror(&mut self, field: Field, text: &str, cx: &mut Context<Self>) {
        let row = if field == Field::HfMirror { "hf-mirror" } else { "pypi-mirror" };
        match network::check_url(text) {
            Ok(url) => {
                self.fill(field, url.clone().unwrap_or_default());
                self.save_network(row, cx, |n| if field == Field::HfMirror { n.hf_endpoint = url } else { n.pypi_index = url });
            }
            Err(e) => self.say(row, e, tk::ColorRole::Error, cx),
        }
    }
}
