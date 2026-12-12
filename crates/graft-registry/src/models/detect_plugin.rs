//! Detection rules declared by plugins (`PluginManifest.model_rules`): a plugin that loads a new
//! architecture says which header identifies its files. They run after the built-in rules and only
//! for files those do not support (unrecognised, or recognised and listed unsupported), so a plugin
//! can add a family but never relabel a file the built-in nodes load.

use super::{Detected, Header};
use graft_types::{ModelRuleSpec, PluginName};

/// One plugin's rule, as the model registry applies it.
#[derive(Clone, Debug, PartialEq)]
pub struct PluginModelRule {
    pub plugin: PluginName,
    pub spec: ModelRuleSpec,
}

impl PluginModelRule {
    /// The detection when every tensor of the rule is present with its shape.
    pub(super) fn apply(&self, h: &Header) -> Option<Detected> {
        let s = &self.spec;
        if s.tensors.is_empty() {
            return None;
        }
        let prefixes: Vec<&str> = std::iter::once("").chain(s.prefixes.iter().map(String::as_str).filter(|p| !p.is_empty())).collect();
        let matched = prefixes.iter().any(|p| s.tensors.iter().all(|t| tensor_matches(h, p, t)));
        if !matched {
            return None;
        }
        let what = if s.description.is_empty() { s.tensors.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(" + ") } else { s.description.clone() };
        let mut d = Detected::new(s.kind.as_str(), format!("plugin {}: {what}", self.plugin));
        if let Some(arch) = &s.arch {
            d = d.arch(arch.as_str());
        }
        d.subtype = s.subtype.clone();
        d.capabilities = s.capabilities.clone();
        Some(d)
    }
}

fn tensor_matches(h: &Header, prefix: &str, t: &graft_types::TensorRuleSpec) -> bool {
    if let Some(stem) = t.name.strip_suffix('*') {
        return h.has_prefix(&format!("{prefix}{stem}"));
    }
    let Some(meta) = h.tensor(&format!("{prefix}{}", t.name)) else { return false };
    match &t.shape {
        None => true,
        Some(want) => want.len() == meta.shape.len() && want.iter().zip(&meta.shape).all(|(w, have)| w.is_none_or(|w| w == *have)),
    }
}

/// A stable fingerprint of a rule set: the index re-detects its files when the rules change.
pub fn rules_fingerprint(rules: &[PluginModelRule]) -> String {
    let parts: Vec<String> = rules.iter().map(|r| format!("{}={}", r.plugin, serde_json::to_string(&r.spec).unwrap_or_default())).collect();
    blake3::hash(parts.join("\n").as_bytes()).to_hex().to_string()
}
