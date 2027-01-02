//! The starter graphs shipped with the app as the start screen, the Templates panel and the recipes show them, and
//! the names workflows go by.

use graft_core::templates::{Template as Shipped, TemplateModel};
pub use graft_core::templates::examples_dir;
use graft_graph::GraphDoc;
use graft_registry::ModelEntry;

#[derive(Clone, Debug)]
pub struct Template {
    shipped: Shipped,
    /// Model inputs the template names (kind, arch), for the card's "needs" line.
    pub needs: Vec<String>,
}

impl std::ops::Deref for Template {
    type Target = Shipped;

    fn deref(&self) -> &Shipped {
        &self.shipped
    }
}

impl std::ops::DerefMut for Template {
    fn deref_mut(&mut self) -> &mut Shipped {
        &mut self.shipped
    }
}

/// Every shipped template.
pub fn templates() -> Vec<Template> {
    graft_core::templates::templates().into_iter().map(Template::new).collect()
}

/// The models of a template in words, each once: "SDXL checkpoint".
pub(crate) fn needs_of(models: &[TemplateModel]) -> Vec<String> {
    let mut needs: Vec<String> = Vec::new();
    for model in models {
        let kind = crate::display::words(&model.kind);
        let label = match &model.arch {
            Some(a) => format!("{} {kind}", crate::models::arch_label(a)),
            None => kind,
        };
        if !needs.contains(&label) {
            needs.push(label);
        }
    }
    needs
}

impl Template {
    fn new(shipped: Shipped) -> Self {
        let needs = needs_of(&shipped.models);
        Self { shipped, needs }
    }

    /// What a search looks through, in small letters.
    pub fn key(&self) -> String {
        let (tags, needs) = (self.tags.join(" "), self.needs.join(" "));
        format!("{} {tags} {needs}", self.title).to_lowercase()
    }

    /// A new document from the template, its model slots filled from `models` where a supported file of the right
    /// kind and architecture exists.
    pub fn instantiate(&self, models: &[ModelEntry]) -> GraphDoc {
        let mut graph = self.new_document();
        graft_registry::fill_open_slots(&mut graph, models);
        graph
    }
}

/// Whether `path` is one of the shipped examples (a file directly in the examples folder).
pub use graft_core::templates::is_shipped;

/// The one name a workflow goes by in tabs, the tab list, the switcher, File > Open Recent and the Workflows
/// panel: the title for a shipped example (its file is not the user's to name) and for a workflow with no file,
/// the file name for the user's own files. `shipped` says whether `path` is an example.
pub fn display_name(path: Option<&std::path::Path>, meta_title: &str, shipped: bool) -> String {
    let title = (!meta_title.is_empty()).then(|| meta_title.to_owned());
    match path {
        Some(path) if !shipped => graft_types::docfile::stem(path).or(title),
        Some(path) => title.or_else(|| graft_types::docfile::stem(path)),
        None => title,
    }
    .unwrap_or_else(|| "Untitled".to_owned())
}

#[cfg(test)]
mod input_tests {
    use super::templates;
    use graft_graph::Input;
    use serde_json::Value;

    /// Every file a template starts with is shipped, and a new document from the template finds it.
    #[test]
    fn a_new_document_finds_the_files_its_template_names() {
        let mut seen = 0;
        for template in templates() {
            let graph = template.instantiate(&[]);
            for (id, node) in &graph.nodes {
                for (port, input) in &node.inputs {
                    if let Input::Const { value } = input
                        && let Some(path) = value.get("path").and_then(Value::as_str)
                    {
                        let file = std::path::Path::new(path);
                        assert!(file.is_absolute() && file.is_file(), "{}: {id}.{port} names {path}, which is not shipped", template.name);
                        seen += 1;
                    }
                }
            }
        }
        assert!(seen > 10, "only {seen} files found in the templates");
    }

    /// What a template's settings show as their default is what its nodes hold: a prompt in the one and nothing in the
    /// other starts a run without a prompt.
    #[test]
    fn the_defaults_of_a_template_are_the_values_of_its_nodes() {
        let mut seen = 0;
        for template in templates() {
            for input in &template.graph.interface.inputs {
                let Some(default) = &input.port.default else { continue };
                for bind in &input.bind {
                    let node = template.graph.nodes.iter().find(|(id, _)| id.to_string() == bind.node.to_string());
                    let value = node.and_then(|(_, n)| n.inputs.iter().find(|(p, _)| p.to_string() == bind.port.to_string()));
                    if let Some((_, Input::Const { value })) = value {
                        assert_eq!(value, default, "{}: {bind}", template.name);
                        seen += 1;
                    }
                }
            }
        }
        assert!(seen > 100, "only {seen} defaults found in the templates");
    }
}

#[cfg(test)]
mod name_tests {
    use super::display_name;
    use std::path::Path;

    #[test]
    fn one_name_everywhere() {
        let file = Some(Path::new("/x/krea-2-raw-apg.graft"));
        assert_eq!(display_name(file, "Krea 2 Raw", true), "Krea 2 Raw", "an example: its title");
        assert_eq!(display_name(file, "", true), "krea-2-raw-apg", "an example without one: its file name");
        assert_eq!(display_name(file, "Krea 2 Raw", false), "krea-2-raw-apg", "your file: its file name");
        assert_eq!(display_name(None, "From a template", false), "From a template");
        assert_eq!(display_name(None, "", false), "Untitled");
    }
}

/// Where File > Open starts: `dir`, or the examples folder when `dir` is only the working directory (nothing
/// opened or saved yet), so a first-time user finds the examples.
pub fn open_dir(dir: std::path::PathBuf) -> std::path::PathBuf {
    if std::env::current_dir().is_ok_and(|cwd| cwd == dir) { examples_dir().unwrap_or(dir) } else { dir }
}
