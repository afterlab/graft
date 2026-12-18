//! Preferences > Variables: the named values workflows read through the Variable node (docs/variables.md).
//! A list (NAME, the value of a plain one, Secret, "Only send to", set or not set), a form to add or edit one, and
//! a .env file to paste or import. A saved secret's value is never shown again, only replaced (an empty field keeps
//! it). Plain values are kept in the data folder, secrets in the OS keychain.

use gpui_kit::component::{Sizable as _, button::Button, setting::SettingGroup};
use gpui_kit::*;
use graft_core::variables::{VariableInfo, parse_env, valid_name};
use graft_tokens as tk;
use std::sync::Mutex;

use super::rows::{Row, section};
use super::{Field, PrefsWindow};

/// A name to offer in the form when the window is shown ("ISEKAI_KEY is not set" on a run's error).
static ADD: Mutex<Option<String>> = Mutex::new(None);

/// Asks the Preferences window to open the form with this name ready to add.
pub(crate) fn ask_to_add(name: &str) {
    *ADD.lock().unwrap_or_else(|e| e.into_inner()) = Some(name.to_owned());
}

fn take_asked() -> Option<String> {
    ADD.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// The sites of a secret as typed: split at commas, spaces and line breaks.
pub(super) fn sites_of(text: &str) -> Vec<String> {
    text.split([',', ' ', '\n', '\t', ';']).map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).collect()
}

/// Whether a name from a .env file is a key, token or password: it is kept as a secret.
pub(super) fn looks_secret(name: &str) -> bool {
    let n = name.to_ascii_uppercase();
    ["KEY", "SECRET", "TOKEN", "PASSWORD", "PASSWD", "PASS"].iter().any(|w| n.contains(w))
}

/// What the form says it stands for.
const NAME_HINT: &str = "API_KEY";
const SITES_HINT: &str = "api.example.com";

/// What an import did.
#[derive(Default)]
pub(super) struct Imported {
    pub saved: Vec<String>,
    pub needs_site: Vec<String>,
    pub failed: Vec<String>,
}

impl Imported {
    fn text(&self) -> (String, tk::ColorRole) {
        let mut parts = Vec::new();
        if !self.saved.is_empty() {
            parts.push(format!("Imported {}.", self.saved.join(", ")));
        }
        if !self.needs_site.is_empty() {
            parts.push(format!(
                "Not imported: {} look like keys and need an Only send to site. Type it in the form above, then import again.",
                self.needs_site.join(", ")
            ));
        }
        if !self.failed.is_empty() {
            parts.push(format!("Could not save {}.", self.failed.join(", ")));
        }
        if parts.is_empty() {
            return ("No NAME=value lines found.".into(), tk::ColorRole::Warn);
        }
        let ink = if self.failed.is_empty() && self.needs_site.is_empty() { tk::ColorRole::Ok } else { tk::ColorRole::Warn };
        (parts.join(" "), ink)
    }
}

/// Saves the lines of a .env text: plain values as they are, keys and tokens as secrets for the sites given
/// (without a site they are left out and named).
pub(super) fn import_env(vars: &graft_core::Variables, text: &str, sites: &[String]) -> Imported {
    let mut out = Imported::default();
    for (name, value) in parse_env(text) {
        let done = if looks_secret(&name) {
            if sites.is_empty() {
                out.needs_site.push(name);
                continue;
            }
            vars.set_secret(&name, Some(&value), sites)
        } else {
            vars.set_plain(&name, &value)
        };
        match done {
            Ok(()) => out.saved.push(name),
            Err(_) => out.failed.push(name),
        }
    }
    out
}

impl PrefsWindow {
    pub(super) fn variables_page(&self, cx: &Context<Self>) -> Vec<SettingGroup> {
        let mut list: Vec<Row> = Vec::new();
        match &self.vars {
            None => list.push(self.row("var-loading", "Reading the variables…", "", cx)),
            Some(Err(e)) => list.push(self.row("var-error", "The variables could not be read", e.clone(), cx).note("The Log has the details.", tk::ColorRole::Error)),
            Some(Ok(vars)) if vars.is_empty() => list.push(self.row(
                "var-none",
                "No variables yet",
                "Add one below, or paste a .env file. A workflow holds only the NAME, so you can share it without your keys.",
                cx,
            )),
            Some(Ok(vars)) => {
                for (i, v) in vars.iter().enumerate() {
                    list.push(self.variable_row(i, v, cx));
                }
            }
        }
        let view = cx.entity();
        let sure = self.var_confirm.clone();
        let _ = (&view, &sure);

        let editing = self.var_editing.clone();
        let saved_secret = self.saved_secret();
        let value_about = match (self.var_secret, saved_secret) {
            (true, true) => "A saved secret is never shown again. Leave this empty to keep it, or type a new value to replace it.",
            (true, false) => "Kept in the OS keychain, never shown again after it is saved.",
            (false, _) => "Plain text, kept in Graft's data folder. A workflow gets it as text.",
        };
        let form = [
            self.row("var-name", if editing.is_some() { "Edit variable" } else { "NAME" }, "Letters, digits and _, not starting with a digit (like an environment variable).", cx)
                .words("variable env environment key add new")
                .field(&self.fields[&Field::VarName]),
            self.row("var-value", "Value", value_about, cx).field(&self.fields[&Field::VarValue]),
            self.row("var-secret", "Secret", "A secret goes to the OS keychain and only to the sites named below; a node can pass it only to a Secret input.", cx)
                .words("password token key keychain")
                .switch(self.var_secret, |this, on, cx| {
                    this.var_secret = on;
                    this.var_mask_dirty = true;
                    cx.notify();
                }),
            self.row("var-sites", "Only send to", "For a secret: the sites it may be sent to, separated by commas (api.example.com, localhost:3000). Graft refuses to send it anywhere else. A secret needs at least one.", cx)
                .words("host domain address allow")
                .field(&self.fields[&Field::VarSites]),
            self.row("var-save", "", "", cx).button("Save", !self.busy, |this, _, cx| this.save_variable(cx)).button("Clear the form", true, |this, _, cx| this.clear_variable_form(cx)),
        ];
        let env = [self
            .row("var-env", ".env file", "Paste or import NAME=value lines. Names that look like keys, tokens or passwords become secrets for the sites typed above; the rest are plain.", cx)
            .words("dotenv import paste")
            .button("Paste .env", !self.busy, |this, _, cx| this.paste_env(cx))
            .button("Import .env File…", !self.busy, |this, _, cx| this.import_env_file(cx))];
        vec![section("Variables", list), section("Add or edit", form), section("Import", env)]
    }

    fn saved_secret(&self) -> bool {
        match (&self.var_editing, &self.vars) {
            (Some(name), Some(Ok(vars))) => vars.iter().any(|v| &v.name == name && v.secret && v.set),
            _ => false,
        }
    }

    fn variable_row(&self, i: usize, v: &VariableInfo, cx: &Context<Self>) -> Row {
        let about = if v.secret {
            let sites = if v.send_to.is_empty() { "no site yet: it is never sent".to_owned() } else { v.send_to.join(", ") };
            format!("Secret. Only sent to {sites}.")
        } else {
            let value = v.value.clone().unwrap_or_default();
            let shown: String = value.chars().take(120).collect();
            if value.is_empty() { "Plain. Empty.".to_owned() } else { format!("Plain. {shown}") }
        };
        let (state, ink) = if v.set { ("Set", tk::ColorRole::Ok) } else { ("Not set: type its value with Edit.", tk::ColorRole::Warn) };
        let view = cx.entity();
        let (edit_name, delete_name) = (v.name.clone(), v.name.clone());
        let confirming = self.var_confirm.as_deref() == Some(v.name.as_str());
        let row = self.row(format!("var-{}", v.name), v.name.clone(), about, cx).words("variable env").note(state, ink);
        let row = if confirming { row.note(format!("Click Confirm to remove {}.", v.name), tk::ColorRole::Warn) } else { row };
        let (v1, v2) = (view.clone(), view);
        row.control(move |_, _| {
            let (view, name) = (v1.clone(), edit_name.clone());
            Button::new(("var-edit", i)).label("Edit").accessibility_label(format!("Edit {name}")).outline().small().on_click(move |_, _, cx| view.update(cx, |this, cx| this.edit_variable(&name, cx))).into_any_element()
        })
        .control(move |_, _| {
            let (view, name) = (v2.clone(), delete_name.clone());
            let (label, said) = if confirming { ("Confirm", format!("Confirm: delete {name}")) } else { ("Delete", format!("Delete {name}")) };
            Button::new(("var-delete", i)).label(label).accessibility_label(said).outline().small().on_click(move |_, _, cx| view.update(cx, |this, cx| this.delete_variable(&name, cx))).into_any_element()
        })
    }

    pub(super) fn load_variables(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        let vars = engine.variables();
        crate::rt::call(cx, async move { vars.list().map_err(|e| e.to_string()) }, |this, got, cx| {
            if let Err(e) = &got
                && !matches!(&this.vars, Some(Err(old)) if old == e)
            {
                let line = format!("Variables: cannot read them: {e}");
                this.bridge.update(cx, |b, cx| b.note(crate::bridge::Severity::Error, "variables", line, cx));
            }
            this.vars = Some(got);
            cx.notify();
        });
    }

    /// Puts the variable in the form: its name, a plain one's value, a secret's sites (its value stays in the keychain).
    fn edit_variable(&mut self, name: &str, cx: &mut Context<Self>) {
        let Some(Ok(vars)) = &self.vars else { return };
        let Some(v) = vars.iter().find(|v| v.name == name).cloned() else { return };
        self.var_confirm = None;
        self.var_editing = Some(v.name.clone());
        self.var_secret = v.secret;
        self.var_mask_dirty = true;
        self.fill(Field::VarName, v.name.clone());
        self.fill(Field::VarValue, v.value.clone().unwrap_or_default());
        self.fill(Field::VarSites, v.send_to.join(", "));
        self.said.remove("var-save");
        cx.notify();
    }

    fn delete_variable(&mut self, name: &str, cx: &mut Context<Self>) {
        if self.var_confirm.as_deref() != Some(name) {
            self.var_confirm = Some(name.to_owned());
            cx.notify();
            return;
        }
        self.var_confirm = None;
        let Some(engine) = self.engine(cx) else { return };
        let (vars, name) = (engine.variables(), name.to_owned());
        let shown = name.clone();
        crate::rt::call(cx, async move { vars.delete(&name).map_err(|e| e.to_string()) }, move |this, done, cx| {
            match done {
                Ok(_) => {
                    if this.var_editing.as_deref() == Some(shown.as_str()) {
                        this.clear_variable_form(cx);
                    }
                    this.say("var-save", format!("Deleted {shown}."), tk::ColorRole::Ok, cx);
                }
                Err(e) => this.say("var-save", e, tk::ColorRole::Error, cx),
            }
            this.load_variables(cx);
        });
    }

    pub(super) fn clear_variable_form(&mut self, cx: &mut Context<Self>) {
        self.var_editing = None;
        self.var_secret = false;
        self.var_mask_dirty = true;
        self.fill(Field::VarName, String::new());
        self.fill(Field::VarValue, String::new());
        self.fill(Field::VarSites, String::new());
        self.said.remove("var-save");
        cx.notify();
    }

    /// The form's Save (also Enter in one of its fields).
    pub(super) fn save_variable(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        let name = self.text(Field::VarName, cx);
        let value = self.fields[&Field::VarValue].read(cx).value().to_string();
        let sites = sites_of(&self.text(Field::VarSites, cx));
        if !valid_name(&name) {
            let said = if name.is_empty() { "Type the variable's NAME first.".to_owned() } else { format!("{name} is not a variable name: letters, digits and _, not starting with a digit.") };
            return self.say("var-save", said, tk::ColorRole::Error, cx);
        }
        let secret = self.var_secret;
        if secret && sites.is_empty() {
            return self.say("var-save", "A secret needs at least one Only send to site (the address it is for, such as api.example.com).", tk::ColorRole::Error, cx);
        }
        let vars = engine.variables();
        self.busy = true;
        cx.notify();
        let shown = name.clone();
        let change = async move {
            if secret {
                vars.set_secret(&name, Some(value.as_str()).filter(|v| !v.is_empty()), &sites).map_err(|e| e.to_string())
            } else {
                vars.set_plain(&name, &value).map_err(|e| e.to_string())
            }
        };
        crate::rt::call(cx, change, move |this, done, cx| {
            this.busy = false;
            match done {
                Ok(()) => {
                    this.clear_variable_form(cx);
                    this.say("var-save", format!("Saved {shown}."), tk::ColorRole::Ok, cx);
                }
                Err(e) => this.say("var-save", e, tk::ColorRole::Error, cx),
            }
            this.load_variables(cx);
        });
    }

    fn paste_env(&mut self, cx: &mut Context<Self>) {
        match cx.read_from_clipboard().and_then(|c| c.text()) {
            Some(text) => self.run_import(text, cx),
            None => self.say("var-env", "The clipboard holds no text.", tk::ColorRole::Warn, cx),
        }
    }

    fn import_env_file(&mut self, cx: &mut Context<Self>) {
        let picked = cx.prompt_for_paths(PathPromptOptions { files: true, directories: false, multiple: false, prompt: None });
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = picked.await else { return };
            let Some(path) = paths.into_iter().next() else { return };
            this.update(cx, |this, cx| match std::fs::metadata(&path) {
                Ok(m) if m.len() > 1 << 20 => this.say("var-env", format!("{} is too big for a .env file.", path.display()), tk::ColorRole::Error, cx),
                _ => match std::fs::read_to_string(&path) {
                    Ok(text) => this.run_import(text, cx),
                    Err(e) => this.say("var-env", format!("Cannot read {}: {e}", path.display()), tk::ColorRole::Error, cx),
                },
            })
            .ok();
        })
        .detach();
    }

    fn run_import(&mut self, text: String, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        let sites = sites_of(&self.text(Field::VarSites, cx));
        let vars = engine.variables();
        self.busy = true;
        cx.notify();
        crate::rt::call(cx, async move { import_env(&vars, &text, &sites) }, |this, done, cx| {
            this.busy = false;
            let (said, ink) = done.text();
            this.say("var-env", said, ink, cx);
            this.load_variables(cx);
        });
    }

    /// At every draw: a name asked for from outside goes into the form; the value field is masked for a secret.
    pub(super) fn variables_draw(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(name) = take_asked() {
            self.clear_variable_form(cx);
            self.fill(Field::VarName, name);
        }
        if std::mem::take(&mut self.var_mask_dirty) {
            let masked = self.var_secret;
            self.fields[&Field::VarValue].update(cx, |s, cx| s.set_masked(masked, window, cx));
        }
        let hint = if self.var_secret && self.saved_secret() { "Saved. Type to replace it." } else if self.var_secret { "Paste the key" } else { "The value" };
        if self.var_hint != hint {
            self.var_hint = hint;
            self.fields[&Field::VarValue].update(cx, |s, cx| s.set_placeholder(hint, window, cx));
        }
    }
}

pub(super) fn field_hints() -> [(Field, &'static str); 3] {
    [(Field::VarName, NAME_HINT), (Field::VarValue, "The value"), (Field::VarSites, SITES_HINT)]
}

#[cfg(test)]
mod tests {
    use super::{ask_to_add, import_env, sites_of, take_asked};
    use graft_core::variables::{MemorySecrets, Variables};
    use std::sync::Arc;

    fn store(tag: &str) -> (Variables, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("graft-ui-vars-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        (Variables::new(dir.join("variables.toml"), Arc::new(MemorySecrets::default())), dir)
    }

    #[test]
    fn sites_are_split_at_commas_and_spaces() {
        assert_eq!(sites_of("a.example, b.example:8080  c.example\n"), vec!["a.example", "b.example:8080", "c.example"]);
        assert!(sites_of(" , ").is_empty());
    }

    #[test]
    fn a_env_file_keeps_keys_as_secrets_only_with_a_site() {
        let (vars, dir) = store("env");
        let text = "# comment\nAPI_URL=https://api.example.com\nexport API_KEY=\"abc123\"\nbad line\nS3_SECRET_KEY=xyz\n";
        let none = import_env(&vars, text, &[]);
        assert_eq!(none.saved, vec!["API_URL"]);
        assert_eq!(none.needs_site, vec!["API_KEY", "S3_SECRET_KEY"]);
        let all = import_env(&vars, text, &["api.example.com".to_owned()]);
        assert_eq!(all.saved, vec!["API_URL", "API_KEY", "S3_SECRET_KEY"]);
        let list = vars.list().unwrap();
        let key = list.iter().find(|v| v.name == "API_KEY").unwrap();
        assert!(key.secret && key.set && key.value.is_none() && key.send_to == vec!["api.example.com".to_owned()]);
        assert_eq!(list.iter().find(|v| v.name == "API_URL").unwrap().value.as_deref(), Some("https://api.example.com"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_name_asked_for_is_taken_once() {
        ask_to_add("ISEKAI_KEY");
        assert_eq!(take_asked().as_deref(), Some("ISEKAI_KEY"));
        assert_eq!(take_asked(), None);
    }
}
