//! Preferences > Variables: the named values workflows read through the Variable node (docs/variables.md).
//! A list (NAME, the value of a plain one, where a secret may go, "No value yet"), a dialog to add or edit one, and a
//! .env file to paste or import. A saved secret's value is never shown again, only replaced (an empty field keeps it). Plain values are kept in the data folder, secrets in the OS keychain.

use gpui_kit::*;
use graft_core::variables::{VariableInfo, parse_env, valid_name};
use graft_tokens as tk;
use std::sync::Mutex;

use super::rows::{Row, Section, section};
use super::{PrefsWindow, answer};
use crate::dialog::form::{Field, Form, Problem};
use crate::dialog::{self, Ask};

/// A name to offer in the dialog when the window is shown ("ISEKAI_KEY is not set" on a run's error).
static ADD: Mutex<Option<String>> = Mutex::new(None);

/// Asks the Preferences window to open the dialog with this name ready to add.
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

const LIST: &str = "variables";
const ENV: &str = "var-env";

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
                "Not imported: {} look like keys and need a site they may be sent to. Import again and name it.",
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
    pub(super) fn variables_page(&self, cx: &Context<Self>) -> Vec<Section> {
        let list: Vec<Row> = match &self.vars {
            None => vec![self.row(LIST, "Reading the variables…", "", cx)],
            Some(Err(_)) => vec![self.row(LIST, "The variables could not be read", "The Log has the reason.", cx)],
            Some(Ok(vars)) if vars.is_empty() => {
                vec![self.row(LIST, "No variables yet", "Keys and addresses your workflows use. A workflow holds only the name, so you can share it without your keys.", cx).words("env environment")]
            }
            Some(Ok(vars)) => vars.iter().map(|v| self.variable_row(v, cx)).collect(),
        };
        let ready = self.engine(cx).is_some() && !self.busy;
        let env = [self
            .row(ENV, ".env file", "NAME=value lines, from a file or the clipboard.", cx)
            .words("dotenv import paste variables")
            .button("Paste…", ready, |this, window, cx| this.paste_env(window, cx))
            .button("Import File…", ready, |this, window, cx| this.import_env_file(window, cx))];
        vec![section("Your variables", list).action("Add Variable…", ready, |this, window, cx| this.ask_variable(None, String::new(), window, cx)), section("Import", env)]
    }

    fn variable_row(&self, v: &VariableInfo, cx: &Context<Self>) -> Row {
        let about = if v.secret {
            match v.send_to.is_empty() {
                true => "Secret, for no site yet: it is never sent.".to_owned(),
                false => format!("Secret, sent only to {}.", v.send_to.join(", ")),
            }
        } else {
            let value = v.value.clone().unwrap_or_default();
            if value.is_empty() { "Empty".to_owned() } else { value.chars().take(120).collect() }
        };
        let row = self.row(format!("var-{}", v.name), v.name.clone(), about, cx).words("variable env environment");
        let row = if v.set { row } else { row.note("No value yet", tk::ColorRole::Warn) };
        let (edit, gone) = (v.clone(), v.name.clone());
        row.button("Edit…", !self.busy, move |this, window, cx| this.ask_variable(Some(edit.clone()), String::new(), window, cx))
            .button("Remove…", !self.busy, move |this, window, cx| this.ask_remove_variable(gone.clone(), window, cx))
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

    /// The dialog to add a variable (`name` is offered), or to change `old`. A saved secret is never shown: its field is
    /// empty, and stays so to keep it.
    pub(super) fn ask_variable(&mut self, old: Option<VariableInfo>, name: String, window: &mut Window, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        let view = cx.weak_entity();
        let kept_secret = old.as_ref().is_some_and(|v| v.secret && v.set);
        let title = match &old {
            Some(v) => format!("Edit {}", v.name),
            None => "Add a variable".to_owned(),
        };
        let (value, secret, sites) = old.as_ref().map(|v| (v.value.clone().unwrap_or_default(), v.secret, v.send_to.join(", "))).unwrap_or_default();
        let name = old.as_ref().map_or(name, |v| v.name.clone());
        let before = old.map(|v| v.name);
        Form::new(title)
            .field(Field::new("name", "Name").about("Letters, digits and _, such as API_KEY.").hint("API_KEY").value(name))
            .field(Field::new("value", "Value").verbatim().value(value).secret_when(|v| v.on("secret")).hint_when(move |v| match (v.on("secret"), kept_secret) {
                (true, true) => "Saved. Type to replace it.".into(),
                _ => "".into(),
            }))
            .field(Field::switch("secret", "Secret", secret).about("For a key or a password. It is kept in the keychain of your system and never shown again."))
            .field(Field::new("sites", "Only send to").about("The sites that may get it, separated by commas. Graft sends it nowhere else.").hint("api.example.com").value(sites).when(|v| v.on("secret")))
            .open(window, cx, move |values, _, cx| {
                let (name, value) = (values.text("name").to_owned(), values.text("value").to_owned());
                let (secret, sites) = (values.on("secret"), sites_of(values.text("sites")));
                if !valid_name(&name) {
                    let why = if name.is_empty() { "Give it a name." } else { "Only letters, digits and _, and no digit first." };
                    return Task::ready(Err(Problem::at("name", why)));
                }
                if secret && sites.is_empty() {
                    return Task::ready(Err(Problem::at("sites", "Name at least one site, such as api.example.com.")));
                }
                let same = before.as_deref() == Some(name.as_str());
                // The value of a secret cannot be read back, so it cannot move to another name by itself.
                if secret && value.is_empty() && !(same && kept_secret) {
                    return Task::ready(Err(Problem::at("value", "Type the value.")));
                }
                let (vars, gone) = (engine.variables(), before.clone().filter(|_| !same));
                let row = format!("var-{name}");
                let work = async move {
                    let taken = !same && vars.list().is_ok_and(|all| all.iter().any(|v| v.name == name));
                    if taken {
                        return Err(Problem::at("name", format!("There is a variable {name} already.")));
                    }
                    let kept = match secret {
                        true => vars.set_secret(&name, Some(value.as_str()).filter(|v| !v.is_empty()), &sites),
                        false => vars.set_plain(&name, &value),
                    };
                    kept.map_err(|e| Problem::of(e.to_string()))?;
                    // Renamed: the old name goes only after the new one is kept.
                    if let Some(gone) = gone {
                        vars.delete(&gone).map_err(|e| Problem::of(format!("Saved, but {gone} is still there: {e}")))?;
                    }
                    Ok(())
                };
                answer(&view, cx, work, move |this, (), cx| {
                    this.saved(row, cx);
                    this.load_variables(cx);
                })
            });
    }

    fn ask_remove_variable(&mut self, name: String, window: &mut Window, cx: &mut Context<Self>) {
        let ask = Ask::danger(format!("Remove {name}?"), "Remove").text("Its value goes for good. Workflows that use it stop until you add it again.");
        let view = cx.entity();
        dialog::confirm(ask, window, cx, move |_, cx| view.update(cx, |this, cx| this.delete_variable(name, cx)));
    }

    fn delete_variable(&mut self, name: String, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        let (vars, row) = (engine.variables(), format!("var-{name}"));
        crate::rt::call(cx, async move { vars.delete(&name).map_err(|e| e.to_string()) }, move |this, done, cx| {
            if let Err(why) = done {
                this.say(row, format!("It was not removed: {why}"), tk::ColorRole::Error, cx);
            }
            this.load_variables(cx);
        });
    }

    fn paste_env(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        match cx.read_from_clipboard().and_then(|c| c.text()) {
            Some(text) => self.ask_import(text, window, cx),
            None => self.say(ENV, "The clipboard holds no text.", tk::ColorRole::Warn, cx),
        }
    }

    fn import_env_file(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let picked = crate::folders::pick_file(cx);
        cx.spawn_in(window, async move |this, cx| {
            let Some(picked) = picked.await.transpose() else { return };
            this.update_in(cx, |this, window, cx| match picked.and_then(|path| read_env(&path)) {
                Ok(text) => this.ask_import(text, window, cx),
                Err(why) => this.say(ENV, why, tk::ColorRole::Error, cx),
            })
            .ok();
        })
        .detach();
    }

    /// Before an import: what is in it, and for keys the sites they may be sent to.
    pub(super) fn ask_import(&mut self, text: String, window: &mut Window, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        let (keys, plain): (Vec<String>, Vec<String>) = parse_env(&text).into_iter().map(|(name, _)| name).partition(|n| looks_secret(n));
        if keys.is_empty() && plain.is_empty() {
            return self.say(ENV, "No NAME=value lines found.", tk::ColorRole::Warn, cx);
        }
        self.said.remove(ENV);
        let mut about = Vec::new();
        if !plain.is_empty() {
            about.push(format!("As text: {}.", plain.join(", ")));
        }
        if !keys.is_empty() {
            about.push(format!("As secrets, kept in the keychain of your system: {}.", keys.join(", ")));
        }
        about.push("One with the same name is replaced.".into());
        let form = Form::new("Import variables").about(about.join(" ")).main("Import");
        let form = match keys.is_empty() {
            true => form,
            false => form.field(Field::new("sites", "Only send the secrets to").about("The sites that may get them, separated by commas.").hint("api.example.com")),
        };
        let view = cx.weak_entity();
        form.open(window, cx, move |values, _, cx| {
            let sites = sites_of(values.text("sites"));
            if !keys.is_empty() && sites.is_empty() {
                return Task::ready(Err(Problem::at("sites", "Name at least one site, such as api.example.com.")));
            }
            let (vars, text) = (engine.variables(), text.clone());
            answer(&view, cx, async move { Ok(import_env(&vars, &text, &sites)) }, |this, done, cx| {
                let (said, ink) = done.text();
                this.say(ENV, said, ink, cx);
                this.load_variables(cx);
            })
        });
    }

    /// At every draw: a name asked for from outside opens the dialog.
    pub(super) fn take_asked_variable(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(name) = take_asked() {
            cx.defer_in(window, move |this, window, cx| this.ask_variable(None, name, window, cx));
        }
    }
}

fn read_env(path: &std::path::Path) -> Result<String, String> {
    match std::fs::metadata(path) {
        Ok(m) if m.len() > 1 << 20 => Err(format!("{} is too big for a .env file.", path.display())),
        _ => std::fs::read_to_string(path).map_err(|e| format!("Cannot read {}: {e}", path.display())),
    }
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
