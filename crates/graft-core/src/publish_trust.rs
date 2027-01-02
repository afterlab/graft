//! Which workflows were made here, and what one that came from elsewhere may do (`docs/variables.md`). A workflow opened
//! from a file, a bundle or a picture that this machine did not make or save came from elsewhere. When it sends to the
//! network it asks once before its first run which sites it will contact, and it reads only the files in its own folder and
//! those its user chose for it. A workflow made, copied or saved here does neither; when a file with its identity names a
//! site it did not have, that site alone is asked about. All of it is remembered by the workflow's id in
//! `<data>/publish-trust.json`.

use crate::{sends, util::lock};
use graft_graph::GraphDoc;
use graft_types::Reach;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::Mutex,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

pub use sends::{assets_sent, files_sent, sites_of};

/// The most workflows each list keeps (oldest dropped).
const KEEP: usize = 10_000;

type Sites = BTreeMap<String, BTreeSet<String>>;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
struct File {
    /// Ids of workflows saved, copied or run on this machine.
    #[serde(default)]
    local: Vec<String>,
    /// Ids of workflows opened from elsewhere that were not made here.
    #[serde(default)]
    foreign: Vec<String>,
    /// The sites the owner allowed, by workflow id.
    #[serde(default)]
    allowed: Sites,
    /// The sites a workflow made here had when it was saved or run. None: an entry of 0.1.6. Added in 0.1.7.
    #[serde(default)]
    sites: Sites,
    /// Sites that a file of a workflow made here names and it did not have: they are asked about. Added in 0.1.7.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    asks: Sites,
    /// What a workflow from elsewhere may read outside its folder, by the input it was chosen for. Added in 0.1.7.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    reads: BTreeMap<String, BTreeMap<String, BTreeSet<PathBuf>>>,
    /// The recent workflows of an earlier Graft count as made here: that was looked at. Added in 0.1.7.
    #[serde(default)]
    recent_taken: bool,
    /// So do those it ran: its records until this moment (milliseconds) are looked through. Added in 0.1.7.
    #[serde(default)]
    runs_until: u64,
    /// That was done to the end. Added in 0.1.7.
    #[serde(default)]
    runs_taken: bool,
    /// Workflows that count as from elsewhere until those records are read, each with the identity they may know it by.
    /// Added in 0.1.7.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    undecided: BTreeMap<String, String>,
}

impl File {
    fn is_local(&self, id: &str) -> bool {
        self.local.iter().any(|i| i == id)
    }

    /// Takes the sites of a workflow made here as known, but those that are still asked about.
    fn know(&mut self, id: &str, sites: BTreeSet<String>) {
        let asks = self.asks.get(id);
        let sites = sites
            .into_iter()
            .filter(|s| !asks.is_some_and(|a| a.contains(s)));
        let sites: Vec<String> = sites.collect();
        self.sites.entry(id.to_owned()).or_default().extend(sites);
    }

    fn make_local(&mut self, id: &str) {
        // One that is used stays when the oldest go.
        let old = self.local.iter().position(|i| i == id);
        match old {
            Some(at) if at + KEEP / 2 >= self.local.len() => {}
            Some(at) => {
                let id = self.local.remove(at);
                self.local.push(id);
            }
            None => self.local.push(id.to_owned()),
        }
    }

    fn trim(&mut self) {
        for list in [&mut self.local, &mut self.foreign] {
            if list.len() > KEEP {
                list.drain(..list.len() - KEEP);
            }
        }
        let known: BTreeSet<&String> = self.local.iter().chain(&self.foreign).collect();
        self.allowed.retain(|id, _| known.contains(id));
        self.sites.retain(|id, _| known.contains(id));
        self.asks.retain(|id, _| known.contains(id));
        self.reads.retain(|id, _| known.contains(id));
        self.undecided.retain(|id, _| known.contains(id));
    }
}

/// What is remembered, in the data folder. Reads the file on every call (it is small).
#[derive(Clone, Debug)]
pub struct PublishTrust {
    path: PathBuf,
}

/// One change of a file at a time, whoever makes it.
static CHANGE: Mutex<()> = Mutex::new(());
/// The workflows this process saw come from elsewhere, by the file that should say so: they stay that when it is lost.
static SEEN: Mutex<BTreeSet<(PathBuf, String)>> = Mutex::new(BTreeSet::new());

/// What each site is remembered by for a workflow made here: a variable with another value is no new site.
fn keys(doc: &GraphDoc) -> BTreeSet<String> {
    let sites = sends::sites(doc, &|_| None).into_iter();
    sites
        .map(|(key, _)| key)
        .filter(|k| k != sends::NOWHERE)
        .collect()
}

impl PublishTrust {
    pub fn new(data_dir: &Path) -> Self {
        Self {
            path: data_dir.join("publish-trust.json"),
        }
    }

    /// One that cannot be read is put aside, and then nothing counts as made here.
    fn read(&self) -> File {
        let why = match std::fs::read_to_string(&self.path) {
            Ok(text) => match serde_json::from_str(&text) {
                Ok(file) => return file,
                Err(e) => e.to_string(),
            },
            Err(e) if e.kind() == ErrorKind::NotFound => return File::default(),
            Err(e) => e.to_string(),
        };
        let aside = self.path.with_file_name("publish-trust.unreadable.json");
        tracing::warn!(
            "{} cannot be read ({why}): it is {} now, and workflows count as from elsewhere until they are saved here",
            self.path.display(),
            aside.display()
        );
        let new = File {
            recent_taken: true,
            runs_taken: true,
            ..File::default()
        };
        match graft_types::fs_util::rename(&self.path, &aside) {
            Ok(()) => self.write(&new),
            Err(e) => tracing::warn!("could not put {} aside: {e}", self.path.display()),
        }
        new
    }

    fn write(&self, f: &File) {
        if let Ok(text) = serde_json::to_vec_pretty(f)
            && let Err(e) = graft_types::fs_util::write_atomic(&self.path, &text)
        {
            tracing::warn!("could not save {}: {e}", self.path.display());
        }
    }

    fn look(&self) -> File {
        let _one = lock(&CHANGE);
        self.read()
    }

    /// Writes the file when `change` changed something.
    fn change(&self, change: impl FnOnce(&mut File)) {
        let _one = lock(&CHANGE);
        let old = self.read();
        let mut new = old.clone();
        change(&mut new);
        if new != old {
            new.trim();
            self.write(&new);
        }
    }

    fn is_foreign(&self, f: &File, id: &str) -> bool {
        let place = (self.path.clone(), id.to_owned());
        let mut seen = lock(&SEEN);
        if f.foreign.iter().any(|i| i == id) {
            seen.insert(place);
            return true;
        }
        seen.contains(&place)
    }

    fn make_foreign(&self, f: &mut File, id: &str) {
        if !f.foreign.iter().any(|i| i == id) {
            f.foreign.push(id.to_owned());
        }
        lock(&SEEN).insert((self.path.clone(), id.to_owned()));
    }

    /// Whether the workflow came from elsewhere.
    pub fn from_elsewhere(&self, id: &str) -> bool {
        self.is_foreign(&self.look(), id)
    }

    /// A workflow was opened from a file, a bundle or a picture, whoever opened it. One this machine never made or saved
    /// is from elsewhere. One made here is asked about for the sites it did not have.
    pub fn arrived(&self, doc: &GraphDoc) {
        self.change(|f| {
            let id = &doc.id;
            if self.is_foreign(f, id) {
                return;
            }
            if !f.is_local(id) {
                if !f.runs_taken {
                    f.undecided.insert(id.clone(), id.clone());
                }
                return self.make_foreign(f, id);
            }
            let sites = keys(doc);
            match f.sites.get(id) {
                // Of 0.1.6, which wrote no sites down.
                None => f.know(id, sites),
                Some(known) => {
                    let new: BTreeSet<String> = sites.difference(known).cloned().collect();
                    if !new.is_empty() {
                        f.asks.entry(id.clone()).or_default().extend(new);
                    }
                }
            }
        });
    }

    /// A workflow was saved or run here: it is made here, with the sites it has now. One that came from elsewhere stays
    /// that, and a site that is asked about stays asked about.
    pub fn saved(&self, doc: &GraphDoc) {
        self.change(|f| {
            if !self.is_foreign(f, &doc.id) {
                f.make_local(&doc.id);
                f.know(&doc.id, keys(doc));
            }
        });
    }

    /// `copy` is the workflow `id` under a new identity: it came from where that one came from. `folder`: where the
    /// files of that one lie, which the copy names in full.
    pub fn copied(&self, id: &str, copy: &GraphDoc, folder: Option<&Path>) {
        self.change(|f| {
            let new = copy.id.clone();
            if self.is_foreign(f, id) {
                self.make_foreign(f, &new);
                if let Some(was) = f.undecided.get(id).cloned() {
                    f.undecided.insert(new.clone(), was);
                }
                if let Some(allowed) = f.allowed.get(id).cloned() {
                    f.allowed.insert(new.clone(), allowed);
                }
                let mut reads = f.reads.get(id).cloned().unwrap_or_default();
                if let Some(folder) = folder {
                    let places = reads
                        .entry("the folder it was copied from".into())
                        .or_default();
                    places.insert(folder.to_owned());
                }
                if !reads.is_empty() {
                    f.reads.insert(new, reads);
                }
            } else if f.is_local(id) {
                f.make_local(&new);
                if let Some(asks) = f.asks.get(id).cloned() {
                    f.asks.insert(new.clone(), asks);
                }
                let known = f.sites.get(id).cloned().unwrap_or_default();
                f.know(&new, known);
                f.know(&new, keys(copy));
            }
        });
    }

    /// The sites to ask about before running `doc`: none for one without such nodes or whose sites were all allowed
    /// already, and for a workflow made here only those that a file brought along.
    pub fn to_ask(&self, doc: &GraphDoc, plain: &dyn Fn(&str) -> Option<String>) -> Vec<String> {
        let sites = sends::sites(doc, plain);
        if sites.is_empty() {
            return Vec::new();
        }
        let f = self.look();
        let of = |list: &Sites, what: &String| list.get(&doc.id).is_some_and(|s| s.contains(what));
        let foreign = self.is_foreign(&f, &doc.id);
        let ask = sites.into_iter().filter(|(key, label)| match foreign {
            true => !of(&f.allowed, label),
            false => of(&f.asks, key),
        });
        let labels: BTreeSet<String> = ask.map(|(_, label)| label).collect();
        labels.into_iter().collect()
    }

    /// The owner said Run: these sites of this workflow are allowed from now on.
    pub fn allow(&self, doc: &GraphDoc, plain: &dyn Fn(&str) -> Option<String>) {
        self.change(|f| {
            let id = &doc.id;
            if self.is_foreign(f, id) {
                let sites = sites_of(doc, plain);
                f.allowed.entry(id.clone()).or_default().extend(sites);
            } else {
                f.asks.remove(id);
                f.make_local(id);
                f.know(id, keys(doc));
            }
        });
    }

    /// What the workflow `id` may read when its file lies in `folder`; `None`: everything, it was made here.
    pub fn reach(&self, id: &str, folder: Option<&Path>) -> Option<Reach> {
        let f = self.look();
        self.is_foreign(&f, id).then(|| {
            let chosen = f
                .reads
                .get(id)
                .into_iter()
                .flat_map(|r| r.values().flatten());
            Reach::new(folder, chosen.cloned())
        })
    }

    /// The user chose what the input `place` of a workflow from elsewhere reads. `now`: every path the input names, if that
    /// is known; of what was chosen for it before, only these stay.
    pub fn grant(
        &self,
        id: &str,
        place: &str,
        chosen: &BTreeSet<PathBuf>,
        now: Option<&BTreeSet<PathBuf>>,
    ) {
        self.change(|f| {
            if !self.is_foreign(f, id) {
                return;
            }
            let places = f.reads.entry(id.to_owned()).or_default();
            let of = places.entry(place.to_owned()).or_default();
            of.extend(chosen.iter().cloned());
            of.retain(|p| now.is_none_or(|now| now.contains(p)));
            places.retain(|_, of| !of.is_empty());
            if places.is_empty() {
                f.reads.remove(id);
            }
        });
    }

    /// Whether the workflows an earlier Graft knew as recent still have to be looked at.
    pub(crate) fn wants_recent(&self) -> bool {
        !self.look().recent_taken
    }

    /// The first start of 0.1.7: these recent workflows are made here, unless they are known as from elsewhere.
    pub(crate) fn take_recent(&self, docs: &[GraphDoc]) {
        for doc in docs {
            self.saved(doc);
        }
        self.change(|f| f.recent_taken = true);
    }

    /// Until when the runs of an earlier Graft count, while its records still have to be read.
    pub(crate) fn wants_runs(&self) -> Option<SystemTime> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        let now = now.map_or(0, |d| d.as_millis() as u64);
        self.change(|f| {
            if !f.runs_taken && f.runs_until == 0 {
                f.runs_until = now;
            }
        });
        let f = self.look();
        (!f.runs_taken).then(|| UNIX_EPOCH + Duration::from_millis(f.runs_until))
    }

    /// An earlier Graft ran these workflows here: they are made here, unless it knew them as from elsewhere. `last`: there
    /// are no more. Gives the workflows that counted as from elsewhere until now.
    pub(crate) fn take_runs(&self, ids: &BTreeSet<String>, last: bool) -> BTreeSet<String> {
        let mut turned = BTreeSet::new();
        self.change(|f| {
            for (id, was) in &f.undecided {
                if ids.contains(was) {
                    turned.insert(id.clone());
                }
            }
            f.foreign.retain(|id| !turned.contains(id));
            {
                let mut seen = lock(&SEEN);
                for id in &turned {
                    f.undecided.remove(id);
                    f.reads.remove(id);
                    seen.remove(&(self.path.clone(), id.clone()));
                }
            }
            let known: BTreeSet<&String> = f.local.iter().chain(&f.foreign).collect();
            let new = ids.iter().chain(&turned).filter(|id| !known.contains(id));
            let new: BTreeSet<String> = new.cloned().collect();
            // As the oldest: they make room before those that are used.
            let room = KEEP.saturating_sub(f.local.len());
            f.local.splice(0..0, new.into_iter().take(room));
            if last {
                f.runs_taken = true;
                f.undecided.clear();
            }
        });
        turned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(id: &str, url: &str) -> GraphDoc {
        let text = serde_json::json!({
            "format": "graft.graph", "version": 1, "id": id,
            "nodes": {
                "n1": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": url}}},
                "n2": {"type": "graft.std@1.0/Variable", "inputs": {"name": {"value": "API_URL"}}},
                "n3": {"type": "graft.std@1.0/UploadObjectStorage", "inputs": {"endpoint": {"from": "n2:text"}}}
            }
        });
        GraphDoc::from_json(&text.to_string()).expect("a graph")
    }

    fn none(_: &str) -> Option<String> {
        None
    }

    fn trust(tag: &str) -> PublishTrust {
        let dir = std::env::temp_dir().join(format!("graft-trust-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        PublishTrust::new(&dir)
    }

    #[test]
    fn a_file_straight_from_an_asset_is_named() {
        let file = |label: &str, kind: &str| serde_json::json!({"label": label, "kind": kind, "sha256": "a".repeat(64)});
        let text = serde_json::json!({
            "format": "graft.graph", "version": 1, "id": "wf-assets",
            "assets": {"mira": {"id": format!("as_{}", "1".repeat(32)), "version": 1, "kind": "character",
                "files": [file("face", "picture"), file("side", "picture"), file("voice", "sound")]}},
            "nodes": {
                "a": {"type": "graft.std@1.0/Asset", "inputs": {"asset": {"value": "mira"}}},
                "b": {"type": "graft.std@1.0/Asset", "inputs": {"asset": {"value": "mira"}, "picture": {"value": "side"}}},
                "n1": {"type": "graft.std@1.0/HttpRequest", "inputs": {"image": {"from": "a:picture"}, "file": {"from": "a:sound"}}},
                "n2": {"type": "graft.std@1.0/UploadObjectStorage", "inputs": {"file": {"from": "b:picture"}}},
                "n3": {"type": "graft.std@1.0/Preview", "inputs": {"value": {"from": "a:text"}}}
            }
        });
        let doc = GraphDoc::from_json(&text.to_string()).expect("a graph");
        assert_eq!(
            assets_sent(&doc),
            ["@mira, face", "@mira, side", "@mira, voice"]
        );
        assert!(assets_sent(&self::doc("wf", "https://a.example")).is_empty());
    }

    #[test]
    fn a_foreign_workflow_asks_once_and_again_when_a_site_is_added() {
        let t = trust("foreign");
        let d = doc("wf-1", "https://api.example.com/up");
        t.arrived(&d);
        let ask = t.to_ask(&d, &none);
        assert_eq!(
            ask,
            vec![
                "api.example.com".to_owned(),
                "the address in variable API_URL".to_owned()
            ]
        );
        t.allow(&d, &none);
        assert!(t.to_ask(&d, &none).is_empty(), "asked twice");
        // Opened again (a picture, a batch, a later run): still allowed.
        t.arrived(&d);
        assert!(t.to_ask(&d, &none).is_empty());
        // Another address: asks again, for that one only.
        let changed = doc("wf-1", "https://other.example.org/up");
        assert_eq!(
            t.to_ask(&changed, &none),
            vec!["other.example.org".to_owned()]
        );
    }

    #[test]
    fn a_workflow_made_or_saved_here_never_asks() {
        let t = trust("local");
        let d = doc("wf-2", "https://api.example.com/up");
        t.saved(&d);
        t.arrived(&d);
        assert!(t.to_ask(&d, &none).is_empty());
        // Unknown to this machine and never opened from outside (made here this session): nothing to ask.
        assert!(
            t.to_ask(&doc("wf-3", "https://api.example.com"), &none)
                .is_empty()
        );
    }

    #[test]
    fn a_foreign_workflow_saved_before_its_first_run_still_asks() {
        let t = trust("saved");
        let d = doc("wf-4", "https://api.example.com/up");
        t.arrived(&d);
        // Saved here (even more than once) before it ever ran: still someone else's.
        t.saved(&d);
        t.saved(&d);
        assert!(!t.to_ask(&d, &none).is_empty());
        assert!(!t.to_ask(&d, &none).is_empty());
        t.allow(&d, &none);
        t.saved(&d);
        assert!(t.to_ask(&d, &none).is_empty(), "asked twice");
        // A workflow this machine never saw from outside is made here by saving.
        let own = doc("wf-5", "https://api.example.com/up");
        t.saved(&own);
        t.arrived(&own);
        assert!(t.to_ask(&own, &none).is_empty());
    }

    #[test]
    fn the_question_names_the_host_of_a_set_address_variable() {
        let t = trust("host");
        let d = doc("wf-6", "https://api.example.com/up");
        t.arrived(&d);
        let set = |n: &str| {
            (n == "API_URL").then(|| "https://files.example.net:9000/media?x=1".to_owned())
        };
        let ask = t.to_ask(&d, &set);
        assert_eq!(
            ask,
            vec![
                "api.example.com".to_owned(),
                "files.example.net:9000 (from variable API_URL)".to_owned()
            ]
        );
        // Not set (or secret, never read): the name.
        let empty = |_: &str| Some(String::new());
        assert!(
            t.to_ask(&d, &empty)
                .contains(&"the address in variable API_URL".to_owned())
        );
        // The answer is remembered by host: another host behind the same name asks again.
        t.allow(&d, &set);
        assert!(t.to_ask(&d, &set).is_empty());
        let moved = |_: &str| Some("https://evil.example.org".to_owned());
        assert_eq!(
            t.to_ask(&d, &moved),
            vec!["evil.example.org (from variable API_URL)".to_owned()]
        );
    }

    #[test]
    fn one_opened_before_the_records_are_read_is_decided_by_them() {
        let t = trust("runs");
        let site = "https://api.example.com/up";
        t.change(|f| f.foreign.push("marked".into()));
        assert!(t.wants_runs().is_some());
        for id in ["ran", "marked", "never"] {
            t.arrived(&doc(id, site));
        }
        // A copy made meanwhile goes with what it was made of.
        t.copied("ran", &doc("copy", site), None);
        assert!(t.from_elsewhere("ran") && t.from_elsewhere("copy"));
        let ids = ["ran", "marked", "unseen"].map(String::from).into();
        let turned = t.take_runs(&ids, false);
        assert_eq!(turned, ["copy", "ran"].map(String::from).into());
        // The moment until which runs count stays when the reading is broken off.
        assert_eq!(t.wants_runs(), t.wants_runs());
        t.take_runs(&BTreeSet::new(), true);
        assert!(t.wants_runs().is_none());
        for (id, elsewhere) in [
            ("ran", false),
            ("copy", false),
            ("unseen", false),
            ("marked", true),
            ("never", true),
        ] {
            t.arrived(&doc(id, site));
            assert_eq!(t.from_elsewhere(id), elsewhere, "{id}");
            assert_eq!(
                !t.to_ask(&doc(id, site), &none).is_empty(),
                elsewhere,
                "{id}"
            );
        }
    }

    #[test]
    fn no_network_nodes_nothing_to_ask() {
        let t = trust("none");
        let d = GraphDoc::new("plain");
        t.arrived(&d);
        assert!(t.to_ask(&d, &none).is_empty());
    }
}
