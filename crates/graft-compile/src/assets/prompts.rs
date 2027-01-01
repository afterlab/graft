//! Names in the text of an encoder. Each becomes the references its model takes, or the words that stand for them, and
//! nothing is left out without a note.

use super::find::{Found, FoundFile, Problem, find};
use super::place::{self, Place, Sound};
use super::text::{self, Mentioned, Room, Words};
use super::{listed, lora, plural};
use crate::check::Typed;
use crate::flat::{FIn, Flat, Idx};
use crate::prune::Tgt;
use crate::{Ctx, State};
use graft_graph::{
    AssetInPrompt, AssetSent, PromptAssets, Scope, SentReference, Severity, TakenFiles,
};
use graft_types::asset_names::{NameUse, find_names};
use graft_types::*;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

/// What the workflow itself writes in the texts that end in an input, before folding draws from them.
#[derive(Clone, Default)]
pub(crate) struct Text {
    names: Vec<String>,
    banks: BTreeSet<String>,
    sites: Vec<(Scope, InPortRef)>,
}

pub(crate) type Written = HashMap<(Idx, PortName), Text>;

/// The texts behind every input that takes names.
pub(crate) fn written(cx: &Ctx<'_>, flat: &Flat) -> Written {
    let known = graft_graph::assets::known(&cx.doc.assets);
    let library = cx.assets.names();
    let mut out = Written::new();
    if known.is_empty() && library.is_empty() {
        return out;
    }
    for (i, node) in flat.nodes.iter().enumerate().filter(|(_, n)| n.alive) {
        for port in node.inputs.keys().filter(|p| node.spec.takes_names(p)) {
            let mut text = Text::default();
            let mut seen = BTreeSet::new();
            let mut stack = vec![(i, port.clone())];
            while let Some((n, p)) = stack.pop() {
                if !seen.insert((n, p.clone())) {
                    continue;
                }
                let node = &flat.nodes[n];
                match node.inputs.get(&p).map(|v| flat.chase(v)) {
                    Some(FIn::Const(value)) => {
                        let strings = match &value {
                            serde_json::Value::Array(items) => {
                                items.iter().filter_map(|v| v.as_str()).collect()
                            }
                            v => v.as_str().into_iter().collect::<Vec<_>>(),
                        };
                        let mut here = false;
                        for s in strings {
                            for m in find_names(s, &known).into_iter().filter(|m| !m.escaped) {
                                here = true;
                                if !text.names.contains(&m.name) {
                                    text.names.push(m.name);
                                }
                            }
                            let banks = s.split("__").skip(1).step_by(2);
                            text.banks.extend(
                                banks
                                    .filter(|b| !b.is_empty() && !b.contains(' '))
                                    .map(str::to_owned),
                            );
                        }
                        if here {
                            let at = InPortRef {
                                node: node.origin.node.clone(),
                                port: p,
                            };
                            text.sites.push((node.origin.scope.clone(), at));
                        }
                    }
                    Some(FIn::Link(j, _)) if flat.nodes[j].spec.pure => {
                        stack.extend(flat.nodes[j].inputs.keys().map(|p| (j, p.clone())));
                    }
                    _ => {}
                }
            }
            out.insert((i, port.clone()), text);
        }
    }
    out
}

/// A text with names in it: where it stands.
struct Holder {
    at: Idx,
    port: PortName,
    text: String,
}

pub(crate) fn prompts(
    cx: &Ctx<'_>,
    st: &mut State,
    flat: &mut Flat,
    t: &mut Typed,
    tgts: &mut [Tgt],
    written: &Written,
) {
    unbound(cx, st, flat, written);
    if cx.doc.assets.is_empty() {
        return;
    }
    let known = graft_graph::assets::known(&cx.doc.assets);
    let before = flat.nodes.len();
    let mut encoders: Vec<(Idx, Vec<Holder>)> = Vec::new();
    // A text node that is still there gets its text during the run and hands it on: it reads nothing itself.
    let reads = |i: &&Idx| flat.nodes[**i].alive && !flat.nodes[**i].spec.pure;
    for &i in t.order.iter().filter(reads) {
        for port in flat.nodes[i]
            .inputs
            .keys()
            .filter(|p| flat.nodes[i].spec.takes_names(p))
        {
            let FIn::Const(serde_json::Value::String(text)) =
                flat.chase(&flat.nodes[i].inputs[port])
            else {
                continue;
            };
            let names = written
                .get(&(i, port.clone()))
                .is_some_and(|w| !w.names.is_empty());
            if find_names(&text, &known).is_empty() && !names {
                continue;
            }
            for reader in readers(flat, i, port) {
                let holder = Holder {
                    at: i,
                    port: port.clone(),
                    text: text.clone(),
                };
                match encoders.iter_mut().find(|(e, _)| *e == reader) {
                    Some((_, all)) => all.push(holder),
                    None => encoders.push((reader, vec![holder])),
                }
            }
        }
    }
    let mut touched = BTreeSet::new();
    let mut texts: BTreeMap<(Idx, PortName), String> = BTreeMap::new();
    let named: BTreeSet<Idx> = encoders.iter().map(|(e, _)| *e).collect();
    for (encoder, holders) in &encoders {
        let one = One {
            cx,
            encoder: *encoder,
            holders,
            known: &known,
            named: &named,
        };
        one.run(st, flat, t, tgts, written, &mut touched, &mut texts);
    }
    if flat.nodes.len() > before || !touched.is_empty() {
        crate::check::added(cx, st, flat, t, before, &touched);
    }
}

/// The nodes a text ends in: the one that has it, or behind those that hand it on unchanged the ones that read it.
fn readers(flat: &Flat, at: Idx, port: &PortName) -> Vec<Idx> {
    let Some(out) = flat.nodes[at].spec.text_through.get(port) else {
        return vec![at];
    };
    let consumers = flat.consumers();
    let next = consumers[at]
        .iter()
        .filter(|(c, p, o)| o == out && flat.nodes[*c].spec.takes_names(p));
    let mut all: Vec<Idx> = next.flat_map(|(c, p, _)| readers(flat, *c, p)).collect();
    all.sort_unstable();
    all.dedup();
    if all.is_empty() { vec![at] } else { all }
}

/// A word that a bank wrote and that the library knows, in a workflow that does not.
fn unbound(cx: &Ctx<'_>, st: &mut State, flat: &Flat, written: &Written) {
    let library = cx.assets.names();
    if library.is_empty() {
        return;
    }
    let own = graft_graph::assets::known(&cx.doc.assets);
    let typed = cx.doc.names_written(&library);
    let mut all: Vec<_> = written.iter().collect();
    all.sort_by(|a, b| a.0.cmp(b.0));
    for ((i, port), text) in all {
        let node = &flat.nodes[*i];
        let Some(FIn::Const(serde_json::Value::String(now))) =
            node.inputs.get(port).map(|v| flat.chase(v))
        else {
            continue;
        };
        if !node.alive {
            continue;
        }
        let mut said = BTreeSet::new();
        for m in find_names(&now, &library) {
            if m.escaped
                || own.get(&m.name).is_some()
                || typed.contains(&m.name)
                || !said.insert(m.name.clone())
            {
                continue;
            }
            let banks: Vec<String> = text.banks.iter().cloned().collect();
            let who = match banks.as_slice() {
                [one] => format!("The bank {one}"),
                _ => "A wildcard".to_owned(),
            };
            let message = format!(
                "{who} wrote @{}, which this workflow does not use yet. Add it",
                m.name
            );
            st.diags.at(
                Severity::Info,
                "asset.unbound",
                message,
                &node.origin,
                &node.path,
                Some(port),
            );
        }
    }
}

/// One encoder with all its texts.
struct One<'c, 'a> {
    cx: &'c Ctx<'a>,
    encoder: Idx,
    holders: &'c [Holder],
    known: &'c asset_names::KnownNames,
    /// The encoders whose own texts have names.
    named: &'c BTreeSet<Idx>,
}

/// A note, and how much it matters.
struct Said {
    /// The asset it is about; `None` for all.
    of: Option<usize>,
    severity: Severity,
    problem: Problem,
}

impl One<'_, '_> {
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        st: &mut State,
        flat: &mut Flat,
        t: &Typed,
        tgts: &mut [Tgt],
        written: &Written,
        touched: &mut BTreeSet<Idx>,
        texts: &mut BTreeMap<(Idx, PortName), String>,
    ) {
        let cx = self.cx;
        let title = short_title(&flat.nodes[self.encoder].spec.title);
        // The assets in the order of their first mention, then those a wildcard did not draw.
        let mut found: Vec<Arc<Found>> = Vec::new();
        let mut asked: Vec<Mentioned> = Vec::new();
        let mut quoted: Vec<bool> = Vec::new();
        let mut mentions: Vec<Vec<(NameUse, usize, Option<usize>)>> = Vec::new();
        for holder in self.holders {
            let mut here = Vec::new();
            for m in find_names(&holder.text, self.known) {
                let Some(asset) = find(cx, &m.name) else {
                    continue;
                };
                let k = found
                    .iter()
                    .position(|f| f.name == asset.name)
                    .unwrap_or_else(|| {
                        let files = asset.files.iter().map(|f| (f.kind, None)).collect();
                        asked.push(Mentioned {
                            name: asset.name.clone(),
                            files,
                            ..Mentioned::default()
                        });
                        quoted.push(false);
                        found.push(asset.clone());
                        found.len() - 1
                    });
                let file = m
                    .file
                    .as_ref()
                    .and_then(|l| asset.files.iter().position(|f| f.label == *l));
                match file {
                    _ if m.escaped => {}
                    _ if m.quoted => quoted[k] = true,
                    Some(f) if !asked[k].single.contains(&f) => asked[k].single.push(f),
                    Some(_) => {}
                    None => asked[k].whole = true,
                }
                here.push((m, k, file));
            }
            mentions.push(here);
        }
        let mut one_of = Vec::new();
        for holder in self.holders {
            for name in written
                .get(&(holder.at, holder.port.clone()))
                .into_iter()
                .flat_map(|w| &w.names)
            {
                if found.iter().all(|f| f.name != *name) && !one_of.contains(name) {
                    one_of.push(name.clone());
                }
            }
        }
        let used = |k: usize, asked: &[Mentioned]| asked[k].whole || !asked[k].single.is_empty();
        let mut said: Vec<Said> = Vec::new();
        for (k, f) in found.iter().enumerate().filter(|(k, _)| used(*k, &asked)) {
            if let Some(p) = &f.missing {
                said.push(Said {
                    of: Some(k),
                    severity: Severity::Error,
                    problem: p.clone(),
                });
            }
        }
        let spoken = flat.nodes[self.encoder]
            .spec
            .references
            .as_ref()
            .is_some_and(|r| r.shape == ReferenceShape::Spoken);

        // What the model takes, and what is wired to it.
        let place = match place::of(cx, flat, self.encoder) {
            _ if spoken => None,
            Ok(place) => place,
            Err(why) => {
                if (0..found.len()).any(|k| used(k, &asked) && !found[k].is_text()) {
                    let problem = Problem::new("asset.no_references", format!("{title}: {why}"));
                    said.push(Said {
                        of: None,
                        severity: Severity::Error,
                        problem,
                    });
                }
                None
            }
        };
        let mut wired = place.as_ref().map(|p| p.wired.clone()).unwrap_or_default();
        for (k, asset) in asked.iter_mut().enumerate() {
            for (f, file) in asset.files.iter_mut().enumerate() {
                file.1 = wired
                    .iter()
                    .position(|w| w.sha256.as_ref() == Some(&found[k].files[f].sha256));
            }
        }
        let reader = place.as_ref().map_or(self.encoder, |p| p.at);
        let room = Room {
            title: short_title(&flat.nodes[reader].spec.title),
            most: place.as_ref().map(|p| p.room(flat)).unwrap_or_default(),
            all: place
                .as_ref()
                .and_then(|p| p.decl.all)
                .map_or(usize::MAX, |n| n as usize),
            wired: wired.iter().map(|w| w.kind).collect(),
        };
        let stops = |said: &[Said]| said.iter().any(|s| s.severity == Severity::Error);
        let mut sent = Vec::new();
        if !stops(&said) && !room.most.is_empty() {
            match text::choose(&asked, &room) {
                Ok(all) => sent = all,
                Err(why) => said.push(Said {
                    of: None,
                    severity: Severity::Error,
                    problem: Problem::new("asset.too_many", why),
                }),
            }
        }
        for (k, f) in &sent {
            if let Err(p) = &found[*k].files[*f].path {
                said.push(Said {
                    of: Some(*k),
                    severity: Severity::Error,
                    problem: p.clone(),
                });
            }
        }
        self.left_out(&found, &asked, &sent, &room, &mut said);

        // Numbers, in the order the model counts: what is wired, then what the text names.
        let files: Vec<&FoundFile> = sent.iter().map(|(k, f)| &found[*k].files[*f]).collect();
        let brings = place.as_ref().is_some_and(Place::video_brings_sound);
        wired
            .iter_mut()
            .filter(|_| !brings)
            .for_each(|w| w.sound = Sound::No);
        let mut order: Vec<(FileKind, Sound)> = wired.iter().map(|w| (w.kind, w.sound)).collect();
        for f in &files {
            let sound = match (f.kind, &f.path) {
                (FileKind::Video, Ok(path)) if brings => {
                    f.has_sound.or_else(|| cx.assets.has_sound(path)).into()
                }
                _ => Sound::No,
            };
            order.push((f.kind, sound));
        }
        let words_of = |kind: FileKind| {
            let of = place.as_ref().and_then(|p| p.decl.words.get(&kind));
            of.map_or("", String::as_str)
        };
        let (mut pictures, mut videos, mut sounds, mut unsure) = (0, 0, 0, false);
        let mut called: Vec<String> = Vec::new();
        for (kind, sound) in &order {
            let n = match kind {
                FileKind::Video => {
                    sounds += usize::from(*sound == Sound::Yes);
                    unsure |= *sound == Sound::Unknown;
                    videos += 1;
                    videos
                }
                FileKind::Sound => {
                    sounds += 1;
                    sounds
                }
                _ => {
                    pictures += 1;
                    pictures
                }
            };
            called.push(text::numbered(words_of(*kind), n));
        }
        let new_sound = files.iter().any(|f| f.kind == FileKind::Sound);
        if unsure && new_sound {
            let message = format!(
                "{}: a video that is wired to it may have its own sound, so the number of the next sound is not known. Turn Video sound off at that video, or wire the sound yourself",
                room.title
            );
            said.push(Said {
                of: None,
                severity: Severity::Error,
                problem: Problem::new("asset.sound_unknown", message),
            });
        }
        let only_sound = !order.is_empty() && order.iter().all(|(k, _)| *k == FileKind::Sound);
        if only_sound
            && !files.is_empty()
            && place.as_ref().is_some_and(|p| p.decl.sound_needs_picture)
        {
            let message = format!(
                "{} takes a sound only together with a picture or a video. Name or wire one too",
                room.title
            );
            said.push(Said {
                of: None,
                severity: Severity::Error,
                problem: Problem::new("asset.no_references", message),
            });
        }

        // A name at the very start of a spoken text chooses the voice.
        let voice = spoken
            .then(|| self.voice(flat, &found, &mentions, &mut said))
            .flatten();

        // The words for each asset.
        let mut words: Vec<Words> = Vec::new();
        for (k, f) in found.iter().enumerate() {
            let mut w = Words {
                called: f.called.clone(),
                description: f.description.clone(),
                spoken: f.spoken(),
                name_only: spoken,
                person: f.binding.kind == AssetKind::Character,
                once: (place.as_ref())
                    .and_then(|p| p.decl.words.get(&FileKind::Picture))
                    .is_some_and(|w| !w.is_empty() && !w.contains('{')),
                shared: (0..found.len())
                    .any(|j| j != k && used(j, &asked) && found[j].called == f.called),
                ..Words::default()
            };
            for (i, file) in f.files.iter().enumerate() {
                let at = asked[k].files[i].1.or_else(|| {
                    sent.iter()
                        .position(|s| *s == (k, i))
                        .map(|n| wired.len() + n)
                });
                // A file that is wired counts for a whole asset, or when it is named itself.
                if let Some(at) = at.filter(|_| asked[k].whole || asked[k].single.contains(&i)) {
                    w.files
                        .push((i, file.kind, file.label.clone(), called[at].clone()));
                }
                if file.kind == FileKind::Text && asked[k].single.contains(&i) && !spoken {
                    match f.text_of(file) {
                        Ok(text) => drop(w.texts.insert(i, text)),
                        Err(problem) => said.push(Said {
                            of: Some(k),
                            severity: Severity::Error,
                            problem,
                        }),
                    }
                }
            }
            if asked[k].whole && f.is_text() && f.missing.is_none() && !spoken {
                match f.text() {
                    Ok(text) => w.text = Some(text),
                    Err(problem) => said.push(Said {
                        of: Some(k),
                        severity: Severity::Error,
                        problem,
                    }),
                }
            }
            if let Some(v) = voice.as_ref().filter(|v| v.asset == k) {
                let file = &f.files[v.file];
                w.files
                    .push((v.file, file.kind, file.label.clone(), String::new()));
            }
            words.push(w);
        }
        if let Some(subject) = place.as_ref().and_then(|p| p.decl.subject.as_ref()) {
            let several = words
                .iter_mut()
                .zip(&asked)
                .filter(|(w, a)| a.whole && w.files.len() > 1);
            for (n, (w, _)) in several.enumerate() {
                w.subject = Some(text::numbered(subject, n + 1));
            }
        }

        // LoRAs, then what is left with nothing.
        let mut loras = Vec::new();
        for (k, f) in found.iter().enumerate() {
            let mut applied = lora::Applied::default();
            if asked[k].whole && !f.loras.is_empty() && !stops(&said) && !spoken {
                applied = lora::apply(cx, flat, t, self.encoder, f, touched);
                for why in &applied.left_out {
                    let problem = Problem::new("asset.lora", why.clone());
                    said.push(Said {
                        of: Some(k),
                        severity: Severity::Warning,
                        problem,
                    });
                }
                words[k].triggers = applied.words.clone();
            }
            let by_lora = applied.loras.iter().any(|l| l.used);
            loras.push(applied.loras);
            let word_only = words[k].files.is_empty() && words[k].text.is_none() && !spoken;
            let single_only = !asked[k].whole
                && asked[k].single.iter().all(|f| {
                    words[k].texts.contains_key(f) || words[k].files.iter().any(|(g, ..)| g == f)
                });
            if !used(k, &asked) || !word_only || single_only || f.missing.is_some() || stops(&said)
            {
                continue;
            }
            let why = if room.most.is_empty() {
                let instead = flat.nodes[self.encoder]
                    .spec
                    .references
                    .as_ref()
                    .and_then(|r| r.instead.clone());
                let own = &flat.nodes[self.encoder].plugin;
                let instead = instead.and_then(|n| super::node_type(cx, own, &n));
                let instead = instead
                    .map(|(_, s)| format!(" (use {} for its files)", s.title))
                    .unwrap_or_default();
                format!("{title} reads words only{instead}")
            } else {
                format!("{} takes none of the files of @{}", room.title, f.name)
            };
            let (severity, message) = if !f.description.is_empty() {
                (
                    Severity::Info,
                    format!("{why}: the description of @{} is used", f.name),
                )
            } else if by_lora {
                (
                    Severity::Info,
                    format!("{why}: @{} is its LoRA here", f.name),
                )
            } else {
                (
                    Severity::Error,
                    format!(
                        "{why}, and @{} has no description. Add one in Assets, or write it as plain words",
                        f.name
                    ),
                )
            };
            said.push(Said {
                of: Some(k),
                severity,
                problem: Problem::new("asset.no_references", message),
            });
        }

        // The text.
        let mut seen = vec![false; found.len()];
        let mut report: Vec<String> = Vec::new();
        for (holder, mentions) in self.holders.iter().zip(&mentions) {
            let cut = voice
                .as_ref()
                .filter(|v| (v.at, &v.port) == (holder.at, &holder.port));
            let cut = cut.map(|v| v.start);
            let mut new = text::render(&holder.text, mentions, &words, &mut seen, cut);
            let here: BTreeSet<usize> = mentions
                .iter()
                .filter(|(m, _, f)| !m.quoted && !m.escaped && f.is_none())
                .map(|(_, k, _)| *k)
                .collect();
            let sentences: Vec<String> = here.iter().filter_map(|k| words[*k].sentence()).collect();
            if !sentences.is_empty() {
                new = format!("{}\n{new}", sentences.join(" "));
            }
            // Each text on its own is complete.
            seen.fill(false);
            let at = (holder.at, holder.port.clone());
            match texts.get(&at) {
                Some(other) if *other != new => {
                    let message = format!(
                        "the same text goes to two models that call the files differently. Give {title} a text of its own"
                    );
                    said.push(Said {
                        of: None,
                        severity: Severity::Error,
                        problem: Problem::new("asset.no_references", message),
                    });
                }
                _ => drop(texts.insert(at, new.clone())),
            }
            report.push(new);
        }

        // The plan.
        if !stops(&said)
            && let Some(v) = &voice
            && let Err(why) = v.attach(cx, flat, self.encoder, &found[v.asset], touched)
        {
            let problem = Problem::new("asset.no_references", format!("{title}: {why}"));
            said.push(Said {
                of: Some(v.asset),
                severity: Severity::Error,
                problem,
            });
        }
        if !stops(&said) {
            for (holder, new) in self.holders.iter().zip(&report) {
                flat.nodes[holder.at]
                    .inputs
                    .insert(holder.port.clone(), FIn::Const(json!(new)));
            }
            if let Some(place) = place.as_ref().filter(|_| !files.is_empty()) {
                let partner = place.partner(flat).filter(|p| !self.named.contains(p));
                match place.attach(cx, flat, t, tgts, &files, touched) {
                    Ok(()) => {
                        let copied =
                            partner.map(|p| place.copy_to(cx, flat, t, tgts, &files, p, touched));
                        if let Some(Err(why)) = copied {
                            let problem =
                                Problem::new("asset.no_references", format!("{title}: {why}"));
                            said.push(Said {
                                of: None,
                                severity: Severity::Error,
                                problem,
                            });
                        }
                    }
                    Err(why) => {
                        let names: Vec<String> =
                            asked.iter().map(|a| format!("@{}", a.name)).collect();
                        let message = format!(
                            "{} cannot get the files of {}: {why}",
                            room.title,
                            listed(&names)
                        );
                        said.push(Said {
                            of: None,
                            severity: Severity::Error,
                            problem: Problem::new("asset.no_references", message),
                        });
                    }
                }
            }
        }
        let node = &flat.nodes[self.encoder];
        let port = self
            .holders
            .iter()
            .find(|h| h.at == self.encoder)
            .map(|h| h.port.clone());
        for s in &said {
            let (code, message) = (s.problem.code, s.problem.message.clone());
            st.diags.at(
                s.severity,
                code,
                message,
                &node.origin,
                &node.path,
                port.as_ref(),
            );
        }

        // The report.
        let first = &self.holders[0];
        let shown_port = port.unwrap_or_else(|| first.port.clone());
        let mut names: Vec<AssetInPrompt> = Vec::new();
        let scheduled = |k: usize| {
            self.holders.iter().zip(&mentions).any(|(holder, all)| {
                let here = |(m, a, _): &(NameUse, usize, Option<usize>)| {
                    *a == k
                        && !(m.quoted || m.escaped)
                        && text::in_schedule(&holder.text, m.range.start)
                };
                all.iter().any(here)
            })
        };
        for (k, f) in found.iter().enumerate() {
            let mut asset = f.named();
            for (i, file) in asset.files.iter_mut().enumerate() {
                let mine = words[k].files.iter().find(|(g, ..)| *g == i);
                file.used = mine.is_some()
                    || words[k].texts.contains_key(&i)
                    || (words[k].text.is_some() && file.kind == FileKind::Text);
                file.sent_as = mine.map(|(_, _, _, w)| w.clone()).filter(|w| !w.is_empty());
            }
            asset.loras = std::mem::take(&mut loras[k]);
            let w = &words[k];
            let as_what = if !used(k, &asked) {
                if quoted[k] {
                    AssetSent::Name
                } else {
                    AssetSent::Nothing
                }
            } else if stops(&said) {
                AssetSent::Nothing
            } else if spoken && w.files.is_empty() {
                AssetSent::Name
            } else if !w.files.is_empty() {
                AssetSent::Files
            } else if w.text.is_some() || !w.texts.is_empty() {
                AssetSent::Text
            } else if !w.description.is_empty() {
                AssetSent::Description
            } else {
                AssetSent::Name
            };
            let mine = said.iter().filter(|s| s.of.is_none_or(|of| of == k));
            names.push(AssetInPrompt {
                asset,
                sent: as_what,
                one_of: !one_of.is_empty(),
                whole_run: !words[k].files.is_empty() && scheduled(k),
                notes: mine
                    .map(|s| s.problem.note(s.severity == Severity::Error))
                    .collect(),
            });
        }
        for f in one_of.iter().filter_map(|n| find(cx, n)) {
            names.push(AssetInPrompt {
                asset: f.named(),
                sent: AssetSent::Nothing,
                one_of: true,
                whole_run: false,
                notes: f.missing.iter().map(|p| p.note(false)).collect(),
            });
        }
        let whose = |at: usize| {
            let of = |(k, a): (usize, &Mentioned)| {
                a.files
                    .iter()
                    .position(|(_, w)| *w == Some(at))
                    .map(|f| (k, f))
            };
            if at < wired.len() {
                asked.iter().enumerate().find_map(of)
            } else {
                sent.get(at - wired.len()).copied()
            }
        };
        let references = (0..order.len()).filter(|_| !stops(&said)).map(|at| {
            let mine = whose(at).map(|(k, f)| (&found[k], &found[k].files[f]));
            SentReference {
                kind: order[at].0,
                sent_as: Some(called[at].clone()).filter(|w| !w.is_empty()),
                name: mine.map(|(a, _)| a.name.clone()),
                label: mine.map(|(_, f)| f.label.clone()),
                sha256: mine
                    .map(|(_, f)| f.sha256.clone())
                    .or_else(|| wired.get(at)?.sha256.clone()),
                wired: at < wired.len(),
            }
        });
        let references = references.collect();
        let mut written_in: Vec<(Scope, InPortRef)> = Vec::new();
        for holder in self.holders {
            let sites = written
                .get(&(holder.at, holder.port.clone()))
                .into_iter()
                .flat_map(|w| &w.sites);
            written_in.extend(sites.cloned());
        }
        written_in.dedup();
        let joined = |texts: Vec<&str>| texts.join("\n\n");
        st.assets.prompts.push(PromptAssets {
            scope: node.origin.scope.clone(),
            node: node.origin.node.clone(),
            port: shown_port,
            path: node.path.to_string(),
            written_in,
            text: joined(self.holders.iter().map(|h| h.text.as_str()).collect()),
            sent: if stops(&said) {
                String::new()
            } else {
                joined(report.iter().map(String::as_str).collect())
            },
            names,
            references,
            model: room.title.clone(),
            takes: (room.most.iter())
                .map(|(kind, most)| TakenFiles {
                    kind: *kind,
                    most: Some(*most).filter(|n| *n < usize::MAX),
                })
                .collect(),
            takes_in_all: Some(room.all).filter(|n| *n < usize::MAX),
        });
    }

    /// The voice the text starts with: its sound, for a speech node that clones one.
    fn voice(
        &self,
        flat: &Flat,
        found: &[Arc<Found>],
        mentions: &[Vec<(NameUse, usize, Option<usize>)>],
        said: &mut Vec<Said>,
    ) -> Option<Voice> {
        let (holder, (m, k, file)) = self.holders.iter().zip(mentions).find_map(|(h, all)| {
            let start = h.text.len() - h.text.trim_start().len();
            let first = all.first()?;
            (first.0.range.start == start && !first.0.quoted && !first.0.escaped)
                .then_some((h, first))
        })?;
        let f = &found[*k];
        let is_sound = |i: &usize| f.files[*i].kind == FileKind::Sound;
        let chosen = match file {
            Some(i) => Some(*i).filter(is_sound),
            None => (0..f.files.len()).find(is_sound),
        };
        let node = &flat.nodes[self.encoder];
        let title = short_title(&node.spec.title);
        let decl = node.spec.references.clone()?;
        let mut say = |severity, message: String| {
            said.push(Said {
                of: Some(*k),
                severity,
                problem: Problem::new("asset.no_references", message),
            })
        };
        let Some(socket) = decl.sound.first().cloned() else {
            if chosen.is_some() {
                let message = format!(
                    "{title} takes no voice clip: the name of @{} is spoken",
                    f.name
                );
                say(Severity::Info, message);
            }
            return None;
        };
        let Some(chosen) = chosen else {
            let message = format!("@{} has no sound: its name is spoken", f.name);
            say(Severity::Info, message);
            return None;
        };
        if let Err(p) = &f.files[chosen].path {
            say(Severity::Error, p.message.clone());
            return None;
        }
        let wired = super::is_set(node, &socket);
        if wired {
            let same = super::loaded_file(self.cx, flat, &node.inputs[&socket])
                .is_some_and(|(_, sha)| sha == f.files[chosen].sha256);
            if !same {
                let message = format!(
                    "{title} has another clip wired as its voice, so @{} is not used",
                    f.name
                );
                say(Severity::Warning, message);
            }
        }
        let text = decl.said.clone().filter(|p| {
            !wired
                && flat
                    .constant(self.encoder, p)
                    .is_none_or(|v| v.as_str().is_none_or(|s| s.trim().is_empty()))
                && !matches!(node.inputs.get(p), Some(FIn::Link(..)))
        });
        if let Some(p) = &text
            && f.files[chosen].said.is_none()
            && decl.said_needed
        {
            let message = format!(
                "{title} needs what the clip says, and the sound of @{} has no transcript. Write it at the file in Assets, or in {p}",
                f.name
            );
            say(Severity::Error, message);
        }
        Some(Voice {
            asset: *k,
            file: chosen,
            at: holder.at,
            port: holder.port.clone(),
            start: m.range.start,
            socket: (!wired).then_some(socket),
            said: text,
        })
    }

    /// Notes for what an asset has and the model does not get.
    fn left_out(
        &self,
        found: &[Arc<Found>],
        asked: &[Mentioned],
        sent: &[(usize, usize)],
        room: &Room,
        said: &mut Vec<Said>,
    ) {
        if room.most.is_empty() || said.iter().any(|s| s.severity == Severity::Error) {
            return;
        }
        for (k, asset) in asked.iter().enumerate() {
            let gets = |f: usize| asset.files[f].1.is_some() || sent.contains(&(k, f));
            let name = &asset.name;
            for kind in [FileKind::Picture, FileKind::Video, FileKind::Sound] {
                let of: Vec<usize> = (0..asset.files.len())
                    .filter(|f| asset.files[*f].0 == kind)
                    .collect();
                let there = of.iter().filter(|f| gets(**f)).count();
                if !asset.whole
                    || of.is_empty()
                    || !room.most.contains_key(&kind)
                    || there == of.len()
                {
                    continue;
                }
                let most = room.most[&kind];
                let limit = if most < usize::MAX {
                    plural(kind, most)
                } else {
                    "no more".into()
                };
                let message = format!(
                    "@{name}: {there} of {}. {} takes {limit}",
                    plural(kind, of.len()),
                    room.title
                );
                said.push(Said {
                    of: Some(k),
                    severity: Severity::Warning,
                    problem: Problem::new("asset.too_many", message),
                });
            }
            let other: Vec<String> = (0..asset.files.len())
                .filter(|f| asset.whole || asset.single.contains(f))
                .filter(|f| {
                    !room.most.contains_key(&asset.files[*f].0)
                        && asset.files[*f].0 != FileKind::Text
                })
                .map(|f| found[k].files[f].label.clone())
                .collect();
            if !other.is_empty()
                && asset
                    .files
                    .iter()
                    .any(|(kind, _)| room.most.contains_key(kind))
            {
                let kinds: Vec<String> = room
                    .most
                    .keys()
                    .map(|k| format!("{}s", k.as_str()))
                    .collect();
                let message = format!(
                    "@{name}: {} stays out, {} takes {} only",
                    listed(&other),
                    room.title,
                    listed(&kinds)
                );
                said.push(Said {
                    of: Some(k),
                    severity: Severity::Info,
                    problem: Problem::new("asset.kind_left_out", message),
                });
            }
        }
    }
}

/// The voice a speech node gets from an asset.
struct Voice {
    asset: usize,
    file: usize,
    /// The text whose first name it is, and where that name stands.
    at: Idx,
    port: PortName,
    start: usize,
    /// `None`: a clip is wired already.
    socket: Option<PortName>,
    /// The socket for what the clip says, when it is empty.
    said: Option<PortName>,
}

impl Voice {
    fn attach(
        &self,
        cx: &Ctx<'_>,
        flat: &mut Flat,
        encoder: Idx,
        found: &Found,
        touched: &mut BTreeSet<Idx>,
    ) -> Result<(), String> {
        let file = &found.files[self.file];
        let Some(socket) = &self.socket else {
            return Ok(());
        };
        let sound = super::load(cx, flat, encoder, file)?;
        flat.nodes[encoder].inputs.insert(socket.clone(), sound);
        if let (Some(p), Some(text)) = (&self.said, &file.said) {
            flat.nodes[encoder]
                .inputs
                .insert(p.clone(), FIn::Const(json!(text)));
        }
        touched.insert(encoder);
        Ok(())
    }
}

/// The model in "Text encode (Qwen-Image-Edit)".
fn short_title(title: &str) -> String {
    let inner = title.strip_suffix(')').and_then(|t| t.rsplit_once('('));
    match inner {
        Some((head, model)) if head.to_lowercase().contains("text encode") => model.to_owned(),
        _ => title.to_owned(),
    }
}
