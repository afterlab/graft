//! Where the references of a prompt go: free sockets, a chain of small nodes, or nodes behind the encoder.

use super::find::FoundFile;
use super::{
    add, conditioning_out, downstream, is_set, load, loaded_file, node_type, output_like, port,
};
use crate::Ctx;
use crate::check::Typed;
use crate::flat::{FIn, Flat, Idx};
use crate::prune::Tgt;
use graft_types::*;
use std::collections::{BTreeMap, BTreeSet};

/// A reference that is wired in the workflow.
#[derive(Clone, Debug)]
pub(crate) struct Wired {
    pub kind: FileKind,
    pub sha256: Option<Sha256>,
    pub sound: Sound,
}

/// Whether a video's own sound is a reference too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sound {
    Yes,
    No,
    Unknown,
}

impl From<Option<bool>> for Sound {
    fn from(v: Option<bool>) -> Self {
        match v {
            Some(true) => Self::Yes,
            Some(false) => Self::No,
            None => Self::Unknown,
        }
    }
}

/// The node that takes the references of an encoder, how it does, and what it has.
#[derive(Clone)]
pub(crate) struct Place {
    pub at: Idx,
    pub decl: ReferenceSpec,
    /// The declaration of the small node of a list.
    link: Option<ReferenceSpec>,
    pub wired: Vec<Wired>,
    /// `after`: the last node of the kind that is there already, or the encoder.
    end: Idx,
}

/// `None` for an encoder that reads words only.
pub(crate) fn of(cx: &Ctx<'_>, flat: &Flat, encoder: Idx) -> Result<Option<Place>, String> {
    let shaped = |i: Idx| {
        let decl = flat.nodes[i].spec.references.clone()?;
        let takes = matches!(
            decl.shape,
            ReferenceShape::Slots | ReferenceShape::List | ReferenceShape::After
        );
        takes.then_some((i, decl))
    };
    let later = || {
        let mut all = downstream(flat, encoder).into_iter().map(|(i, _)| i);
        all.find_map(|i| shaped(i).filter(|(_, d)| d.shape == ReferenceShape::Slots))
    };
    let Some((at, decl)) = shaped(encoder).or_else(later) else {
        return Ok(None);
    };
    let mut place = Place {
        at,
        link: None,
        wired: Vec::new(),
        end: at,
        decl,
    };
    match place.decl.shape {
        ReferenceShape::Slots => place.wired = in_sockets(cx, flat, at, &place.decl.clone()),
        ReferenceShape::List => {
            let own = &flat.nodes[at].plugin;
            let name = place.decl.node.as_deref().unwrap_or_default();
            let link = node_type(cx, own, name).and_then(|(_, s)| s.references.clone());
            place.link = link.filter(|l| l.input.is_some());
            if place.link.is_none() || place.decl.input.is_none() {
                return Err(format!("its reference node {name} is not installed"));
            }
            place.wired = in_chain(cx, flat, &place)?;
        }
        _ => {
            let (end, mut wired) = behind(cx, flat, &place);
            // Pictures wired to the encoder itself count when no reference node follows it yet.
            if wired.is_empty() {
                let own = ReferenceSpec {
                    picture: place.decl.also.clone(),
                    ..ReferenceSpec::default()
                };
                wired = in_sockets(cx, flat, at, &own);
            }
            (place.end, place.wired) = (end, wired);
        }
    }
    Ok(Some(place))
}

/// The filled sockets, in the order the node numbers them.
fn in_sockets(cx: &Ctx<'_>, flat: &Flat, at: Idx, decl: &ReferenceSpec) -> Vec<Wired> {
    let node = &flat.nodes[at];
    let mut out = Vec::new();
    for kind in [FileKind::Picture, FileKind::Video, FileKind::Sound] {
        for socket in decl.sockets(kind) {
            let mut parts: Vec<&PortName> = node
                .inputs
                .keys()
                .filter(|p| p.base() == socket.as_str())
                .collect();
            parts.sort_by_key(|p| p.variadic_index());
            out.extend(
                parts
                    .into_iter()
                    .filter(|p| is_set(node, p))
                    .map(|p| Wired {
                        kind,
                        sha256: loaded_file(cx, flat, &node.inputs[p]).map(|(_, sha)| sha),
                        sound: Sound::No,
                    }),
            );
        }
    }
    out
}

/// The chain of small nodes that is wired, first to last.
fn in_chain(cx: &Ctx<'_>, flat: &Flat, place: &Place) -> Result<Vec<Wired>, String> {
    let (Some(link), Some(socket)) = (&place.link, &place.decl.input) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    let mut next = flat.nodes[place.at]
        .inputs
        .get(socket)
        .map(|v| flat.chase(v));
    while let Some(v) = next.filter(|v| !matches!(v, FIn::Const(serde_json::Value::Null))) {
        let small = match &v {
            FIn::Link(i, _) if flat.nodes[*i].spec.references.as_ref() == Some(link) => *i,
            _ => return Err("the references wired to it come through another node, so they cannot be numbered. Wire the reference nodes straight to it".into()),
        };
        let node = &flat.nodes[small];
        let kinds = [FileKind::Picture, FileKind::Video, FileKind::Sound];
        let given = kinds.into_iter().find_map(|k| {
            let socket = link.sockets(k).iter().find(|p| is_set(node, p))?;
            Some((k, socket))
        });
        if let Some((kind, socket)) = given {
            let file = loaded_file(cx, flat, &node.inputs[socket]);
            let off = link.video_sound.as_ref().is_none_or(|p| {
                flat.constant(small, p).and_then(serde_json::Value::as_bool) == Some(false)
            });
            let sound = match (&file, kind) {
                (_, FileKind::Video) if off => Sound::No,
                (Some((path, _)), FileKind::Video) => cx.assets.has_sound(path).into(),
                (None, FileKind::Video) => Sound::Unknown,
                _ => Sound::No,
            };
            out.push(Wired {
                kind,
                sha256: file.map(|(_, sha)| sha),
                sound,
            });
        }
        let before = link.input.as_ref().and_then(|p| node.inputs.get(p));
        next = before.map(|v| flat.chase(v));
    }
    out.reverse();
    Ok(out)
}

/// The reference nodes that follow the encoder one after the other, and the last of them.
fn behind(cx: &Ctx<'_>, flat: &Flat, place: &Place) -> (Idx, Vec<Wired>) {
    let own = &flat.nodes[place.at].plugin;
    let name = place.decl.node.as_deref().unwrap_or_default();
    let small = node_type(cx, own, name).map(|(p, s)| (p, s.id.clone()));
    let consumers = flat.consumers();
    let (mut at, mut end, mut wired) = (place.at, place.at, Vec::new());
    // Along the prompt: other nodes that change it (guidance) stand between.
    for _ in 0..flat.nodes.len() {
        let mut next = consumers[at].iter().filter(|(c, _, out)| {
            let gives = flat.nodes[at].spec.outputs.iter().find(|o| o.name == *out);
            gives.is_some_and(|o| super::is_conditioning(&o.ty))
                && conditioning_out(&flat.nodes[*c].spec).is_some()
        });
        let (Some(&(c, _, _)), None) = (next.next(), next.next()) else {
            break;
        };
        at = c;
        let node = &flat.nodes[c];
        if small.as_ref() != Some(&(node.plugin.clone(), node.spec.id.clone())) {
            continue;
        }
        // The picture itself, or the one behind its VAE Encode.
        let socket = place.decl.picture.first().or(place.decl.latent.as_ref());
        let file = socket
            .and_then(|p| node.inputs.get(p))
            .and_then(|v| loaded_file(cx, flat, v));
        wired.push(Wired {
            kind: FileKind::Picture,
            sha256: file.map(|(_, sha)| sha),
            sound: Sound::No,
        });
        end = c;
    }
    (end, wired)
}

impl Place {
    /// How many files of a kind there is room for in all; absent: it takes none.
    pub fn room(&self, flat: &Flat) -> BTreeMap<FileKind, usize> {
        let mut out = BTreeMap::new();
        for kind in [FileKind::Picture, FileKind::Video, FileKind::Sound] {
            let sockets = match self.decl.shape {
                ReferenceShape::Slots
                    if kind == FileKind::Picture
                        && (self.decl.batch && !self.decl.picture.is_empty()
                            || self.more_free(flat)) =>
                {
                    usize::MAX
                }
                ReferenceShape::Slots => {
                    let spec = &flat.nodes[self.at].spec;
                    let one = |p: &PortName| match spec.input_port(p)?.variadic.as_ref() {
                        Some(v) => Some(v.max.map_or(usize::MAX, |m| m as usize)),
                        None => Some(1),
                    };
                    let all = self.decl.sockets(kind).iter().filter_map(one);
                    all.fold(0usize, usize::saturating_add)
                }
                ReferenceShape::List => {
                    let has = self
                        .link
                        .as_ref()
                        .is_some_and(|l| !l.sockets(kind).is_empty());
                    if has { usize::MAX } else { 0 }
                }
                _ if kind == FileKind::Picture => usize::MAX,
                _ => 0,
            };
            let most = self
                .decl
                .most
                .get(&kind)
                .map_or(usize::MAX, |n| *n as usize);
            if sockets.min(most) > 0 {
                out.insert(kind, sockets.min(most));
            }
        }
        out
    }

    /// Whether the list for further pictures can still be filled.
    fn more_free(&self, flat: &Flat) -> bool {
        let more = self.decl.more.as_ref();
        more.is_some_and(|p| !is_set(&flat.nodes[self.at], p))
    }

    /// Whether a video that is added brings its own sound as a reference.
    pub fn video_brings_sound(&self) -> bool {
        self.link.as_ref().is_some_and(|l| l.video_sound.is_some())
    }

    /// Adds the files behind those that are wired. `touched` gets the nodes whose inputs changed.
    pub fn attach(
        &self,
        cx: &Ctx<'_>,
        flat: &mut Flat,
        t: &Typed,
        tgts: &mut [Tgt],
        files: &[&FoundFile],
        touched: &mut BTreeSet<Idx>,
    ) -> Result<(), String> {
        if files.is_empty() {
            return Ok(());
        }
        touched.insert(self.at);
        match self.decl.shape {
            ReferenceShape::Slots if self.decl.batch => self.to_batch(cx, flat, files),
            ReferenceShape::Slots => self.to_sockets(cx, flat, t, files, touched),
            ReferenceShape::List => self.to_chain(cx, flat, files),
            _ => self.after(cx, flat, t, tgts, files, touched),
        }
    }

    /// `picture` through the node that sizes it, when the model wants one.
    fn sized(
        &self,
        cx: &Ctx<'_>,
        flat: &mut Flat,
        picture: FIn,
        several: bool,
    ) -> Result<FIn, String> {
        let Some(size) = &self.decl.size else {
            return Ok(picture);
        };
        let own = flat.nodes[self.at].plugin.clone();
        let mut inputs = vec![(size.input.clone(), picture)];
        let sets = size
            .set
            .iter()
            .chain(several.then_some(&size.set_several).into_iter().flatten());
        inputs.extend(sets.map(|(p, v)| (p.clone(), FIn::Const(v.clone()))));
        let node = &flat.nodes[self.at];
        inputs.extend(size.take.iter().filter_map(|p| {
            let set = node.inputs.get(p).cloned();
            let default = || node.spec.input_port(p)?.default.clone().map(FIn::Const);
            Some((p.clone(), set.or_else(default)?))
        }));
        let n = add(cx, flat, self.at, (&own, &size.node), inputs)?;
        Ok(FIn::Link(n, size.output.clone()))
    }

    /// All pictures as one batch into one socket, on one size.
    fn to_batch(&self, cx: &Ctx<'_>, flat: &mut Flat, files: &[&FoundFile]) -> Result<(), String> {
        let socket = self.decl.picture[0].clone();
        let node = &flat.nodes[self.at];
        let wired = is_set(node, &socket).then(|| node.inputs[&socket].clone());
        let several = usize::from(wired.is_some()) + files.len() > 1;
        let mut all: Vec<FIn> = wired.into_iter().collect();
        for file in files {
            all.push(load(cx, flat, self.at, file)?);
        }
        let value = if several {
            let mut items = Vec::new();
            for (n, picture) in all.into_iter().enumerate() {
                let picture = self.sized(cx, flat, picture, true)?;
                items.push((port(&format!("items.{n}")), picture));
            }
            let core = PluginName::new(super::CORE);
            let n = add(cx, flat, self.at, (&core, "ImageBatch"), items)?;
            FIn::Link(n, port("image"))
        } else {
            all.remove(0)
        };
        flat.nodes[self.at].inputs.insert(socket, value);
        Ok(())
    }

    fn to_sockets(
        &self,
        cx: &Ctx<'_>,
        flat: &mut Flat,
        t: &Typed,
        files: &[&FoundFile],
        touched: &mut BTreeSet<Idx>,
    ) -> Result<(), String> {
        for kind in [FileKind::Picture, FileKind::Video, FileKind::Sound] {
            let files: Vec<&&FoundFile> = files.iter().filter(|f| f.kind == kind).collect();
            if files.is_empty() {
                continue;
            }
            let spec = flat.nodes[self.at].spec.clone();
            let have: Vec<PortName> = flat.nodes[self.at].inputs.keys().cloned().collect();
            let mut all: Vec<PortName> = Vec::new();
            for socket in self.decl.sockets(kind) {
                if spec
                    .input_port(socket)
                    .is_some_and(|p| p.variadic.is_some())
                {
                    let used = have.iter().filter(|p| p.base() == socket.as_str());
                    let next = used
                        .filter_map(|p| p.variadic_index())
                        .max()
                        .map_or(0, |n| n + 1);
                    let count = next + files.len() as u32;
                    all.extend((0..count).map(|n| port(&format!("{socket}.{n}"))));
                } else {
                    all.push(socket.clone());
                }
            }
            // What is wired keeps its number: new files come after it, and only when there is no socket left there do the
            // wired ones move together.
            let taken: Vec<usize> = (0..all.len())
                .filter(|k| is_set(&flat.nodes[self.at], &all[*k]))
                .collect();
            let mut first = taken.last().map_or(0, |k| k + 1);
            if all.len() - first < files.len() && first > taken.len() {
                let wired: Vec<FIn> = (taken.iter())
                    .filter_map(|k| flat.nodes[self.at].inputs.remove(&all[*k]))
                    .collect();
                first = wired.len();
                for (k, v) in wired.into_iter().enumerate() {
                    flat.nodes[self.at].inputs.insert(all[k].clone(), v);
                }
            }
            let several = self.wired.len() + files.len() > 1;
            let mut rest = Vec::new();
            for (n, file) in files.iter().enumerate() {
                let mut link = load(cx, flat, self.at, file)?;
                if kind == FileKind::Picture {
                    link = self.sized(cx, flat, link, several)?;
                    if self.decl.latent.is_some() {
                        let vae = the_vae(flat, t, self.at)?;
                        let encode = [(port("vae"), vae), (port("image"), link)];
                        let core = PluginName::new(super::CORE);
                        let e = add(cx, flat, self.at, (&core, "VAEEncode"), encode)?;
                        link = FIn::Link(e, port("latent"));
                    }
                }
                match all.get(first + n) {
                    Some(socket) => drop(flat.nodes[self.at].inputs.insert(socket.clone(), link)),
                    None => rest.push((port(&format!("items.{}", rest.len())), link)),
                }
            }
            if let Some(more) = self.decl.more.clone().filter(|_| !rest.is_empty()) {
                let std = PluginName::new("graft.std");
                let list = add(cx, flat, self.at, (&std, "MakeList"), rest)?;
                flat.nodes[self.at]
                    .inputs
                    .insert(more, FIn::Link(list, port("list")));
                touched.insert(list);
            }
        }
        Ok(())
    }

    fn to_chain(&self, cx: &Ctx<'_>, flat: &mut Flat, files: &[&FoundFile]) -> Result<(), String> {
        let (Some(link), Some(socket)) = (&self.link, &self.decl.input) else {
            return Err("it declares no list".into());
        };
        let own = flat.nodes[self.at].plugin.clone();
        let name = self.decl.node.clone().unwrap_or_default();
        let goes_in = link
            .input
            .clone()
            .ok_or("its reference node has no input for the list")?;
        for file in files {
            let picture = load(cx, flat, self.at, file)?;
            let mut inputs = vec![(link.sockets(file.kind)[0].clone(), picture)];
            let before = flat.nodes[self.at].inputs.get(socket).cloned();
            let before = before.filter(|v| !matches!(v, FIn::Const(serde_json::Value::Null)));
            inputs.extend(before.map(|v| (goes_in.clone(), v)));
            let n = add(cx, flat, self.at, (&own, &name), inputs)?;
            let out = output_like(&flat.nodes[n].spec, &goes_in)
                .ok_or("its reference node gives no list")?;
            flat.nodes[self.at]
                .inputs
                .insert(socket.clone(), FIn::Link(n, out));
        }
        Ok(())
    }

    fn after(
        &self,
        cx: &Ctx<'_>,
        flat: &mut Flat,
        t: &Typed,
        tgts: &mut [Tgt],
        files: &[&FoundFile],
        touched: &mut BTreeSet<Idx>,
    ) -> Result<(), String> {
        let decl = &self.decl;
        let own = flat.nodes[self.at].plugin.clone();
        let name = decl.node.clone().unwrap_or_default();
        let (_, small) = node_type(cx, &own, &name)
            .ok_or_else(|| format!("the node {name} it needs is not installed"))?;
        let goes_in = small
            .inputs
            .iter()
            .find(|p| super::is_conditioning(&p.ty))
            .map(|p| p.name.clone());
        let goes_in = goes_in.ok_or_else(|| format!("{name} takes no prompt"))?;
        let out = conditioning_out(&small).ok_or_else(|| format!("{name} gives no prompt"))?;
        let start = conditioning_out(&flat.nodes[self.end].spec).ok_or("it gives no prompt")?;
        let vae = match (&decl.latent, &decl.vae) {
            (None, None) => None,
            _ => Some(the_vae(flat, t, self.at)?),
        };
        let target = match &decl.target {
            Some(socket) => {
                let latent = the_target(flat, self.at)
                    .ok_or("the size of the picture to make is not known here")?;
                Some((socket.clone(), latent))
            }
            None => None,
        };
        let readers: Vec<(Idx, PortName)> = (flat.consumers()[self.end].iter())
            .filter(|(_, _, o)| *o == start)
            .map(|(c, p, _)| (*c, p.clone()))
            .collect();
        let mut end = FIn::Link(self.end, start.clone());
        let several = self.wired.len() + files.len() > 1;
        let core = PluginName::new(super::CORE);
        for file in files {
            let loaded = load(cx, flat, self.at, file)?;
            let free = decl.also.iter().find(|p| !is_set(&flat.nodes[self.at], p));
            if let Some(socket) = free.cloned() {
                flat.nodes[self.at].inputs.insert(socket, loaded.clone());
            }
            let picture = self.sized(cx, flat, loaded, several)?;
            let mut inputs = vec![(goes_in.clone(), end.clone())];
            inputs.extend(target.clone());
            match (&decl.latent, &decl.vae, &vae) {
                (Some(latent), _, Some(vae)) => {
                    let encode = [(port("vae"), vae.clone()), (port("image"), picture)];
                    let n = add(cx, flat, self.at, (&core, "VAEEncode"), encode)?;
                    inputs.push((latent.clone(), FIn::Link(n, port("latent"))));
                }
                (_, encodes, vae) => {
                    let socket = decl
                        .picture
                        .first()
                        .ok_or("it declares no socket for a picture")?;
                    inputs.push((socket.clone(), picture));
                    inputs.extend(encodes.clone().zip(vae.clone()));
                }
            }
            let n = add(cx, flat, self.at, (&own, &name), inputs)?;
            end = FIn::Link(n, out.clone());
        }
        for (c, p) in readers {
            flat.nodes[c].inputs.insert(p, end.clone());
            touched.insert(c);
        }
        for tgt in tgts {
            if let Tgt::Out { src, .. } = tgt
                && flat.chase(src) == FIn::Link(self.end, start.clone())
            {
                *src = end.clone();
            }
        }
        Ok(())
    }

    /// What a node of this type has wired as references.
    fn references(&self, flat: &Flat, at: Idx) -> Vec<(PortName, FIn)> {
        let kinds = [FileKind::Picture, FileKind::Video, FileKind::Sound];
        let mut sockets: Vec<&PortName> =
            kinds.iter().flat_map(|k| self.decl.sockets(*k)).collect();
        sockets.extend(&self.decl.input);
        sockets.extend(&self.decl.more);
        sockets.extend(&self.decl.also);
        if self.decl.shape == ReferenceShape::After {
            sockets = self.decl.also.iter().collect();
        }
        let mine = flat.nodes[at].inputs.iter();
        mine.filter(|(p, _)| sockets.iter().any(|s| s.as_str() == p.base()))
            .map(|(p, v)| (p.clone(), flat.chase(v)))
            .collect()
    }

    /// The encoder of the negative prompt that gets the same references: of the same type, with none of its own or with
    /// the same ones. It is looked for before anything is added.
    pub fn partner(&self, flat: &Flat) -> Option<Idx> {
        if !self.decl.pairs {
            return None;
        }
        let (at, _) =
            (downstream(flat, self.at).into_iter()).find(|(_, p)| p.as_str() == "positive")?;
        let mut v = flat.chase(flat.nodes[at].inputs.get(&port("negative"))?);
        for _ in 0..flat.nodes.len() {
            let FIn::Link(i, _) = v else { return None };
            let node = &flat.nodes[i];
            if node.ty == flat.nodes[self.at].ty {
                let theirs = self.references(flat, i);
                let free =
                    i != self.at && (theirs.is_empty() || theirs == self.references(flat, self.at));
                return free.then_some(i);
            }
            let (_, before) = (node.inputs.iter()).find(|(p, _)| {
                node.spec
                    .input_port(p)
                    .is_some_and(|s| super::is_conditioning(&s.ty))
            })?;
            v = flat.chase(before);
        }
        None
    }

    /// Wires what this node has as references to its partner too; reference nodes behind the encoder are its own, so it gets
    /// those of `files` as well.
    pub fn copy_to(
        &self,
        cx: &Ctx<'_>,
        flat: &mut Flat,
        t: &Typed,
        tgts: &mut [Tgt],
        files: &[&FoundFile],
        partner: Idx,
        touched: &mut BTreeSet<Idx>,
    ) -> Result<(), String> {
        let mine = self.references(flat, self.at);
        flat.nodes[partner].inputs.extend(mine);
        touched.insert(partner);
        if self.decl.shape != ReferenceShape::After || !self.decl.also.is_empty() {
            return Ok(());
        }
        match of(cx, flat, partner)? {
            // Its own, different references stay as they are.
            Some(other)
                if other
                    .wired
                    .iter()
                    .map(|w| &w.sha256)
                    .eq(self.wired.iter().map(|w| &w.sha256)) =>
            {
                other.after(cx, flat, t, tgts, files, touched)
            }
            _ => Ok(()),
        }
    }
}

/// Whether a first check may leave a socket empty because a name can still fill it.
pub(crate) fn fills(decl: &ReferenceSpec, socket: &PortName) -> bool {
    let kinds = [FileKind::Picture, FileKind::Video, FileKind::Sound];
    match decl.shape {
        ReferenceShape::Slots | ReferenceShape::List => {
            decl.input.as_ref() == Some(socket)
                || kinds.iter().any(|k| decl.sockets(*k).contains(socket))
        }
        ReferenceShape::After => decl.also.contains(socket),
        _ => false,
    }
}

/// The one VAE loader of the workflow that fits the encoder's family.
fn the_vae(flat: &Flat, t: &Typed, encoder: Idx) -> Result<FIn, String> {
    let family = t.outs[encoder].values().find_map(|ty| match ty {
        Type::Conditioning(a) => Some(a.clone()),
        _ => None,
    });
    let mut all = Vec::new();
    for (i, node) in flat.nodes.iter().enumerate().take(t.outs.len()) {
        for (out, ty) in &t.outs[i] {
            if node.alive
                && let Type::Vae(a) = ty
                && family
                    .as_ref()
                    .is_none_or(|f| a.is_within(f) || f.is_within(a))
            {
                all.push(FIn::Link(i, out.clone()));
            }
        }
    }
    // A node that only hands one of these on (tiling settings) is the same VAE; one that makes another family's VAE from
    // a loaded one (FLUX 3) is not handed anything of this family.
    let hands_on = |v: &FIn| {
        let FIn::Link(i, _) = v else { return false };
        let mut inputs = flat.nodes[*i].inputs.values();
        inputs.any(|input| all.contains(&flat.chase(input)))
    };
    let found: Vec<FIn> = all.iter().filter(|v| !hands_on(v)).cloned().collect();
    match found.as_slice() {
        [one] => Ok(one.clone()),
        [] => Err("it needs a VAE to read a picture, and the workflow loads none of this family. Add Load VAE, or wire the picture yourself".into()),
        _ => Err("the workflow loads more than one VAE of this family, so it is not clear which one reads the picture. Wire the picture yourself with VAE encode and a reference node".into()),
    }
}

/// The latent that the sampler of this conditioning starts from.
fn the_target(flat: &Flat, encoder: Idx) -> Option<FIn> {
    let latent = |i: Idx| {
        let node = &flat.nodes[i];
        let samples = node.spec.inputs.iter().any(|p| {
            matches!(
                &p.ty,
                TypeExpr::ArchVar {
                    ctor: ArchCtor::Model,
                    ..
                }
            )
        });
        let socket = node.spec.inputs.iter().find(|p| {
            matches!(
                &p.ty,
                TypeExpr::ArchVar {
                    ctor: ArchCtor::Latent,
                    ..
                }
            )
        })?;
        samples
            .then(|| node.inputs.get(&socket.name).cloned())
            .flatten()
    };
    downstream(flat, encoder)
        .into_iter()
        .find_map(|(i, _)| latent(i))
}
