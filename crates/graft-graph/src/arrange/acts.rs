//! What is done with one frame at a time, as its menu on the canvas does it: add, rename, colour, fit, move with all in it,
//! remove and keep the nodes.

use super::groups::{Work, union};
use super::{FRAME_COLORS, FrameAct, FrameDo, frame_id, step};
use crate::{Frame, FrameMode};
use graft_tokens::canvas::LABEL_NAMES;
use graft_types::{FrameId, NodeId, TokenName};

impl Work<'_> {
    pub(super) fn act(&mut self, a: &FrameAct) -> Result<(), String> {
        let title = || {
            let title = a.title.as_deref().map(str::trim).filter(|t| !t.is_empty());
            title.ok_or("the frame needs a title".to_owned())
        };
        let color = a.color.as_deref().map(color).transpose()?;
        if a.act == FrameDo::Add {
            let title = title()?;
            self.place_as_drawn(&a.nodes);
            let around = a.nodes.iter().map(|n| self.rect(n)).reduce(union);
            let rect = around.ok_or("a new frame names the nodes it goes round (nodes)")?;
            let id = match &a.id {
                Some(id) if self.now.frames.contains_key(&FrameId::new(id)) => {
                    return Err(format!("there is a frame {id} already"));
                }
                Some(id) => FrameId::new(id),
                // Not the id a stage of this title has: it is a group, which a later staging keeps.
                None => frame_id(&format!("group {title}"), &self.now),
            };
            let next = FRAME_COLORS[self.now.frames.len() % FRAME_COLORS.len()];
            let frame = Frame {
                rect,
                title: title.to_owned(),
                color: color.unwrap_or_else(|| TokenName::new(next)),
                locked: false,
                mode: FrameMode::Active,
                extra: Default::default(),
            };
            self.now.frames.insert(id.clone(), frame);
            self.fit(&id, &a.nodes.iter().cloned().collect());
            return Ok(());
        }
        let id = self.named(a.id.as_deref())?;
        let frame = self.now.frames[&id].clone();
        let still = |what: &str| match frame.locked {
            true => Err(format!(
                "the frame {:?} is locked: it does not {what} until the user unlocks it",
                frame.title
            )),
            false => Ok(()),
        };
        match a.act {
            FrameDo::Add => {}
            FrameDo::Rename => {
                let title = title()?.to_owned();
                self.now.frames.entry(id).and_modify(|f| f.title = title);
            }
            FrameDo::Color => {
                let color = color.ok_or("which color? label1 to label8, or its name")?;
                self.now.frames.entry(id).and_modify(|f| f.color = color);
            }
            FrameDo::Fit => {
                still("change its size")?;
                let held = self.held(&id);
                if !self.fit(&id, &held) {
                    return Err(format!("the frame {:?} holds nothing to fit", frame.title));
                }
            }
            FrameDo::Move => {
                still("move")?;
                let held = self.held(&id);
                let mut nodes = held.iter();
                let locked = |n: &&NodeId| self.now.nodes.get(*n).is_some_and(|l| l.locked);
                if let Some(n) = nodes.find(locked) {
                    return Err(format!(
                        "the node {n} in the frame {:?} is locked: the frame does not move without it",
                        frame.title
                    ));
                }
                let d = step(a.to, a.by, Some([frame.rect[0], frame.rect[1]]))?;
                self.carry(&id, d);
            }
            FrameDo::Remove => self.drop_frame(&id, "asked for"),
        }
        Ok(())
    }

    /// A frame by its id, or by a title only it has.
    fn named(&self, name: Option<&str>) -> Result<FrameId, String> {
        let name = name.unwrap_or_default().trim();
        if self.now.frames.contains_key(&FrameId::new(name)) {
            return Ok(FrameId::new(name));
        }
        let all = self.now.frames.iter();
        let mut same = all.filter(|(_, f)| f.title.trim().eq_ignore_ascii_case(name));
        match (same.next(), same.next()) {
            (Some((id, _)), None) => Ok(id.clone()),
            (Some(_), Some(_)) => Err(format!(
                "more than one frame is called {name:?}: use its id"
            )),
            _ => {
                let all: Vec<String> = (self.now.frames.iter())
                    .map(|(id, f)| format!("{id} {:?}", f.title))
                    .collect();
                Err(match all.is_empty() {
                    true => "there are no frames".into(),
                    false => format!("there is no frame {name:?}; there are {}", all.join(", ")),
                })
            }
        }
    }
}

fn color(name: &str) -> Result<TokenName, String> {
    let known = FRAME_COLORS.iter().zip(LABEL_NAMES);
    let mut same = known.filter(|(label, word)| {
        label.eq_ignore_ascii_case(name.trim()) || word.eq_ignore_ascii_case(name.trim())
    });
    same.next()
        .map(|(label, _)| TokenName::new(*label))
        .ok_or_else(|| {
            format!(
                "there is no color {name:?}: label1 to label8, or {}",
                LABEL_NAMES.join(", ")
            )
        })
}
