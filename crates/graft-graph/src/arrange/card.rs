//! A node's card without the canvas: its size and where its rows are.

use super::{snap_up, wrapped_lines};
use crate::assets::AssetTable;
use crate::{GraphDoc, Input, Node, NodeLayout, Parts, Scope};
use graft_tokens::{self as tk, Size, Space};
use graft_types::{FileKind, NodeId, NodeSpec, OutPortRef, PortName, Type, WidgetHint};
use std::collections::BTreeSet;

/// A card, in graph units from its own corner.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Card {
    pub size: [f32; 2],
    /// Outputs, inputs and the fold, top to bottom; none when it is collapsed.
    pub rows: Vec<CardRow>,
    /// Where the rows end and a picture may begin; `None` for a node whose type is not known.
    pub media_top: Option<f32>,
    /// How tall that picture is; `None`: to the bottom of the card.
    pub media_height: Option<f32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CardRow {
    /// An output, its label at the right.
    pub out: bool,
    /// `None` for the row that adds a part and for the fold.
    pub port: Option<PortName>,
    pub label: String,
    pub top: f32,
    /// The height of its first line, where the label and the socket are.
    pub line: f32,
    /// The height of the control under it; 0 without one.
    pub control: f32,
    /// The names of assets in its text: a chip for each stands under the control.
    pub names: Vec<String>,
}

/// A node card's size in graph units, without the canvas to measure it, by the canvas's own rules (`graft-ui`
/// `canvas/rows.rs` and its controls), rounded up where a rule depends on what only the canvas knows: the hand-set
/// width and height, else the card's width, a row for each output, for each input not folded under "Advanced" its
/// row (a linked input, or one without a control) or its caption and control (a prompt, lyrics, a caption form, a
/// score, a curve or a table as tall as their text), the fold, and the smallest picture area for a node that shows
/// media. A node whose type is not known gets a row for each input it holds.
pub fn estimate_size(
    node: Option<&Node>,
    layout: Option<&NodeLayout>,
    spec: Option<&NodeSpec>,
) -> [f32; 2] {
    card(node, layout, spec, None).size
}

/// The same with the rows of the card, for a picture of it. With `assets`, the workflow's, only their names count as such.
pub fn card(
    node: Option<&Node>,
    layout: Option<&NodeLayout>,
    spec: Option<&NodeSpec>,
    assets: Option<&AssetTable>,
) -> Card {
    let width = snap_up(
        layout
            .and_then(|l| l.width)
            .unwrap_or_else(|| tk::size(Size::NodeCardWidth)),
    );
    let title = tk::size(Size::NodeTitleBand);
    if layout.is_some_and(|l| l.collapsed) {
        return Card {
            size: [width, title],
            ..Card::default()
        };
    }
    let row = tk::size(Size::NodeRow);
    let hand_set = layout.and_then(|l| l.height).unwrap_or(0.0);
    let top = title + tk::canvas::NODE_BODY_PAD;
    let Some(spec) = spec else {
        let held = node.map_or(4, |n| n.inputs.len());
        let inputs = node.into_iter().flat_map(|n| n.inputs.keys()).enumerate();
        let rows = inputs.map(|(i, port)| CardRow {
            port: Some(port.clone()),
            label: port.to_string(),
            top: top + i as f32 * row,
            line: row,
            ..CardRow::default()
        });
        return Card {
            size: [
                width,
                snap_up((top + (held + 2) as f32 * row).max(hand_set)),
            ],
            rows: rows.collect(),
            ..Card::default()
        };
    };
    let xs = tk::space(Space::Xs);
    let label = tk::font(tk::canvas::NODE_LABEL_TYPE);
    let small = tk::font(tk::TypeRole::UiSmall).line_height;
    let caption = tk::size(Size::NodeCaption);
    let per_line = {
        let inner = width - 2.0 * tk::space(Space::M) - 2.0 * xs;
        (inner / (label.size * tk::canvas::PROSE_ADVANCE))
            .floor()
            .max(1.0) as usize
    };
    let lines = |text: &str, most: usize| {
        wrapped_lines(text, per_line).clamp(tk::canvas::PROMPT_MIN_LINES, most)
    };
    let control = |hint: Option<&WidgetHint>, text: &str| match hint {
        Some(WidgetHint::Prompt {}) => {
            lines(text, tk::canvas::PROMPT_MAX_LINES) as f32 * label.line_height + 2.0 * xs
        }
        Some(WidgetHint::Lyrics { .. }) => {
            tk::size(Size::NodeControl)
                + 4.0 * xs
                + lines(text, 40) as f32 * label.line_height
                + 2.0 * small
        }
        // Six rows of fields, the composed text and a line for a problem.
        Some(WidgetHint::StructuredCaption {}) => {
            6.0 * (small + tk::size(Size::NodeControl) + xs)
                + 4.0 * xs
                + (text.lines().count().clamp(1, 15) + 1) as f32 * small
        }
        Some(WidgetHint::RepeatRows { .. }) => {
            (text.lines().count() + 2) as f32 * label.line_height + tk::size(Size::NodeControl)
        }
        Some(WidgetHint::Curve { .. }) => tk::size(Size::NodeCurveHeight),
        Some(WidgetHint::AbcScore {}) => tk::size(Size::NodePreviewMax),
        _ => tk::size(Size::NodeControl),
    };
    let outputs = spec.outputs.iter().enumerate().map(|(i, p)| CardRow {
        out: true,
        port: Some(p.name.clone()),
        label: label_of(p.name.as_str(), p.label.as_deref()),
        top: top + i as f32 * row,
        line: row,
        ..CardRow::default()
    });
    let mut rows: Vec<CardRow> = outputs.collect();
    let mut height = top + spec.outputs.len() as f32 * row;
    let (mut folded, mut media) = (false, spec.output_node || spec.view.is_some());
    for p in &spec.inputs {
        // A list input shows a row for each part it shows, then the "+" row while another part fits.
        let own = || p.name.clone();
        let parts: Vec<(PortName, Option<&Input>, bool)> = match (node, &p.variadic) {
            (Some(n), Some(_)) => match Parts::of(n, p) {
                Some(parts) => parts
                    .shown()
                    .into_iter()
                    .map(|i| (parts.port(i), n.inputs.get(&parts.port(i)), false))
                    .chain(parts.next().map(|_| (own(), None, true)))
                    .collect(),
                None => vec![(own(), None, false)],
            },
            (None, Some(_)) => vec![(own(), None, false), (own(), None, true)],
            (_, None) => vec![(own(), node.and_then(|n| n.inputs.get(&p.name)), false)],
        };
        let label = label_of(p.name.as_str(), p.label.as_deref());
        for (port, input, adds) in parts {
            let label = match port.as_str().rsplit_once('.') {
                Some((_, n)) => format!("{label} {n}"),
                None => label.clone(),
            };
            let mut shown = CardRow {
                out: false,
                port: Some(port),
                label,
                top: height,
                line: row,
                ..CardRow::default()
            };
            let linked = matches!(input, Some(Input::Link { .. }));
            if adds {
                match p.advanced {
                    true => folded = true,
                    false => {
                        (shown.port, shown.label) = (None, "+".into());
                        height += row;
                        rows.push(shown);
                    }
                }
                continue;
            }
            if p.advanced && !linked {
                folded = true;
                continue;
            }
            let ty = p.ty.concrete();
            let constant = p.widget.is_some() || ty.is_some_and(Type::is_constant_capable);
            if linked || p.link_only || !constant {
                height += row;
                rows.push(shown);
                continue;
            }
            let text = match input {
                Some(Input::Const { value }) => value.as_str().unwrap_or_default(),
                _ => "",
            };
            let hint = p.widget.as_ref();
            let multiline = hint.is_none() && p.constraints.multiline;
            let hint = if multiline {
                Some(&WidgetHint::Prompt {})
            } else {
                hint
            };
            (shown.line, shown.control) = (caption, control(hint, text));
            height += caption + shown.control + xs;
            if matches!(
                hint,
                Some(WidgetHint::Prompt {} | WidgetHint::Lyrics { .. })
            ) {
                // A chip for each name in it, one below the other when the card is narrow.
                let mut names = names(text);
                names.retain(|n| assets.is_none_or(|a| crate::assets::entry(a, n).is_some()));
                if !names.is_empty() {
                    height += names.len() as f32 * (tk::canvas::CHIP_HEIGHT + xs) + xs;
                }
                shown.names = names;
            }
            rows.push(shown);
            media |= matches!(
                hint,
                Some(
                    WidgetHint::Image {}
                        | WidgetHint::Video {}
                        | WidgetHint::Audio {}
                        | WidgetHint::TextFile { .. }
                        | WidgetHint::File { .. }
                )
            ) || (hint.is_none() && matches!(ty, Some(Type::File(_))));
        }
    }
    if folded {
        rows.push(CardRow {
            label: "Advanced".into(),
            top: height,
            line: row,
            ..CardRow::default()
        });
        height += row;
    }
    let media_top = height;
    if media {
        height += tk::size(Size::NodePreviewMin) + 2.0 * xs;
    }
    Card {
        size: [width, snap_up((height + tk::space(Space::S)).max(hand_set))],
        rows,
        media_top: Some(media_top),
        media_height: None,
    }
}

/// The card of an Asset node, which is mostly the picture of its asset, the outputs under it: `asset` and those the asset has
/// a file for, or that are linked. `drawn`: the size the canvas gave it, which knows the choices it shows.
pub fn asset_card(
    doc: &GraphDoc,
    scope: &Scope,
    id: &NodeId,
    spec: &NodeSpec,
    drawn: Option<[f32; 2]>,
) -> Card {
    let node = doc.node(scope, id);
    let layout = doc.scope_layout(scope).and_then(|l| l.nodes.get(id));
    let plain = card(node, layout, Some(spec), None);
    if layout.is_some_and(|l| l.collapsed) {
        return plain;
    }
    let name = node.and_then(
        |n| match n.inputs.get(&PortName::new(crate::assets::NODE_NAME))? {
            Input::Const { value } => value.as_str(),
            Input::Link { .. } => None,
        },
    );
    let bound = name.and_then(|name| crate::assets::entry(&doc.assets, name));
    let has = |kind: FileKind| bound.is_some_and(|(_, b)| b.files.iter().any(|f| f.kind == kind));
    let links: Vec<&OutPortRef> = doc.links(scope).map(|(_, from)| from).collect();
    let mut outputs: Vec<_> = (spec.outputs.iter())
        .filter(|p| match p.name.as_str() {
            "picture" => has(FileKind::Picture),
            "video" => has(FileKind::Video),
            "sound" => has(FileKind::Sound),
            "text" => has(FileKind::Text),
            "file" => has(FileKind::Other),
            _ => true,
        } || links.iter().any(|l| l.node == *id && l.port == p.name))
        .collect();
    outputs.sort_by_key(|p| p.name.as_str() != "asset");
    let row = tk::size(Size::NodeRow);
    let [width, gap] = [drawn.map_or(plain.size[0], |d| d[0]), tk::space(Space::S)];
    let top = tk::size(Size::NodeTitleBand) + tk::canvas::NODE_BODY_PAD;
    let picture = (width - 2.0 * tk::space(Space::M)) * tk::canvas::ASSET_PICTURE_ASPECT;
    let about = tk::font(tk::TypeRole::UiSmall).line_height;
    let under = top + picture + gap + about + gap;
    let rows = outputs.len() as f32 * row;
    let size = drawn.unwrap_or([width, snap_up(under + rows + gap)]);
    let first = (size[1] - gap - rows).max(top);
    let rows = outputs.iter().enumerate().map(|(i, p)| CardRow {
        out: true,
        port: Some(p.name.clone()),
        label: label_of(p.name.as_str(), p.label.as_deref()),
        top: first + i as f32 * row,
        line: row,
        ..CardRow::default()
    });
    Card {
        size,
        rows: rows.collect(),
        media_top: Some(top),
        media_height: Some(picture.min(size[1] - top)),
    }
}

/// The names of assets a text may hold: its words with an @ before them, each once.
fn names(text: &str) -> Vec<String> {
    let word = |w: &str| {
        let w = w.strip_prefix(['(', '[', '"', '\'']).unwrap_or(w);
        let w = w.strip_prefix('@')?;
        let end = w.find(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '-')));
        let w = &w[..end.unwrap_or(w.len())];
        (!w.is_empty()).then(|| w.to_owned())
    };
    let mut seen = BTreeSet::new();
    let all = text.split_whitespace().filter_map(word);
    all.filter(|w| seen.insert(w.to_lowercase())).collect()
}

fn label_of(name: &str, label: Option<&str>) -> String {
    match label {
        Some(l) if l.chars().any(char::is_uppercase) => l.to_owned(),
        l => words(l.unwrap_or(name)),
    }
}

/// "filename_prefix" as the card shows it: "Filename Prefix".
fn words(name: &str) -> String {
    let word = |w: &str| {
        let mut c = w.chars();
        let first = c.next().map(|c| c.to_uppercase().collect::<String>());
        first.unwrap_or_default() + c.as_str()
    };
    let all: Vec<String> = name.split(['_', '.']).map(word).collect();
    all.join(" ")
}
