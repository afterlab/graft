//! `view_workflow`: a picture of a workflow as the canvas shows it, drawn here from the document, so that it needs no window
//! and no tab in front. The places, sizes and pictures of the cards are those the window drew last ([`Cards`]).

use crate::{
    args::parse,
    arranged::Cards,
    assets,
    call::Call,
    outputs::thumbnail,
    reply::{Reply, ToolResult},
    results::Viewed,
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use graft_core::{
    graph::{
        FrameMode, GraphDoc, Input, Node, NodeMode, Scope, ScopeLayout,
        arrange::{Card, CardRow},
        assets::{NODE_NAME, entry, is_asset_node},
    },
    types::{AssetId, BoundFile, FileKind, NodeId, NodeTypeRef, PortName, Type, TypeExpr},
};
use graft_tokens::{self as tk, ColorRole, Rgba, Size, SocketRole, SocketShape, Space, TypeRole};
use resvg::{tiny_skia, usvg};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt::Write,
    sync::{Arc, LazyLock},
};

const MAX_SIDE: u32 = 1_568;
/// Free canvas round what is shown, in graph units.
const MARGIN: f32 = 50.0;
/// Of a part that is asked for: with the ends of its wires.
const MARGIN_PART: f32 = 120.0;
/// Text smaller than this in the picture (pixels) is left out: nobody could read it.
const LEAST_TEXT: f32 = 4.5;
/// The picture a card shows, at most this wide.
const PREVIEW: u32 = 768;
const MAX_PICTURE_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ViewArgs {
    doc: Option<String>,
    scope: Option<String>,
    #[serde(default)]
    nodes: Vec<String>,
    max_side: Option<u32>,
}

/// The vendored fonts, and the system's for the letters those lack.
static FONTS: LazyLock<Arc<usvg::fontdb::Database>> = LazyLock::new(|| {
    use tk::fonts::{GEIST_MONO, INTER_MEDIUM, INTER_REGULAR, INTER_SEMIBOLD};
    let mut db = usvg::fontdb::Database::new();
    db.load_system_fonts();
    for font in [INTER_REGULAR, INTER_MEDIUM, INTER_SEMIBOLD, GEIST_MONO] {
        db.load_font_data(font.to_vec());
    }
    Arc::new(db)
});

pub(crate) async fn view_workflow(c: &Call<'_>, a: Option<Map<String, Value>>) -> ToolResult {
    let a: ViewArgs = parse("view_workflow", a)?;
    let doc = c.doc(a.doc).await?;
    let scope = a.scope.as_deref().unwrap_or("root");
    let scope: Scope = scope.parse().map_err(Reply::error)?;
    let (revision, graph) = c.engine.get_graph(doc.clone()).await?;
    if !graph.has_scope(&scope) {
        return Err(Reply::error(format!("there is no subgraph {scope}")));
    }
    let cards = Cards::of(c, &doc, &graph, std::slice::from_ref(&scope)).await;
    let arranged = cards.look(&graph, &scope);
    let (graph, _) = cards.settled(&graph, &scope, true);
    let only: BTreeSet<NodeId> = a.nodes.iter().map(NodeId::new).collect();
    if let Some(id) = only.iter().find(|id| !arranged.nodes.contains_key(*id)) {
        return Err(Reply::error(format!("there is no node {id} in {scope}")));
    }
    let none = ScopeLayout::default();
    let layout = graph.scope_layout(&scope).unwrap_or(&none);
    let rects: Vec<[f32; 4]> = match only.is_empty() {
        false => only.iter().map(|id| arranged.nodes[id]).collect(),
        true => (arranged.nodes.values().copied())
            .chain(layout.frames.values().map(|f| f.rect))
            .chain(layout.notes.values().map(|n| n.rect))
            .chain(layout.reroutes.values().map(|p| [p[0], p[1], 0.0, 0.0]))
            .collect(),
    };
    if rects.is_empty() {
        return Err(Reply::error(
            "the workflow is empty: there is nothing to see",
        ));
    }
    let margin = if only.is_empty() { MARGIN } else { MARGIN_PART };
    let shows = around(&rects, margin);

    let mut pictures = HashMap::new();
    let mut blank = Vec::new();
    let mut plates = BTreeSet::new();
    for id in arranged.nodes.keys() {
        if let Some((asset, file)) = face_of(&graph, &scope, id) {
            plates.insert(id.to_string());
            match assets::face(c, asset, file).await {
                Err(()) => blank.push(id.to_string()),
                Ok(None) => {}
                Ok(Some(path)) => {
                    let read = tokio::task::spawn_blocking(move || picture_of(&path)).await;
                    if let Ok(Some(picture)) = read {
                        pictures.insert(id.to_string(), picture);
                    }
                }
            }
            continue;
        }
        let Some(path) = cards.drawn(&scope, id).and_then(|d| d.picture.clone()) else {
            continue;
        };
        plates.insert(id.to_string());
        if !assets::sees(c, &path).await {
            blank.push(id.to_string());
            continue;
        }
        if let Ok(Some(picture)) = tokio::task::spawn_blocking(move || picture_of(&path)).await {
            pictures.insert(id.to_string(), picture);
        }
    }
    // Every word of the picture: what no answer tells is not in it either.
    let words = match c.assets.leaves() {
        true => told(c, &graph).await?,
        false => graph.clone(),
    };
    let max_side = a.max_side.unwrap_or(MAX_SIDE).clamp(256, 4_096) as f32;
    let most = if only.is_empty() { 1.0 } else { 1.5 };
    let scale = (max_side / shows[2].max(shows[3])).min(most);
    let size = [shows[2], shows[3]].map(|s| ((s * scale).floor() as u32).max(1));
    let shapes = arranged.nodes.keys();
    let shapes = shapes.map(|id| (id.clone(), cards.card(&graph, &scope, id)));
    let drawing = Drawing {
        graph: &words,
        shapes: shapes.collect(),
        plates,
        scope: &scope,
        cards: &cards,
        places: &arranged.nodes,
        pictures: pictures.keys().cloned().collect(),
        scale,
        svg: String::new(),
    };
    let svg = drawing.draw(shows, size);
    let png = tokio::task::spawn_blocking(move || rasterize(&svg, size, pictures)).await;
    let png = (png.map_err(|e| e.to_string()).and_then(|p| p)).map_err(Reply::error)?;
    let answer = Viewed {
        doc,
        revision,
        scope: scope.to_string(),
        shows,
        size,
        issues: arranged.issues,
        more_issues: arranged.more_issues,
        blank,
    };
    Ok(Reply::json(&answer).image(STANDARD.encode(png), "image/png"))
}

/// The file an Asset node shows, and whose it is.
fn face_of<'a>(
    graph: &'a GraphDoc,
    scope: &Scope,
    id: &NodeId,
) -> Option<(&'a AssetId, &'a BoundFile)> {
    let node = graph.node(scope, id).filter(|n| is_asset_node(&n.ty))?;
    let text = |port: &str| match node.inputs.get(&PortName::new(port))? {
        Input::Const { value } => value.as_str(),
        Input::Link { .. } => None,
    };
    let (_, bound) = entry(&graph.assets, text(NODE_NAME)?)?;
    let mut pictures = (bound.files.iter()).filter(|f| f.kind == FileKind::Picture);
    let first = pictures.clone().next();
    let chosen = text("picture").and_then(|label| pictures.find(|f| f.label == label));
    Some((&bound.id, chosen.or(first)?))
}

/// The workflow without the places of the files of assets in its texts.
async fn told(c: &Call<'_>, graph: &GraphDoc) -> Result<GraphDoc, Reply> {
    let mut all = serde_json::to_value(graph).map_err(|e| Reply::error(e.to_string()))?;
    // Nothing of it is drawn.
    if let Some(all) = all.as_object_mut() {
        all.remove("assets");
    }
    let text = assets::without_places(c.engine, c.assets, &all.to_string()).await;
    serde_json::from_str(&text).map_err(|e| Reply::error(e.to_string()))
}

fn around(rects: &[[f32; 4]], margin: f32) -> [f32; 4] {
    let edge = |of: fn(&[f32; 4]) -> f32, pick: fn(f32, f32) -> f32| {
        rects.iter().map(of).reduce(pick).unwrap_or_default()
    };
    let (x, y) = (edge(|r| r[0], f32::min), edge(|r| r[1], f32::min));
    let (right, low) = (
        edge(|r| r[0] + r[2], f32::max),
        edge(|r| r[1] + r[3], f32::max),
    );
    let twice = 2.0 * margin;
    [x - margin, y - margin, right - x + twice, low - y + twice]
}

/// A file a card shows, small; `None` for what is no still picture.
fn picture_of(path: &std::path::Path) -> Option<usvg::ImageKind> {
    if let Ok(png) = thumbnail(path, PREVIEW) {
        return Some(usvg::ImageKind::PNG(Arc::new(png)));
    }
    if std::fs::metadata(path).ok()?.len() > MAX_PICTURE_BYTES {
        return None;
    }
    let data = std::fs::read(path).ok()?;
    let size = imagesize::blob_size(&data).ok()?;
    if size.width.checked_mul(size.height)? > 64 << 20 {
        return None;
    }
    match imagesize::image_type(&data).ok()? {
        imagesize::ImageType::Jpeg => Some(usvg::ImageKind::JPEG(Arc::new(data))),
        imagesize::ImageType::Webp => Some(usvg::ImageKind::WEBP(Arc::new(data))),
        imagesize::ImageType::Gif => Some(usvg::ImageKind::GIF(Arc::new(data))),
        _ => None,
    }
}

pub(crate) fn rasterize(
    svg: &str,
    size: [u32; 2],
    pictures: HashMap<String, usvg::ImageKind>,
) -> Result<Vec<u8>, String> {
    let mut options = usvg::Options {
        fontdb: FONTS.clone(),
        font_family: tk::FONT_UI.into(),
        ..usvg::Options::default()
    };
    // Only what was let in above; nothing is read from disk or the network.
    options.image_href_resolver = usvg::ImageHrefResolver {
        resolve_data: Box::new(|_, _, _| None),
        resolve_string: Box::new(move |href, _| pictures.get(href).cloned()),
    };
    let tree = usvg::Tree::from_str(svg, &options).map_err(|e| e.to_string())?;
    let mut out = tiny_skia::Pixmap::new(size[0], size[1]).ok_or("the picture is too large")?;
    let fit = tiny_skia::Transform::from_scale(
        size[0] as f32 / tree.size().width(),
        size[1] as f32 / tree.size().height(),
    );
    resvg::render(&tree, fit, &mut out.as_mut());
    out.encode_png().map_err(|e| e.to_string())
}

pub(crate) fn hex(c: Rgba) -> String {
    let of = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("#{:02x}{:02x}{:02x}", of(c.r), of(c.g), of(c.b))
}

pub(crate) fn escaped(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            // Not allowed in XML.
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// `label3`, or a colour of its own.
fn ink(color: Option<&str>) -> Option<Rgba> {
    let color = color?;
    if let Some(n) = color.strip_prefix("label") {
        return n.parse().ok().map(|n| tk::color(ColorRole::Label(n)));
    }
    let n = u32::from_str_radix(color.strip_prefix('#')?, 16).ok()?;
    Some(Rgba::hex(n))
}

/// A text in lines of this many letters, broken at spaces where it can be.
fn wrapped(text: &str, per_line: usize, most: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    'all: for paragraph in text.lines() {
        let mut line = String::new();
        let mut long = 0;
        for word in paragraph.split_inclusive(' ') {
            let mut word: Vec<char> = word.chars().collect();
            while long > 0 && long + word.len() > per_line + 1 || word.len() > per_line + 1 {
                if long > 0 {
                    out.push(std::mem::take(&mut line));
                    long = 0;
                } else {
                    out.push(word.drain(..per_line).collect());
                }
                if out.len() > most {
                    break 'all;
                }
            }
            long += word.len();
            line.extend(word);
        }
        out.push(line);
        if out.len() > most {
            break;
        }
    }
    if out.len() > most {
        out.truncate(most);
        if let Some(last) = out.last_mut() {
            *last = last.trim_end().to_owned() + "…";
        }
    }
    out
}

/// What a field shows of a value; of a file its name.
fn value_text(value: &Value, file: bool) -> String {
    let name = |s: &str| s.rsplit(['/', '\\']).next().unwrap_or(s).to_owned();
    match value {
        Value::Null => String::new(),
        Value::String(s) if file => name(s),
        Value::String(s) => s.clone(),
        // A seed: the number, which a random one changes with each run.
        Value::Object(o) if o.contains_key("mode") && o.contains_key("value") => {
            value_text(&o["value"], file)
        }
        Value::Object(o) => ["name", "path", "file", "asset"]
            .iter()
            .find_map(|k| o.get(*k)?.as_str())
            .map_or_else(|| value.to_string(), name),
        v => v.to_string(),
    }
}

struct Drawing<'a> {
    graph: &'a GraphDoc,
    scope: &'a Scope,
    cards: &'a Cards,
    places: &'a BTreeMap<NodeId, [f32; 4]>,
    shapes: BTreeMap<NodeId, Card>,
    /// The nodes that show a picture on the canvas, and those of them whose picture may be shown.
    plates: BTreeSet<String>,
    pictures: BTreeSet<String>,
    /// Pixels for a graph unit.
    scale: f32,
    svg: String,
}

/// How a text stands.
#[derive(Clone, Copy)]
struct Hand {
    role: TypeRole,
    ink: Rgba,
    end: bool,
}

impl Hand {
    fn new(role: TypeRole, ink: ColorRole) -> Self {
        Self {
            role,
            ink: tk::color(ink),
            end: false,
        }
    }
}

impl Drawing<'_> {
    fn draw(mut self, shows: [f32; 4], size: [u32; 2]) -> String {
        let [x, y, w, h] = shows;
        let _ = write!(
            self.svg,
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" viewBox="{x} {y} {w} {h}">"#,
            size[0], size[1]
        );
        let canvas = tk::color(ColorRole::Canvas);
        self.rect([x, y, w, h], 0.0, canvas, None);
        let none = ScopeLayout::default();
        let layout = self.graph.scope_layout(self.scope).unwrap_or(&none);
        let mut frames: Vec<_> = layout.frames.values().collect();
        // A frame in another one lies on it.
        frames.sort_by(|a, b| (b.rect[2] * b.rect[3]).total_cmp(&(a.rect[2] * a.rect[3])));
        for f in frames {
            let label = ink(Some(f.color.as_str())).unwrap_or_else(|| tk::color(ColorRole::Muted));
            let line = label.with_alpha(tk::canvas::FRAME_BORDER_OPACITY);
            let fill = label.with_alpha(tk::canvas::FRAME_FILL_OPACITY);
            self.rect(f.rect, tk::canvas::NODE_RADIUS, fill, Some(line));
            let mut title = f.title.clone();
            if f.mode != FrameMode::Active {
                let _ = write!(title, " · {}", f.mode.label());
            }
            if f.locked {
                title.push_str(" · Locked");
            }
            let least = tk::canvas::FRAME_TITLE_MIN_PX / self.scale;
            let font = tk::font(TypeRole::UiSmallStrong);
            let hand = Hand {
                role: TypeRole::UiSmallStrong,
                ink: label,
                end: false,
            };
            let pad = tk::space(Space::S);
            let at = [
                f.rect[0] + pad,
                f.rect[1] + tk::size(Size::NodeTitleBand) / 2.0,
            ];
            let room = f.rect[2] - 2.0 * pad;
            self.text_sized(&title, at, room, hand, font.size.max(least));
        }
        for note in layout.notes.values() {
            let tint = ink(Some(note.color.as_str())).unwrap_or(tk::canvas::NODE_FILL);
            let fill = tk::canvas::NODE_FILL.mix(tint, tk::canvas::NOTE_TINT_BODY);
            let radius = tk::canvas::NODE_RADIUS;
            self.rect(note.rect, radius, fill, Some(tk::canvas::NODE_BORDER_INK));
            let pad = tk::space(Space::M);
            let [x, y, w, h] = note.rect;
            let inner = [x + pad, y + pad, w - 2.0 * pad, h - 2.0 * pad];
            self.lines(
                &note.text,
                inner,
                Hand::new(TypeRole::Ui, ColorRole::Foreground),
            );
        }
        let cards = std::mem::take(&mut self.shapes);
        self.wires(layout, &cards);
        for (id, card) in &cards {
            if let Some(node) = self.graph.node(self.scope, id) {
                self.card(id, node, card, layout);
            }
        }
        self.svg.push_str("</svg>");
        self.svg
    }

    fn rect(&mut self, r: [f32; 4], radius: f32, fill: Rgba, line: Option<Rgba>) {
        let _ = write!(
            self.svg,
            r#"<rect x="{}" y="{}" width="{}" height="{}" rx="{radius}" fill="{}" fill-opacity="{}""#,
            r[0],
            r[1],
            r[2].max(0.0),
            r[3].max(0.0),
            hex(fill),
            fill.a
        );
        if let Some(line) = line {
            let width = tk::canvas::NODE_BORDER.max(1.0 / self.scale);
            let _ = write!(
                self.svg,
                r#" stroke="{}" stroke-opacity="{}" stroke-width="{width}""#,
                hex(line),
                line.a
            );
        }
        self.svg.push_str("/>");
    }

    /// One line, its middle at `at`, cut where it would leave `room`.
    fn text(&mut self, text: &str, at: [f32; 2], room: f32, hand: Hand) {
        self.text_sized(text, at, room, hand, tk::font(hand.role).size);
    }

    fn text_sized(&mut self, text: &str, at: [f32; 2], room: f32, hand: Hand, size: f32) {
        if size * self.scale < LEAST_TEXT || text.trim().is_empty() || room <= 0.0 {
            return;
        }
        let font = tk::font(hand.role);
        let advance = match font.family == tk::FONT_MONO {
            true => tk::canvas::MONO_ADVANCE,
            false => tk::canvas::PROSE_ADVANCE,
        };
        let fits = (room / (size * advance)).floor() as usize;
        let mut shown: String = text.chars().take(fits + 1).collect();
        if text.chars().count() > fits {
            shown = text.chars().take(fits.saturating_sub(1)).collect();
            shown.push('…');
        }
        let _ = write!(
            self.svg,
            r#"<text x="{}" y="{}" font-family="{}" font-size="{size}" font-weight="{}" fill="{}"{}>{}</text>"#,
            at[0],
            // From the middle of the line to where the letters stand.
            at[1] + size * 0.36,
            font.family,
            font.weight,
            hex(hand.ink),
            if hand.end {
                r#" text-anchor="end""#
            } else {
                ""
            },
            escaped(&shown)
        );
    }

    /// A text in a box, as many lines as fit.
    fn lines(&mut self, text: &str, [x, y, w, h]: [f32; 4], hand: Hand) {
        let font = tk::font(hand.role);
        if font.size * self.scale < LEAST_TEXT || h < font.line_height {
            return;
        }
        let per_line = (w / (font.size * tk::canvas::PROSE_ADVANCE))
            .floor()
            .max(1.0) as usize;
        let most = (h / font.line_height).floor() as usize;
        for (i, line) in wrapped(text, per_line, most).iter().enumerate() {
            let middle = y + (i as f32 + 0.5) * font.line_height;
            self.text(line, [x, middle], w + font.size * 2.0, hand);
        }
    }

    /// The colour and the shape of a port's socket, by its type as far as the node types tell it.
    fn socket_of(
        &self,
        node: &NodeId,
        port: &PortName,
        out: bool,
    ) -> Option<(SocketRole, SocketShape)> {
        let node = self.graph.node(self.scope, node)?;
        let ty: &TypeExpr = if let NodeTypeRef::Subgraph(id) = &node.ty {
            let inner = self.graph.subgraphs.get(id)?;
            match out {
                true => &inner.outputs.iter().find(|p| p.name == *port)?.ty,
                false => &inner.inputs.iter().find(|p| p.name == *port)?.ty,
            }
        } else {
            let spec = self.cards.specs.get(&node.ty)?;
            match out {
                true => &spec.outputs.iter().find(|p| p.name == *port)?.ty,
                false => {
                    &(spec.inputs.iter())
                        .find(|p| p.name.as_str() == port.base())?
                        .ty
                }
            }
        };
        Some(tk::socket_for_expr(ty))
    }

    /// Where a port's socket is; on the title of a card that does not show the port.
    fn socket(&self, id: &NodeId, card: &Card, port: &PortName, out: bool) -> Option<[f32; 2]> {
        let [x, y, w, _] = *self.places.get(id)?;
        let row = (card.rows.iter()).find(|r| r.out == out && r.port.as_ref() == Some(port));
        let down = row.map_or(tk::size(Size::NodeTitleBand) / 2.0, |r| {
            r.top + r.line / 2.0
        });
        Some([if out { x + w } else { x }, y + down])
    }

    fn wires(&mut self, layout: &ScopeLayout, cards: &BTreeMap<NodeId, Card>) {
        for (to, from) in self.graph.links(self.scope) {
            let end = |id: &NodeId, port, out| self.socket(id, cards.get(id)?, port, out);
            let (Some(a), Some(b)) = (
                end(&from.node, &from.port, true),
                end(&to.node, &to.port, false),
            ) else {
                continue;
            };
            let over = layout.routes.get(&to.to_string());
            let over = over.into_iter().flatten();
            let over: Vec<[f32; 2]> = over
                .filter_map(|r| layout.reroutes.get(r).copied())
                .collect();
            let socket = (self.socket_of(&from.node, &from.port, true))
                .or_else(|| self.socket_of(&to.node, &to.port, false));
            let muted = tk::color(ColorRole::Muted);
            let color = socket.map_or(muted, |(role, _)| tk::socket(role));
            let mut path = format!("M{} {}", a[0], a[1]);
            let mut at = a;
            for next in over.iter().copied().chain([b]) {
                let half = (next[0] - at[0]).abs() * tk::canvas::WIRE_HANDLE_RATIO;
                let handle = half.max(tk::canvas::WIRE_HANDLE_MIN);
                let _ = write!(
                    path,
                    "C{} {} {} {} {} {}",
                    at[0] + handle,
                    at[1],
                    next[0] - handle,
                    next[1],
                    next[0],
                    next[1]
                );
                at = next;
            }
            let width = tk::size(Size::WireWidthEmphasis).max(1.0 / self.scale);
            let ink = hex(color);
            let _ = write!(
                self.svg,
                r#"<path d="{path}" fill="none" stroke="{ink}" stroke-width="{width}"/>"#
            );
            for [x, y] in over {
                let r = tk::size(Size::NodeSocketDot) / 2.0;
                let _ = write!(
                    self.svg,
                    r#"<circle cx="{x}" cy="{y}" r="{r}" fill="{ink}"/>"#
                );
            }
        }
    }

    fn title_of(&self, node: &Node) -> String {
        if let Some(title) = node.title.as_ref().filter(|t| !t.is_empty()) {
            return title.clone();
        }
        match &node.ty {
            NodeTypeRef::Subgraph(id) => {
                (self.graph.subgraphs.get(id)).map_or_else(|| id.to_string(), |s| s.title.clone())
            }
            ty @ NodeTypeRef::Plugin { name, .. } => {
                let spec = self.cards.specs.get(ty);
                let named = node.inputs.get(&PortName::new(NODE_NAME));
                match named {
                    Some(Input::Const { value }) if is_asset_node(ty) => {
                        let name = value.as_str().unwrap_or_default();
                        return format!("@{}", name.trim_start_matches('@'));
                    }
                    _ => {}
                }
                spec.map_or_else(|| format!("{name} (not installed)"), |s| s.title.clone())
            }
        }
    }

    fn card(&mut self, id: &NodeId, node: &Node, card: &Card, layout: &ScopeLayout) {
        let Some(&[x, y, w, h]) = self.places.get(id) else {
            return;
        };
        let own = layout.nodes.get(id);
        let mode = (layout.frame_mode_of(id))
            .and_then(|(_, m)| m.node_mode())
            .unwrap_or(node.mode);
        let (mut title, mut body) = (
            tk::color(tk::canvas::NODE_TITLE_ROLE),
            tk::canvas::NODE_FILL,
        );
        if let Some(c) = ink(own.and_then(|l| l.color.as_ref()).map(|c| c.as_str())) {
            title = title.mix(c, tk::canvas::NODE_TINT_TITLE);
            body = body.mix(c, tk::canvas::NODE_TINT_BODY);
        }
        if mode == NodeMode::Bypass {
            let c = tk::color(ColorRole::Label(tk::canvas::BYPASS_LABEL));
            title = tk::color(tk::canvas::NODE_TITLE_ROLE).mix(c, tk::canvas::BYPASS_TINT);
        }
        let _ = match mode == NodeMode::Muted {
            true => write!(self.svg, r#"<g opacity="{}">"#, tk::DIM_OPACITY),
            false => write!(self.svg, "<g>"),
        };
        let radius = tk::canvas::NODE_RADIUS;
        self.rect(
            [x, y, w, h],
            radius,
            body,
            Some(tk::canvas::NODE_BORDER_INK),
        );
        let band = tk::size(Size::NodeTitleBand).min(h);
        self.rect([x, y, w, band], radius, title, None);
        if h > band {
            self.rect([x, y + band - radius, w, radius], 0.0, title, None);
            let rule = tk::color(tk::canvas::NODE_RULE_ROLE);
            self.rect([x, y + band, w, tk::canvas::NODE_BORDER], 0.0, rule, None);
        }
        let pad = tk::space(Space::M);
        let mut name = self.title_of(node);
        match mode {
            NodeMode::Bypass => name.push_str(" · Bypassed"),
            NodeMode::Muted => name.push_str(" · Muted"),
            NodeMode::Active => {}
        }
        if own.is_some_and(|l| l.locked) {
            name.push_str(" · Locked");
        }
        let hand = Hand::new(tk::canvas::NODE_TITLE_TYPE, ColorRole::Foreground);
        self.text(&name, [x + pad, y + band / 2.0], w - 2.0 * pad, hand);
        for row in &card.rows {
            self.row(id, node, row, [x, y, w, h]);
        }
        let xs = tk::space(Space::Xs);
        if let Some(top) = card.media_top {
            let high = card.media_height.unwrap_or(h - top - 3.0 * xs);
            let room = [x + pad, y + top + xs, w - 2.0 * pad, high];
            let shows = self.plates.contains(id.as_str());
            if shows && room[3] > 2.0 * pad {
                let sunken = tk::color(ColorRole::SurfaceSunken);
                self.rect(room, tk::canvas::NODE_CONTROL_RADIUS, sunken, None);
                if self.pictures.contains(id.as_str()) {
                    let _ = write!(
                        self.svg,
                        r#"<image href="{}" x="{}" y="{}" width="{}" height="{}"/>"#,
                        escaped(id.as_str()),
                        room[0],
                        room[1],
                        room[2],
                        room[3]
                    );
                }
            }
        }
        self.svg.push_str("</g>");
    }

    fn row(&mut self, id: &NodeId, node: &Node, row: &CardRow, [x, y, w, h]: [f32; 4]) {
        // The window drew the card shorter than its rows are here.
        if row.top + row.line > h {
            return;
        }
        let pad = tk::space(Space::M);
        let middle = y + row.top + row.line / 2.0;
        let at = [if row.out { x + w - pad } else { x + pad }, middle];
        let quiet = row.control > 0.0 || row.port.is_none();
        let ink = if quiet {
            ColorRole::Muted
        } else {
            ColorRole::Foreground
        };
        let hand = Hand {
            end: row.out,
            ..Hand::new(tk::canvas::NODE_LABEL_TYPE, ink)
        };
        self.text(&row.label, at, w - 2.0 * pad, hand);
        let Some(port) = &row.port else { return };
        if let Some((role, shape)) = self.socket_of(id, port, row.out) {
            let side = tk::size(Size::NodeSocketDot);
            let (ink, r) = (tk::socket(role), side / 2.0);
            let sx = if row.out { x + w } else { x };
            match shape {
                SocketShape::Square => {
                    self.rect([sx - r, middle - r, side, side], side / 6.0, ink, None);
                }
                _ => {
                    let c = hex(ink);
                    let _ = write!(
                        self.svg,
                        r#"<circle cx="{sx}" cy="{middle}" r="{r}" fill="{c}"/>"#
                    );
                }
            }
        }
        if row.control <= 0.0 {
            return;
        }
        let top = y + row.top + row.line;
        let field = [x + pad, top, w - 2.0 * pad, row.control.min(y + h - top)];
        self.rect(
            field,
            tk::canvas::NODE_CONTROL_RADIUS,
            tk::color(ColorRole::Field),
            None,
        );
        let spec = self.cards.specs.get(&node.ty);
        let spec = spec.and_then(|s| s.inputs.iter().find(|p| p.name.as_str() == port.base()));
        let value = match node.inputs.get(port) {
            Some(Input::Const { value }) => Some(value.clone()),
            _ => spec.and_then(|p| p.default.clone()),
        };
        let ty = spec.and_then(|p| p.ty.concrete());
        let file = matches!(
            ty,
            Some(Type::File(_) | Type::ModelFile(_) | Type::ModelDir(_))
        );
        let value = value.map(|v| value_text(&v, file)).unwrap_or_default();
        let xs = tk::space(Space::Xs);
        let inner = [
            field[0] + 2.0 * xs,
            field[1] + xs,
            field[2] - 4.0 * xs,
            field[3] - 2.0 * xs,
        ];
        if row.control > tk::size(Size::NodeControl) {
            let hand = Hand::new(tk::canvas::NODE_LABEL_TYPE, ColorRole::Foreground);
            self.lines(&value, inner, hand);
        } else {
            let hand = Hand::new(TypeRole::Ui, ColorRole::Foreground);
            let middle = field[1] + field[3] / 2.0;
            self.text(
                &value.replace('\n', " "),
                [inner[0], middle],
                inner[2],
                hand,
            );
        }
        let mut top = top + row.control + xs;
        for name in &row.names {
            let chip = [field[0], top, field[2], tk::canvas::CHIP_HEIGHT];
            let line = tk::color(tk::canvas::CHIP_BORDER);
            let fill = tk::color(ColorRole::SurfaceRaised);
            self.rect(chip, tk::canvas::NODE_CONTROL_RADIUS, fill, Some(line));
            let hand = Hand::new(TypeRole::Ui, tk::canvas::NAME_ROLE);
            let at = [chip[0] + 2.0 * xs, chip[1] + chip[3] / 2.0];
            self.text(&format!("@{name}"), at, chip[2] - 4.0 * xs, hand);
            top += tk::canvas::CHIP_HEIGHT + xs;
        }
    }
}
