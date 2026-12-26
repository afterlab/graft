//! What a drawing refers to, walked before usvg reads it. usvg and resvg follow a reference (pattern, mask, clip path,
//! filter, marker, `use`) by calling themselves, once for every use, and cut only the shortest loops: some hundred links in a
//! row overflow a thread's stack, and thirty that each name the next one twice never end. The walk here goes where usvg
//! would go, with a list instead of the stack, and refuses a drawing that goes too deep or comes to too much.

use resvg::usvg::roxmltree::{Document, Node};
use std::{collections::HashMap, rc::Rc};

/// Most elements inside one another, counted through the references. A drawing's own nesting is at most
/// [`super::MAX_DEPTH`] of them; [`super::STACK`] holds this many.
pub(super) const MAX_CHAIN: u32 = 512;
/// Most elements a drawing comes to with every reference drawn out (usvg stops `use` copies at as many).
pub(super) const MAX_PARTS: u64 = 1_000_000;
/// Most references followed in one drawing: usvg compares each clip path, mask, filter and gradient it makes with all others.
pub(super) const MAX_LINKS: u64 = 200_000;
/// Most steps of one filter.
pub(super) const MAX_STEPS: usize = 1_000;
/// Most `href`s from one gradient, pattern or filter to the next.
const MAX_HREFS: usize = 128;
/// Most tries to match a rule of a style sheet with an element.
const MAX_MATCHES: usize = 50_000_000;
/// Most rules of a style sheet times its bytes: its parser goes over the rest of the text for every rule.
const MAX_SHEET: usize = 4_000_000_000;
/// Most work to set text: the bytes of each text element, squared, and as many again for each of 10,000 bytes. usvg takes
/// about 4 s for this much.
const MAX_TEXT: u64 = 10_000_000_000;

const SVG_NS: &str = "http://www.w3.org/2000/svg";
const XLINK_NS: &str = "http://www.w3.org/1999/xlink";
const XML_NS: &str = "http://www.w3.org/XML/1998/namespace";

/// The properties that name another element; the first [`INHERITED`] pass from an element to those inside it.
const PROPS: [&str; 8] = [
    "fill",
    "stroke",
    "marker-start",
    "marker-mid",
    "marker-end",
    "clip-path",
    "mask",
    "filter",
];
const INHERITED: usize = 5;
const MID: usize = 3;
const CLIP: usize = 5;
const MASK: usize = 6;
const FILTER: usize = 7;

/// The elements usvg knows; any other is left out with all that is in it.
const KNOWN: [&str; 53] = [
    "a",
    "circle",
    "clipPath",
    "defs",
    "ellipse",
    "feBlend",
    "feColorMatrix",
    "feComponentTransfer",
    "feComposite",
    "feConvolveMatrix",
    "feDiffuseLighting",
    "feDisplacementMap",
    "feDistantLight",
    "feDropShadow",
    "feFlood",
    "feFuncA",
    "feFuncB",
    "feFuncG",
    "feFuncR",
    "feGaussianBlur",
    "feImage",
    "feMerge",
    "feMergeNode",
    "feMorphology",
    "feOffset",
    "fePointLight",
    "feSpecularLighting",
    "feSpotLight",
    "feTile",
    "feTurbulence",
    "filter",
    "g",
    "image",
    "line",
    "linearGradient",
    "marker",
    "mask",
    "path",
    "pattern",
    "polygon",
    "polyline",
    "radialGradient",
    "rect",
    "stop",
    "style",
    "svg",
    "switch",
    "symbol",
    "text",
    "textPath",
    "tref",
    "tspan",
    "use",
];

fn is_shape(tag: &str) -> bool {
    matches!(
        tag,
        "path" | "rect" | "circle" | "ellipse" | "line" | "polyline" | "polygon"
    )
}

/// Whether an element is drawn where it stands (in a clip path only shapes, text and `use` are).
fn is_drawn(tag: &str, clip: bool) -> bool {
    is_shape(tag)
        || matches!(tag, "image" | "text" | "use")
        || !clip && matches!(tag, "g" | "a" | "switch" | "svg")
}

type Own<'a> = [Option<&'a str>; PROPS.len()];
/// The inherited properties that hold at an element.
type Look<'a> = [Option<&'a str>; INHERITED];

/// The markers being drawn, innermost first: usvg does not draw one inside itself.
struct Marks {
    marker: usize,
    outer: Option<Rc<Marks>>,
}

/// An element to go into.
struct Visit<'a> {
    at: usize,
    depth: u32,
    /// How often it is drawn from here.
    times: u64,
    look: Rc<Look<'a>>,
    marks: Option<Rc<Marks>>,
    clip: bool,
}

struct Walk<'a> {
    nodes: Vec<Node<'a, 'a>>,
    tags: Vec<&'a str>,
    /// Index of an element by its place in the document.
    index: HashMap<usize, usize>,
    own: Vec<Own<'a>>,
    /// The element an id names: for `use` the first with it, for everything else the last usvg keeps.
    first: HashMap<&'a str, usize>,
    last: HashMap<&'a str, usize>,
    looks: HashMap<usize, Rc<Look<'a>>>,
    open: Vec<Visit<'a>>,
    parts: u64,
    links: u64,
    text: u64,
}

/// Refuse a drawing whose references go too deep, in a loop, or come to too much.
pub(super) fn check<'a>(doc: &'a Document<'a>) -> Result<(), String> {
    let mut walk = Walk::new(doc)?;
    let root = walk.index[&doc.root_element().id().get_usize()];
    walk.open(Visit {
        at: root,
        depth: 0,
        times: 1,
        look: Rc::default(),
        marks: None,
        clip: false,
    })?;
    while let Some(visit) = walk.open.pop() {
        walk.enter(visit)?;
    }
    Ok(())
}

impl<'a> Walk<'a> {
    fn new(doc: &'a Document<'a>) -> Result<Self, String> {
        let nodes: Vec<Node> = doc.descendants().filter(Node::is_element).collect();
        let index: HashMap<usize, usize> = (nodes.iter().enumerate())
            .map(|(i, n)| (n.id().get_usize(), i))
            .collect();
        let tags: Vec<&str> = (nodes.iter())
            .map(|n| match n.tag_name().namespace() {
                None | Some(SVG_NS) => n.tag_name().name(),
                _ => "",
            })
            .collect();
        let mut walk = Walk {
            own: Vec::with_capacity(nodes.len()),
            first: HashMap::new(),
            last: HashMap::new(),
            looks: HashMap::new(),
            open: Vec::new(),
            parts: 0,
            links: 0,
            text: 0,
            nodes,
            tags,
            index,
        };
        let sheet = sheet(doc)?;
        // An element is kept when usvg knows it and all it is in; `use` and text take nothing but text.
        let mut kept: Vec<bool> = Vec::with_capacity(walk.nodes.len());
        for i in 0..walk.nodes.len() {
            let (node, tag) = (walk.nodes[i], walk.tags[i]);
            let parent = walk.parent(i);
            let inside = parent.is_none_or(|p| {
                kept[p]
                    && match walk.tags[p] {
                        "use" | "tref" | "style" => false,
                        "text" | "tspan" | "textPath" => {
                            matches!(tag, "tspan" | "tref" | "textPath" | "a")
                        }
                        _ => true,
                    }
            });
            kept.push(inside && KNOWN.contains(&tag));
            let mut own = own(node, &sheet);
            for (k, value) in own.iter_mut().enumerate() {
                if *value == Some("inherit") {
                    *value = parent
                        .filter(|_| k >= INHERITED)
                        .and_then(|p| walk.own[p][k]);
                }
            }
            walk.own.push(own);
            if let Some(id) = node.attribute("id") {
                walk.first.entry(id).or_insert(i);
            }
            let id = node.attributes().find(|a| {
                a.name() == "id" && matches!(a.namespace(), None | Some(SVG_NS | XLINK_NS | XML_NS))
            });
            if let Some(id) = id
                && kept[i]
            {
                walk.last.insert(id.value(), i);
            }
        }
        // usvg cuts what an element says of a pattern, clip path or mask it is itself in.
        for i in 0..walk.nodes.len() {
            for (k, tag) in [
                (0, "pattern"),
                (1, "pattern"),
                (CLIP, "clipPath"),
                (MASK, "mask"),
            ] {
                if walk
                    .named(walk.own[i][k], &[tag])
                    .is_some_and(|to| walk.is_in(i, to))
                {
                    walk.own[i][k] = Some("none");
                }
            }
        }
        Ok(walk)
    }

    fn parent(&self, i: usize) -> Option<usize> {
        let parent = self.nodes[i].parent_element()?;
        self.index.get(&parent.id().get_usize()).copied()
    }

    /// Whether element `i` is `outer` or inside it.
    fn is_in(&self, i: usize, outer: usize) -> bool {
        self.nodes[i].ancestors().any(|n| n == self.nodes[outer])
    }

    fn children(&self, i: usize) -> Vec<usize> {
        let children = self.nodes[i].children().filter(Node::is_element);
        children.map(|n| self.index[&n.id().get_usize()]).collect()
    }

    /// The element of one of `tags` that a value names.
    fn named(&self, value: Option<&str>, tags: &[&str]) -> Option<usize> {
        let to = *self.last.get(urls(value?).next()?)?;
        tags.contains(&self.tags[to]).then_some(to)
    }

    /// The id an element's `href` names inside the file.
    fn href(&self, i: usize) -> Option<&'a str> {
        let of = |ns: Option<&str>| {
            let mut attributes = self.nodes[i].attributes();
            attributes.find(|a| a.name() == "href" && a.namespace() == ns)
        };
        let href = of(None).or_else(|| of(Some(XLINK_NS)))?;
        href.value().trim().strip_prefix('#').map(str::trim)
    }

    /// The element whose content a gradient, pattern or filter has: itself, or the first with any that its
    /// `href`s lead to. usvg follows them in a loop that ends only where it began.
    fn content(&self, from: usize) -> Result<Option<usize>, String> {
        let (mut at, mut found) = (from, None);
        for _ in 0..MAX_HREFS {
            if found.is_none() && self.nodes[at].children().any(|n| n.is_element()) {
                found = Some(at);
            }
            match self.href(at).and_then(|id| self.last.get(id)) {
                Some(&next) if next != at && next != from => at = next,
                _ => return Ok(found),
            }
        }
        Err(too_deep())
    }

    /// What holds at an element that is drawn by its name, from the elements it stands in.
    fn look(&mut self, i: usize) -> Rc<Look<'a>> {
        if let Some(look) = self.looks.get(&i) {
            return look.clone();
        }
        let mut look = Look::default();
        for node in self.nodes[i].ancestors().filter(Node::is_element) {
            let own = &self.own[self.index[&node.id().get_usize()]];
            for (value, own) in look.iter_mut().zip(own) {
                *value = value.or(*own);
            }
        }
        let look = Rc::new(look);
        self.looks.insert(i, look.clone());
        look
    }

    fn open(&mut self, visit: Visit<'a>) -> Result<(), String> {
        if visit.depth > MAX_CHAIN {
            return Err(too_deep());
        }
        self.parts = self.parts.saturating_add(visit.times);
        if self.parts > MAX_PARTS {
            return Err(too_many());
        }
        self.open.push(visit);
        Ok(())
    }

    /// Go from `visit` to an element it names, drawn `times` as often.
    fn follow(&mut self, visit: &Visit<'a>, to: usize, times: u64) -> Result<(), String> {
        let times = visit.times.saturating_mul(times);
        self.links = self.links.saturating_add(times);
        if self.links > MAX_LINKS {
            return Err(too_many());
        }
        let marker = self.tags[to] == "marker";
        let marks = match marker {
            true => Some(Rc::new(Marks {
                marker: to,
                outer: visit.marks.clone(),
            })),
            false => visit.marks.clone(),
        };
        let look = self.look(to);
        self.open(Visit {
            at: to,
            depth: visit.depth + 1,
            times,
            look,
            marks,
            clip: visit.clip || self.tags[to] == "clipPath",
        })
    }

    fn enter(&mut self, mut visit: Visit<'a>) -> Result<(), String> {
        let (at, tag) = (visit.at, self.tags[visit.at]);
        let own = self.own[at];
        if own[..INHERITED].iter().any(Option::is_some) {
            let look = Rc::make_mut(&mut visit.look);
            for (value, own) in look.iter_mut().zip(own) {
                *value = own.or(*value);
            }
        }
        if let Some(to) = self.named(own[CLIP], &["clipPath"]) {
            self.follow(&visit, to, 1)?;
        }
        if !visit.clip {
            if let Some(to) = self.named(own[MASK], &["mask"]) {
                self.follow(&visit, to, 1)?;
            }
            for id in own[FILTER].into_iter().flat_map(urls) {
                if let Some(&to) = self.last.get(id)
                    && self.tags[to] == "filter"
                {
                    self.follow(&visit, to, 1)?;
                }
            }
            self.paints(&visit, tag)?;
        }
        if tag == "text" {
            self.set(&visit)?;
        }
        let mut inside = at;
        match tag {
            "use" => {
                let to = self.href(at).and_then(|id| self.first.get(id)).copied();
                if let Some(to) = to
                    && !self.is_in(at, to)
                    && (is_drawn(self.tags[to], visit.clip)
                        || !visit.clip && self.tags[to] == "symbol")
                {
                    // What a `use` copies takes its look from the `use`.
                    let copy = Visit {
                        at: to,
                        depth: visit.depth + 1,
                        look: visit.look.clone(),
                        marks: visit.marks.clone(),
                        ..visit
                    };
                    self.open(copy)?;
                }
                return Ok(());
            }
            "pattern" | "filter" | "linearGradient" | "radialGradient" => {
                let Some(content) = self.content(at)? else {
                    return Ok(());
                };
                if content != at {
                    visit.look = self.look(content);
                }
                inside = content;
            }
            _ => {}
        }
        let children = self.children(inside);
        if tag == "filter" && children.len() > MAX_STEPS {
            return Err(format!("a filter in it has more than {MAX_STEPS} steps"));
        }
        for child in children {
            let is = self.tags[child];
            if is == "feImage" {
                let to = self.href(child).and_then(|id| self.last.get(id)).copied();
                if let Some(to) = to
                    && is_drawn(self.tags[to], false)
                {
                    self.follow(&visit, to, 1)?;
                }
            } else if is_drawn(is, visit.clip)
                || matches!(tag, "text" | "tspan" | "textPath")
                    && matches!(is, "tspan" | "textPath")
            {
                self.open(Visit {
                    at: child,
                    depth: visit.depth + 1,
                    look: visit.look.clone(),
                    marks: visit.marks.clone(),
                    ..visit
                })?;
            }
        }
        Ok(())
    }

    /// Count the text of a text element.
    fn set(&mut self, visit: &Visit<'a>) -> Result<(), String> {
        let long = |n: Node| -> usize {
            let texts = n.descendants().filter(Node::is_text);
            texts.map(|t| t.text().map_or(0, str::len)).sum()
        };
        let node = self.nodes[visit.at];
        let mut length = long(node);
        for tref in node.descendants().filter(|n| n.tag_name().name() == "tref") {
            // It takes the text of what it names, for which usvg goes over the whole file.
            let i = self.index[&tref.id().get_usize()];
            let to = self.href(i).and_then(|id| self.first.get(id));
            length = length.saturating_add(to.map_or(0, |&to| long(self.nodes[to])));
            self.text = self.text.saturating_add(self.nodes.len() as u64 * 50);
        }
        let length = length as u64;
        let work = length.saturating_mul(length.saturating_add(10_000));
        self.text = self.text.saturating_add(work.saturating_mul(visit.times));
        if self.text > MAX_TEXT {
            return Err("it has too much text".to_owned());
        }
        Ok(())
    }

    /// Follow what an element is painted and marked with.
    fn paints(&mut self, visit: &Visit<'a>, tag: &str) -> Result<(), String> {
        let shape = is_shape(tag);
        if !shape && !matches!(tag, "text" | "tspan" | "textPath" | "use") {
            return Ok(());
        }
        for value in &visit.look[..2] {
            let to = self.named(*value, &["pattern", "linearGradient", "radialGradient"]);
            if let Some(to) = to {
                self.follow(visit, to, 1)?;
            }
        }
        if !shape {
            return Ok(());
        }
        for k in 2..INHERITED {
            let Some(to) = self.named(visit.look[k], &["marker"]) else {
                continue;
            };
            let mut marks = visit.marks.as_deref();
            while marks.is_some_and(|m| m.marker != to) {
                marks = marks.and_then(|m| m.outer.as_deref());
            }
            if marks.is_none() {
                let times = if k == MID {
                    corners(&self.nodes[visit.at])
                } else {
                    1
                };
                self.follow(visit, to, times)?;
            }
        }
        Ok(())
    }
}

fn too_deep() -> String {
    format!(
        "its patterns, masks, clip paths, filters, markers or uses refer to one another more than {MAX_CHAIN} deep, or in a loop"
    )
}

fn too_many() -> String {
    "its patterns, masks, clip paths, filters, markers or uses refer to one another so often that the drawing is too large"
        .to_owned()
}

/// The ids in the `url(#id)`s of a value.
fn urls(value: &str) -> impl Iterator<Item = &str> {
    value.split("url(").skip(1).filter_map(|rest| {
        let inside = rest.split(')').next()?;
        let inside =
            inside.trim_matches(|c: char| c.is_ascii_whitespace() || c == '"' || c == '\'');
        inside.strip_prefix('#').map(str::trim)
    })
}

/// How many corners a shape has at most, each of which can get a marker.
fn corners(shape: &Node) -> u64 {
    let (text, path) = match (shape.attribute("d"), shape.attribute("points")) {
        (Some(d), _) => (d, true),
        (None, Some(points)) => (points, false),
        (None, None) => return 8,
    };
    // Numbers since the last command, and how many of them make one corner.
    let (mut corners, mut numbers, mut per) = (1u64, 0u64, 2u64);
    let (mut in_number, mut point, mut exponent) = (false, false, false);
    for c in text.bytes() {
        let starts = match c {
            b'0'..=b'9' => !in_number,
            b'.' => !in_number || point,
            b'+' | b'-' => !exponent,
            _ => false,
        };
        numbers += u64::from(starts);
        match c {
            b'0'..=b'9' | b'.' | b'+' | b'-' => {
                point = c == b'.' || point && !starts;
                in_number = true;
            }
            b'e' | b'E' => {}
            _ => {
                (in_number, point) = (false, false);
                if path && c.is_ascii_alphabetic() {
                    corners += numbers.div_ceil(per) + 1;
                    numbers = 0;
                    per = match c.to_ascii_lowercase() {
                        b'h' | b'v' => 1,
                        b'c' => 6,
                        b's' | b'q' => 4,
                        // One arc is drawn as up to four curves.
                        b'a' => 1,
                        _ => 2,
                    };
                }
            }
        }
        exponent = matches!(c, b'e' | b'E') && in_number;
    }
    corners + numbers.div_ceil(per)
}

/// The style sheets of the file, as usvg reads them.
fn sheet<'a>(doc: &'a Document<'a>) -> Result<simplecss::StyleSheet<'a>, String> {
    let too_many = || Err("its style sheet has too many rules".to_owned());
    let elements = doc.descendants().filter(Node::is_element).count();
    let (mut sheet, mut size) = (simplecss::StyleSheet::new(), 0usize);
    for node in doc.descendants().filter(|n| n.has_tag_name("style")) {
        if matches!(node.attribute("type"), None | Some("text/css"))
            && let Some(text) = node.text()
        {
            let rules = text.bytes().filter(|b| matches!(b, b'{' | b',')).count();
            size = size.saturating_add(rules.saturating_mul(text.len()));
            if size > MAX_SHEET {
                return too_many();
            }
            sheet.parse_more(text);
        }
    }
    if sheet.rules.len().saturating_mul(elements) > MAX_MATCHES {
        return too_many();
    }
    let names = |r: &simplecss::Rule| {
        r.declarations
            .iter()
            .any(|d| slots(d.name).next().is_some())
    };
    sheet.rules.retain(names);
    Ok(sheet)
}

/// The places in [`PROPS`] a declaration sets.
fn slots(name: &str) -> impl Iterator<Item = usize> {
    let places = PROPS.iter().enumerate();
    places.filter_map(move |(k, p)| {
        (*p == name || name == "marker" && p.starts_with("marker")).then_some(k)
    })
}

/// What an element says itself, in the order of precedence usvg has: attributes, style sheets, `style`, and what
/// is important before the rest.
fn own<'a>(node: Node<'a, 'a>, sheet: &simplecss::StyleSheet<'a>) -> Own<'a> {
    let mut own: [Option<(&str, bool)>; PROPS.len()] = Default::default();
    for a in node.attributes() {
        if matches!(a.namespace(), None | Some(SVG_NS | XLINK_NS | XML_NS))
            && let Some(k) = PROPS.iter().position(|p| *p == a.name())
        {
            own[k] = Some((a.value(), false));
        }
    }
    let mut set = |d: &simplecss::Declaration<'a>| {
        for k in slots(d.name) {
            if !own[k].is_some_and(|(_, important)| important) {
                own[k] = Some((d.value, d.important));
            }
        }
    };
    for rule in &sheet.rules {
        if rule.selector.matches(&Element(node)) {
            rule.declarations.iter().for_each(&mut set);
        }
    }
    if let Some(style) = node.attribute("style") {
        simplecss::DeclarationTokenizer::from(style).for_each(|d| set(&d));
    }
    own.map(|v| v.map(|(value, _)| value))
}

struct Element<'a>(Node<'a, 'a>);

impl simplecss::Element for Element<'_> {
    fn parent_element(&self) -> Option<Self> {
        self.0.parent_element().map(Element)
    }

    fn prev_sibling_element(&self) -> Option<Self> {
        self.0.prev_sibling_element().map(Element)
    }

    fn has_local_name(&self, name: &str) -> bool {
        self.0.tag_name().name() == name
    }

    fn attribute_matches(&self, name: &str, operator: simplecss::AttributeOperator) -> bool {
        self.0.attribute(name).is_some_and(|v| operator.matches(v))
    }

    fn pseudo_class_matches(&self, class: simplecss::PseudoClass) -> bool {
        matches!(class, simplecss::PseudoClass::FirstChild) && self.prev_sibling_element().is_none()
    }
}
