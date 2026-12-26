//! SVG files made safe to open and drawn with resvg: the SVG viewer and the SVG to PNG node share this.
//! Nothing is run and nothing outside the file is read: `resvg` runs no script, and the image resolver
//! takes only raster data inside the file. A file is refused when it is too large, too deep or has too
//! many elements, counted through what it refers to ([`links`]), and it is drawn only when that takes a bounded
//! time and memory ([`work`]). Both the parser and the renderer call themselves for every element inside another, so
//! they run on a stack of their own, whatever thread asks.

mod links;
mod work;

use resvg::{tiny_skia, usvg};
use std::{
    path::Path,
    sync::{Arc, LazyLock},
};

/// Largest file read.
pub const MAX_BYTES: u64 = 16 * 1024 * 1024;
/// Most elements a file may have.
pub const MAX_ELEMENTS: usize = 100_000;
/// Deepest nesting of elements (the parser recurses over them).
pub const MAX_DEPTH: usize = 128;
/// Longest side of a PNG written from a file.
pub const MAX_SIDE: u32 = 16_384;
/// Most pixels of a PNG written from a file, and of a picture embedded in one.
pub const MAX_PIXELS: u64 = 64 * 1024 * 1024;
/// Most seconds of work a thumbnail, a picture for the viewer and a PNG may take. The work is added up before anything
/// is drawn ([`work`]), for an ordinary desktop core: a blur over a whole picture of 8 megapixels counts 0.4 s.
pub const THUMB_SECONDS: f64 = 2.0;
pub const VIEW_SECONDS: f64 = 20.0;
pub const PNG_SECONDS: f64 = 120.0;
/// The stack files are read and drawn on: twenty times what the deepest drawing allowed takes (1.5 MB in a dev build).
const STACK: usize = 32 * 1024 * 1024;

/// The system's fonts, read once, for the text in a drawing.
static FONTS: LazyLock<Arc<usvg::fontdb::Database>> = LazyLock::new(|| {
    let mut db = usvg::fontdb::Database::new();
    db.load_system_fonts();
    set_generic_families(&mut db);
    Arc::new(db)
});

/// `fontdb` names fonts for serif, sans-serif and the rest that many systems lack, and text in them is then not
/// drawn at all: point each at one that is installed. A family the drawing names that is not installed falls back
/// to serif.
fn set_generic_families(db: &mut usvg::fontdb::Database) {
    let installed = |db: &usvg::fontdb::Database, names: &[&str]| -> Option<String> {
        let has = |name: &str| {
            db.faces()
                .any(|f| f.families.iter().any(|(family, _)| family == name))
        };
        names
            .iter()
            .find(|n| has(n))
            .map(|n| (*n).to_owned())
            .or_else(|| {
                db.faces()
                    .find_map(|f| f.families.first().map(|(family, _)| family.clone()))
            })
    };
    if let Some(name) = installed(
        db,
        &[
            "Times New Roman",
            "Liberation Serif",
            "DejaVu Serif",
            "Noto Serif",
            "Times",
        ],
    ) {
        db.set_serif_family(name);
    }
    let sans = installed(
        db,
        &[
            "Arial",
            "Liberation Sans",
            "DejaVu Sans",
            "Noto Sans",
            "Helvetica",
        ],
    );
    if let Some(name) = &sans {
        db.set_sans_serif_family(name.clone());
        db.set_cursive_family(name.clone());
        db.set_fantasy_family(name.clone());
    }
    if let Some(name) = installed(
        db,
        &[
            "Courier New",
            "Liberation Mono",
            "DejaVu Sans Mono",
            "Noto Sans Mono",
            "Menlo",
        ],
    ) {
        db.set_monospace_family(name);
    }
}

/// A parsed SVG file.
pub struct Svg {
    tree: usvg::Tree,
    /// The size the file states (or its view box), in pixels.
    pub width: f32,
    pub height: f32,
    /// The number of XML elements.
    pub elements: usize,
    /// Length of the file.
    pub bytes: u64,
    /// The text of the file.
    pub source: Arc<str>,
    /// Pictures and files the drawing names outside itself; they are not loaded.
    pub external: Vec<String>,
    /// Whether it carries scripts (never run).
    pub scripts: bool,
}

impl Svg {
    pub fn load(path: &Path) -> Result<Self, String> {
        let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
        if meta.len() > MAX_BYTES {
            return Err(too_large());
        }
        Self::parse(std::fs::read(path).map_err(|e| e.to_string())?)
    }

    pub fn parse(data: Vec<u8>) -> Result<Self, String> {
        on_own_stack(|| Self::read(data))
    }

    fn read(data: Vec<u8>) -> Result<Self, String> {
        let bytes = data.len() as u64;
        if bytes > MAX_BYTES {
            return Err(too_large());
        }
        if data.starts_with(&[0x1f, 0x8b]) {
            return Err("this is a compressed SVG (svgz), which Graft does not open".to_owned());
        }
        let source =
            String::from_utf8(data).map_err(|_| "the file is not UTF-8 text".to_owned())?;
        let options = usvg::roxmltree::ParsingOptions {
            allow_dtd: true,
            nodes_limit: (MAX_ELEMENTS * 4) as u32,
            ..Default::default()
        };
        let text = source.strip_prefix('\u{feff}').unwrap_or(&source);
        let doc = usvg::roxmltree::Document::parse_with_options(text, options)
            .map_err(|e| format!("the file is not valid XML: {e}"))?;
        let (mut elements, mut external, mut scripts) = (0usize, Vec::new(), false);
        for node in doc.descendants().filter(|n| n.is_element()) {
            elements += 1;
            if elements > MAX_ELEMENTS {
                return Err(format!("the file has more than {MAX_ELEMENTS} elements"));
            }
            if node.ancestors().take(MAX_DEPTH + 2).count() > MAX_DEPTH + 1 {
                return Err(format!(
                    "the file nests elements more than {MAX_DEPTH} deep"
                ));
            }
            let name = node.tag_name().name();
            scripts |= name == "script";
            if matches!(name, "image" | "feImage" | "use") {
                for a in node.attributes().filter(|a| a.name() == "href") {
                    let href = a.value().trim();
                    if !href.is_empty() && !href.starts_with('#') && !href.starts_with("data:") {
                        external.push(href.chars().take(200).collect());
                    }
                }
            }
        }
        if doc.root_element().tag_name().name() != "svg" {
            return Err("the file is not an SVG: its first element is not <svg>".to_owned());
        }
        links::check(&doc)?;
        let tree = usvg::Tree::from_xmltree(&doc, &parse_options()).map_err(|e| match e {
            usvg::Error::InvalidSize => "the drawing has no size".to_owned(),
            usvg::Error::ElementsLimitReached
            | usvg::Error::ParsingFailed(usvg::roxmltree::Error::NodesLimitReached) => {
                "the drawing has too many elements".to_owned()
            }
            e => format!("the file cannot be read as SVG: {e}"),
        })?;
        let size = tree.size();
        Ok(Self {
            width: size.width(),
            height: size.height(),
            tree,
            elements,
            bytes,
            source: source.into(),
            external,
            scripts,
        })
    }

    /// What the viewer says about the file beside its drawing, if anything.
    pub fn notes(&self) -> Option<String> {
        let mut notes = Vec::new();
        match self.external.len() {
            0 => {}
            1 => notes.push(format!(
                "It names a file outside it ({}), which is not loaded",
                self.external[0]
            )),
            n => notes.push(format!(
                "It names {n} files outside it, which are not loaded"
            )),
        }
        if self.scripts {
            notes.push("Its scripts are not run".to_owned());
        }
        (!notes.is_empty()).then(|| notes.join(". "))
    }

    /// Draw onto a transparent picture of `size`: a point (x, y) of the drawing lands at
    /// `(x * scale + offset.0, y * scale + offset.1)`. Refused when it would take more than `seconds`.
    pub fn render(
        &self,
        size: (u32, u32),
        scale: f32,
        offset: (f32, f32),
        seconds: f64,
    ) -> Result<tiny_skia::Pixmap, String> {
        let transform = tiny_skia::Transform::from_row(scale, 0.0, 0.0, scale, offset.0, offset.1);
        on_own_stack(|| {
            work::fits(self.tree.root(), transform, size, seconds).map_err(|_| {
                format!(
                    "drawing it at {} \u{d7} {} takes too much work (blurs, filters, masks or patterns over one another)",
                    size.0, size.1
                )
            })?;
            let mut pixmap =
                tiny_skia::Pixmap::new(size.0, size.1).ok_or("the picture is too large")?;
            resvg::render(&self.tree, transform, &mut pixmap.as_mut());
            Ok(pixmap)
        })
    }

    /// The pixel size of a picture of the drawing: `width` and `height` as asked, a zero one following
    /// from the other and the drawing's shape, both zero the drawing's own size.
    pub fn raster_size(&self, width: u32, height: u32) -> Result<(u32, u32), String> {
        let side = |v: f32| v.round().max(1.0).min(u32::MAX as f32) as u32;
        let (w, h) = match (width, height) {
            (0, 0) => (side(self.width), side(self.height)),
            (w, 0) => (w, side(w as f32 * self.height / self.width)),
            (0, h) => (side(h as f32 * self.width / self.height), h),
            (w, h) => (w, h),
        };
        if w > MAX_SIDE || h > MAX_SIDE || u64::from(w) * u64::from(h) > MAX_PIXELS {
            return Err(format!(
                "a {w} \u{d7} {h} picture is too large: ask for a smaller width or height"
            ));
        }
        Ok((w, h))
    }

    /// The drawing as PNG: fitted and centred in the size asked (see [`Svg::raster_size`]), over
    /// `background` or on transparency.
    pub fn to_png(
        &self,
        width: u32,
        height: u32,
        background: Option<[u8; 4]>,
    ) -> Result<(Vec<u8>, u32, u32), String> {
        let (w, h) = self.raster_size(width, height)?;
        let scale = (w as f32 / self.width).min(h as f32 / self.height);
        let offset = (
            (w as f32 - self.width * scale) / 2.0,
            (h as f32 - self.height * scale) / 2.0,
        );
        let mut drawn = self.render((w, h), scale, offset, PNG_SECONDS)?;
        if let Some([r, g, b, a]) = background {
            let mut under = tiny_skia::Pixmap::new(w, h).ok_or("the picture is too large")?;
            under.fill(tiny_skia::Color::from_rgba8(r, g, b, a));
            under.draw_pixmap(
                0,
                0,
                drawn.as_ref(),
                &tiny_skia::PixmapPaint::default(),
                tiny_skia::Transform::identity(),
                None,
            );
            drawn = under;
        }
        let png = drawn.encode_png().map_err(|e| e.to_string())?;
        Ok((png, w, h))
    }
}

/// Run `job` on a thread with [`STACK`] and wait for it.
fn on_own_stack<T: Send>(job: impl FnOnce() -> Result<T, String> + Send) -> Result<T, String> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("graft-svg".to_owned())
            .stack_size(STACK)
            .spawn_scoped(scope, job)
            .map_err(|e| format!("no thread to draw on: {e}"))?
            .join()
            .unwrap_or_else(|_| Err("the drawing is damaged".to_owned()))
    })
}

fn too_large() -> String {
    format!("the file is larger than {} MB", MAX_BYTES / (1024 * 1024))
}

/// `#RGB`, `#RRGGBB` or `#RRGGBBAA`; empty, `none` and `transparent` mean no colour.
pub fn parse_color(text: &str) -> Result<Option<[u8; 4]>, String> {
    let t = text.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("transparent") {
        return Ok(None);
    }
    let bad = || format!("{t:?} is not a colour: write #RRGGBB or #RRGGBBAA, or leave it empty");
    let hex = t.strip_prefix('#').unwrap_or(t);
    if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(bad());
    }
    let hex = match hex.len() {
        3 => hex.chars().flat_map(|c| [c, c]).collect(),
        6 | 8 => hex.to_owned(),
        _ => return Err(bad()),
    };
    let mut out = [255u8; 4];
    for (i, v) in out.iter_mut().enumerate().take(hex.len() / 2) {
        *v = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).map_err(|_| bad())?;
    }
    Ok(Some(out))
}

/// Raster pictures inside the file only: nothing is read from disk or the network, and a nested SVG
/// (which would escape the limits above) is not drawn.
fn parse_options() -> usvg::Options<'static> {
    let mut options = usvg::Options {
        fontdb: FONTS.clone(),
        ..usvg::Options::default()
    };
    options.image_href_resolver = usvg::ImageHrefResolver {
        resolve_data: Box::new(|mime, data, _| {
            let size = imagesize::blob_size(&data).ok()?;
            if size.width as u64 * size.height as u64 > MAX_PIXELS {
                return None;
            }
            match mime {
                "image/png" => Some(usvg::ImageKind::PNG(data)),
                "image/jpg" | "image/jpeg" => Some(usvg::ImageKind::JPEG(data)),
                "image/gif" => Some(usvg::ImageKind::GIF(data)),
                "image/webp" => Some(usvg::ImageKind::WEBP(data)),
                "text/plain" => match imagesize::image_type(&data).ok()? {
                    imagesize::ImageType::Png => Some(usvg::ImageKind::PNG(data)),
                    imagesize::ImageType::Jpeg => Some(usvg::ImageKind::JPEG(data)),
                    imagesize::ImageType::Gif => Some(usvg::ImageKind::GIF(data)),
                    imagesize::ImageType::Webp => Some(usvg::ImageKind::WEBP(data)),
                    _ => None,
                },
                _ => None,
            }
        }),
        resolve_string: Box::new(|_, _| None),
    };
    options
}

#[cfg(test)]
mod tests {
    use super::{MAX_DEPTH, MAX_ELEMENTS, Svg, parse_color};

    const NS: &str =
        r#"xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink""#;

    fn svg(body: &str) -> Vec<u8> {
        format!(r#"<svg {NS} width="40" height="20" viewBox="0 0 40 20">{body}</svg>"#).into_bytes()
    }

    fn pixel(s: &Svg, x: u32, y: u32) -> [u8; 4] {
        let p = s
            .render((40, 20), 1.0, (0.0, 0.0), super::THUMB_SECONDS)
            .unwrap()
            .pixel(x, y)
            .unwrap()
            .demultiply();
        [p.red(), p.green(), p.blue(), p.alpha()]
    }

    #[test]
    fn it_reads_the_size_and_the_elements_and_draws() {
        let s = Svg::parse(svg(r##"<rect width="20" height="20" fill="#f00"/>"##)).unwrap();
        assert_eq!((s.width, s.height, s.elements), (40.0, 20.0, 2));
        assert_eq!(pixel(&s, 5, 5), [255, 0, 0, 255]);
        assert_eq!(pixel(&s, 30, 5)[3], 0, "nothing was painted on the right");
        assert_eq!(s.notes(), None);
    }

    /// No file outside the drawing is read, whether it is named as a path or a URL; the viewer says so.
    #[test]
    fn a_picture_outside_the_file_is_not_loaded() {
        let dir = std::env::temp_dir().join(format!("graft-svg-ext-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let png = dir.join("red.png");
        let mut red = resvg::tiny_skia::Pixmap::new(4, 4).unwrap();
        red.fill(resvg::tiny_skia::Color::from_rgba8(255, 0, 0, 255));
        red.save_png(&png).unwrap();
        let body = format!(
            r#"<image xlink:href="{}" width="40" height="20"/><image href="https://example.com/a.png" width="1" height="1"/><script>alert(1)</script>"#,
            png.display()
        );
        let s = Svg::parse(svg(&body)).unwrap();
        assert_eq!(pixel(&s, 5, 5)[3], 0, "the local file is not read");
        assert_eq!(s.external.len(), 2);
        assert!(s.scripts);
        let notes = s.notes().unwrap();
        assert!(
            notes.contains("2 files") && notes.contains("not loaded") && notes.contains("not run"),
            "{notes}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A raster picture inside the file is drawn; one whose header states an absurd size is not decoded.
    #[test]
    fn a_picture_inside_the_file_is_drawn_unless_it_is_absurdly_large() {
        let mut red = resvg::tiny_skia::Pixmap::new(4, 4).unwrap();
        red.fill(resvg::tiny_skia::Color::from_rgba8(255, 0, 0, 255));
        let mut bytes = red.encode_png().unwrap();
        let data = |bytes: &[u8]| {
            let hex: String = bytes.iter().map(|b| format!("%{b:02x}")).collect();
            format!(
                r#"<image href="data:image/png,{hex}" width="40" height="20" preserveAspectRatio="none"/>"#
            )
        };
        assert_eq!(
            pixel(&Svg::parse(svg(&data(&bytes))).unwrap(), 5, 5),
            [255, 0, 0, 255]
        );
        bytes[16..20].copy_from_slice(&100_000u32.to_be_bytes());
        bytes[20..24].copy_from_slice(&100_000u32.to_be_bytes());
        assert_eq!(pixel(&Svg::parse(svg(&data(&bytes))).unwrap(), 5, 5)[3], 0);
    }

    #[test]
    fn hostile_files_are_refused_with_a_reason() {
        let deep = "<g>".repeat(MAX_DEPTH) + &"</g>".repeat(MAX_DEPTH);
        let many = "<rect/>".repeat(MAX_ELEMENTS);
        let laughs = br#"<!DOCTYPE svg [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;"><!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;"><!ENTITY d "&c;&c;&c;&c;&c;&c;&c;&c;&c;&c;"><!ENTITY e "&d;&d;&d;&d;&d;&d;&d;&d;&d;&d;"><!ENTITY f "&e;&e;&e;&e;&e;&e;&e;&e;&e;&e;"><!ENTITY g "&f;&f;&f;&f;&f;&f;&f;&f;&f;&f;">]><svg xmlns="http://www.w3.org/2000/svg"><text>&g;</text></svg>"#;
        for (data, say) in [
            (b"not xml".to_vec(), "not valid XML"),
            (b"<html/>".to_vec(), "not an SVG"),
            (vec![0x1f, 0x8b, 0], "svgz"),
            (vec![0xff, 0xfe, 0], "not UTF-8"),
            (svg(&deep), "deep"),
            (svg(&many), "elements"),
            (vec![b' '; super::MAX_BYTES as usize + 1], "larger than"),
            (laughs.to_vec(), "not valid XML"),
        ] {
            let why = Svg::parse(data)
                .err()
                .unwrap_or_else(|| panic!("{say}: accepted"));
            assert!(why.contains(say), "{why} does not say {say}");
        }
    }

    /// `n` elements of `kind`, each drawn with the next, and what is drawn with the first.
    fn chain(kind: &str, n: usize) -> Vec<u8> {
        let shape = |with: &str| format!(r#"<path d="M0 0H20V20z" {with}/>"#);
        let link = |i: usize| {
            let to = |with: &str| match i + 1 < n {
                true => with.replace('@', &(i + 1).to_string()),
                false => String::new(),
            };
            match kind {
                "pattern" => format!(
                    r#"<pattern id="n{i}" width="1" height="1">{}</pattern>"#,
                    shape(&to(r##"fill="url(#n@)""##))
                ),
                "stroke" => format!(
                    r#"<pattern id="n{i}" width="1" height="1">{}</pattern>"#,
                    shape(&to(r##"style="stroke:url(#n@)""##))
                ),
                "clip" => format!(
                    r#"<clipPath id="n{i}">{}</clipPath>"#,
                    shape(&to(r##"clip-path="url(#n@)""##))
                ),
                "mask" => format!(
                    r#"<mask id="n{i}">{}</mask>"#,
                    shape(&(to(r##"mask="url(#n@)""##) + r##" fill="#fff""##))
                ),
                "marker" => format!(
                    r#"<marker id="n{i}">{}</marker>"#,
                    shape(&to(r##"marker-end="url(#n@)""##))
                ),
                "use" => format!(
                    r#"<g id="n{i}">{}</g>"#,
                    to(r##"<use xlink:href="#n@"/>"##) + &shape("")
                ),
                "filter" => format!(
                    r##"<filter id="n{i}"><feImage href="#r{i}"/></filter><g id="r{i}">{}</g>"##,
                    shape(&to(r##"filter="url(#n@)""##))
                ),
                "gradient" => format!(r#"<linearGradient id="n{i}" {}/>"#, to(r##"href="#n@""##)),
                _ => unreachable!(),
            }
        };
        let links: String = (0..n).map(link).collect();
        let first = match kind {
            "use" => r##"<use xlink:href="#n0"/>"##.to_owned(),
            "pattern" | "gradient" => shape(r##"fill="url(#n0)""##),
            "stroke" => shape(r##"stroke="url(#n0)""##),
            "clip" => shape(r##"clip-path="url(#n0)""##),
            "marker" => shape(r##"marker-end="url(#n0)""##),
            kind => shape(&format!(r##"{kind}="url(#n0)""##)),
        };
        svg(&format!("<defs>{links}</defs>{first}"))
    }

    const KINDS: [&str; 8] = [
        "pattern", "stroke", "clip", "mask", "marker", "use", "filter", "gradient",
    ];

    /// Patterns in patterns, masks in masks and the rest are drawn from a thread with little stack as deep as they may
    /// go, and refused past that. Before, some hundred of them ended the program.
    #[test]
    fn a_long_chain_of_references_never_overflows_the_stack() {
        let small = std::thread::Builder::new().stack_size(256 * 1024);
        let job = || {
            for kind in KINDS {
                let most = if kind == "gradient" { 100 } else { 160 };
                let deep = Svg::parse(chain(kind, most)).unwrap_or_else(|e| panic!("{kind}: {e}"));
                let drawn = deep.render((40, 20), 1.0, (0.0, 0.0), super::THUMB_SECONDS);
                drawn.unwrap_or_else(|e| panic!("{kind}: {e}"));
                for n in [600, 20_000] {
                    let why = Svg::parse(chain(kind, n)).err();
                    let why = why.unwrap_or_else(|| panic!("{n} of {kind} were accepted"));
                    assert!(why.contains("deep"), "{kind}: {why}");
                }
            }
        };
        small.spawn(job).unwrap().join().unwrap();
    }

    /// Loops are refused, or cut where usvg cuts them; what is drawn over and over is refused before it is drawn out.
    #[test]
    fn loops_and_references_that_multiply_are_refused() {
        let pattern = |id: &str, inside: &str| {
            format!(r#"<pattern id="{id}" width="1" height="1">{inside}</pattern>"#)
        };
        let rect = |with: &str| format!(r#"<rect width="9" height="9" {with}/>"#);
        let a = rect(r##"fill="url(#a)""##);
        let three = pattern("a", &rect(r##"fill="url(#b)""##))
            + &pattern("b", &rect(r##"fill="url(#c)""##))
            + &pattern("c", &a)
            + &a;
        let through_a_mask = pattern("a", &rect(r##"mask="url(#m)""##))
            + &format!(r#"<mask id="m">{a}</mask>"#)
            + &a;
        let inherited = format!(
            r##"<g fill="url(#a)">{}{}</g>"##,
            pattern("a", &rect("")),
            rect("")
        );
        let by_style = format!(
            r##"<style>rect {{ fill: url(#a) }} .m {{ mask: url(#m) }}</style>{}<mask id="m">{}</mask>{}"##,
            pattern("a", r#"<circle class="m" r="9"/>"#),
            rect(""),
            rect("")
        );
        let gradients = r##"<linearGradient id="a" href="#b"/><linearGradient id="b" href="#c"/><linearGradient id="c" href="#b"/>"##
            .to_owned()
            + &a;
        for loops in [three, through_a_mask, inherited, by_style, gradients] {
            let why = Svg::parse(svg(&loops))
                .err()
                .unwrap_or_else(|| panic!("{loops}: accepted"));
            assert!(why.contains("loop"), "{why}");
        }
        // An arrow head that a style sheet gives itself, and a group that uses itself, are drawn without.
        let arrow = r##"<style>path { marker-end: url(#a) }</style><marker id="a"><path d="M0 0H9V9z"/></marker><path d="M0 0H20V20z"/>"##;
        let own = format!(r##"<g id="g"><use href="#g"/>{}</g>"##, rect(""));
        for fine in [arrow, &own, &(pattern("a", &a) + &rect(""))] {
            let s = Svg::parse(svg(fine)).unwrap_or_else(|e| panic!("{fine}: {e}"));
            assert_eq!(pixel(&s, 3, 1)[3], 255);
        }
        let twice = |link: &dyn Fn(usize) -> String| -> String { (0..40).map(link).collect() };
        for (many, first) in [
            (
                twice(&|i| {
                    pattern(
                        &format!("n{i}"),
                        &rect(&format!(r##"fill="url(#n{})""##, i + 1)).repeat(2),
                    )
                }),
                rect(r##"fill="url(#n0)""##),
            ),
            (
                twice(&|i| {
                    format!(
                        r##"<mask id="n{i}">{}</mask>"##,
                        rect(&format!(r##"mask="url(#n{})""##, i + 1)).repeat(2)
                    )
                }),
                rect(r##"mask="url(#n0)""##),
            ),
            (
                twice(&|i| {
                    format!(
                        r##"<g id="n{i}">{}</g>"##,
                        format!(r##"<use href="#n{}"/>"##, i + 1).repeat(2)
                    )
                }),
                r##"<use href="#n0"/>"##.to_owned(),
            ),
            (
                twice(&|i| {
                    format!(
                        r##"<marker id="n{i}"><path d="M0 0L9 9L9 1L3 3" marker-mid="url(#n{})"/></marker>"##,
                        i + 1
                    )
                }),
                r##"<path d="M0 0L9 9L9 1L3 3" marker-mid="url(#n0)"/>"##.to_owned(),
            ),
        ] {
            let why = Svg::parse(svg(&(many + &first))).err().expect("accepted");
            assert!(why.contains("so often"), "{why}");
        }
    }

    /// The work is known before anything is drawn: far too much is refused at once, what files have is drawn.
    #[test]
    fn a_drawing_that_takes_too_much_work_is_refused_at_once() {
        let filter = |steps: &str| {
            format!(r#"<filter id="f" x="-1" y="-1" width="3" height="3">{steps}</filter>"#)
        };
        let red = r##"<rect width="30" height="15" fill="#f00" filter="url(#f)"/>"##;
        let blur = r#"<feGaussianBlur stdDeviation="2"/>"#;
        let heavy = [
            filter(&blur.repeat(900)) + &red.repeat(50),
            filter(blur) + &r##"<g filter="url(#f)">"##.repeat(100) + &red.repeat(500) + &"</g>".repeat(100),
            filter(r#"<feTurbulence baseFrequency="1" numOctaves="2000000000"/>"#) + red,
            filter(&r#"<feMorphology operator="dilate" radius="1000"/>"#.repeat(20)) + red,
            r##"<pattern id="p" width="1e5" height="1e5" patternUnits="userSpaceOnUse"><rect width="9" height="9"/></pattern><rect width="40" height="20" fill="url(#p)"/>"##.to_owned(),
            r##"<path d="M0 0H1e6" stroke="#f00" stroke-dasharray="0.0001"/>"##.repeat(3000),
        ];
        let start = std::time::Instant::now();
        for body in heavy {
            let s = Svg::parse(svg(&body)).unwrap();
            let why = s.render((256, 128), 6.4, (0.0, 0.0), super::THUMB_SECONDS);
            let why = why.err().unwrap_or_else(|| panic!("drawn: {:.200}", body));
            assert!(why.contains("too much work"), "{why}");
            assert!(s.to_png(8000, 0, None).is_err());
        }
        let steps = Svg::parse(svg(&(filter(&blur.repeat(5000)) + red))).err();
        assert!(steps.is_some_and(|e| e.contains("steps")));
        let text = format!("<text>{}</text>", "Ag ".repeat(700_000));
        assert!(
            Svg::parse(svg(&text))
                .err()
                .is_some_and(|e| e.contains("text"))
        );
        let rules = format!("<style>{}</style>", ".a b{fill:red}".repeat(60_000));
        assert!(
            Svg::parse(svg(&rules))
                .err()
                .is_some_and(|e| e.contains("rules"))
        );
        assert!(
            start.elapsed().as_secs() < 20,
            "refusing took {:?}",
            start.elapsed()
        );
        // A card with shadows, as a design tool writes it, stays far under the limit of the smallest picture.
        let shadows = filter(r#"<feDropShadow dx="1" dy="1" stdDeviation="2"/>"#) + &red.repeat(20);
        let s = Svg::parse(svg(&shadows)).unwrap();
        assert!(
            s.render((256, 128), 6.4, (0.0, 0.0), super::THUMB_SECONDS / 4.0)
                .is_ok()
        );
    }

    #[test]
    fn the_picture_size_follows_the_drawing() {
        let s = Svg::parse(svg("")).unwrap();
        assert_eq!(s.raster_size(0, 0).unwrap(), (40, 20));
        assert_eq!(s.raster_size(400, 0).unwrap(), (400, 200));
        assert_eq!(s.raster_size(0, 100).unwrap(), (200, 100));
        assert_eq!(s.raster_size(100, 100).unwrap(), (100, 100));
        assert!(s.raster_size(20_000, 0).is_err() && s.raster_size(16_000, 16_000).is_err());
        let (png, w, h) = s.to_png(100, 100, Some([0, 0, 255, 255])).unwrap();
        let back = resvg::tiny_skia::Pixmap::decode_png(&png).unwrap();
        assert_eq!((w, h, back.width(), back.height()), (100, 100, 100, 100));
        assert_eq!(
            back.pixel(50, 5).unwrap().blue(),
            255,
            "the background fills what the drawing leaves"
        );
    }

    /// Text is drawn in a font the system has, whatever family it names.
    #[test]
    fn text_is_drawn_in_a_font_the_system_has() {
        if super::FONTS.is_empty() {
            return;
        }
        for family in ["sans-serif", "serif", "monospace", "No Such Font", ""] {
            let body =
                format!(r#"<text x="2" y="16" font-family="{family}" font-size="16">Ag</text>"#);
            let drawn = Svg::parse(svg(&body))
                .unwrap()
                .render((40, 20), 1.0, (0.0, 0.0), super::THUMB_SECONDS)
                .unwrap();
            assert!(
                drawn.pixels().iter().any(|p| p.alpha() > 0),
                "{family:?} drew nothing"
            );
        }
    }

    #[test]
    fn colors() {
        assert_eq!(parse_color(""), Ok(None));
        assert_eq!(parse_color("none"), Ok(None));
        assert_eq!(parse_color("#fff"), Ok(Some([255, 255, 255, 255])));
        assert_eq!(parse_color("#10203040"), Ok(Some([16, 32, 48, 64])));
        assert!(
            parse_color("red").is_err()
                && parse_color("#12345").is_err()
                && parse_color("#é1").is_err()
        );
    }
}
