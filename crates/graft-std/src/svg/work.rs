//! What drawing takes, added up before it is done: resvg cannot be stopped once it draws. The sum goes through the drawing
//! as resvg does, layer by layer, with a rough time for every pixel a step touches, and stops as soon as it is over the
//! limit, so it takes a moment even for a drawing that would never end.

use resvg::{
    tiny_skia::{IntRect, NonZeroRect, Rect, Transform},
    usvg::{ClipPath, Group, Image, ImageKind, Mask, Node, Paint, Path, Pattern, filter},
};

/// Most memory held at once by the layers and filters of a drawing, in bytes.
const MAX_HELD: f64 = 4.0 * 1024.0 * 1024.0 * 1024.0;

// Rough times in nanoseconds, measured on an ordinary desktop core.
/// Any element, any corner of a shape and of a line, a dash, and a pixel's length of a shape's edge.
const PART: f64 = 100.0;
const CORNER: f64 = 40.0;
const LINE_CORNER: f64 = 400.0;
const DASH: f64 = 4_000.0;
const EDGE: f64 = 100.0;
/// A pixel inside a shape: covered, blended, of a gradient along a line and around a point, of a pattern or picture.
const PLAIN: f64 = 0.5;
const BLENDED: f64 = 8.0;
const LINEAR: f64 = 4.0;
const RADIAL: f64 = 13.0;
const SAMPLED: f64 = 8.0;
/// A pixel of a layer made and laid on another, and one decoded from a picture in the file.
const LAYER: f64 = 8.0;
const DECODE: f64 = 70.0;

/// The drawing is over the limit.
pub(super) struct Over;
type Sum = Result<(), Over>;

/// The picture drawn on: its size in pixels.
#[derive(Clone, Copy)]
struct Canvas {
    w: f64,
    h: f64,
}

impl Canvas {
    fn area(self) -> f64 {
        self.w * self.h
    }

    /// How many of its pixels a rectangle covers.
    fn covered(self, r: Rect) -> f64 {
        let side = |lo: f32, hi: f32, most: f64| {
            (f64::from(hi).ceil().min(most) - f64::from(lo).floor().max(0.0)).max(0.0)
        };
        side(r.left(), r.right(), self.w) * side(r.top(), r.bottom(), self.h)
    }

    /// How much of the `length` of a path's edge lies on it, at most: none when its box `r` does not.
    fn edge(self, r: Rect, path: &Path, length: f64) -> f64 {
        if self.covered(r) > 0.0 {
            length.min(path.data().len() as f64 * (self.w + self.h))
        } else {
            0.0
        }
    }
}

struct Work {
    left: f64,
    held: f64,
}

/// Whether drawing `root` on `size` pixels stays under `limit` seconds and the memory it may hold.
pub(super) fn fits(
    root: &Group,
    transform: Transform,
    size: (u32, u32),
    limit: f64,
) -> Result<(), Over> {
    let mut work = Work {
        left: limit * 1e9,
        held: 0.0,
    };
    // resvg cuts layers at this much around the picture.
    let side = |v: u32| i32::try_from(v).unwrap_or(i32::MAX);
    let around = IntRect::from_xywh(
        side(size.0).saturating_mul(-2),
        side(size.1).saturating_mul(-2),
        size.0.saturating_mul(5),
        size.1.saturating_mul(5),
    )
    .ok_or(Over)?;
    let canvas = Canvas {
        w: f64::from(size.0),
        h: f64::from(size.1),
    };
    work.nodes(root, around, transform, canvas)
}

fn cut(r: IntRect, to: IntRect) -> Option<IntRect> {
    IntRect::from_ltrb(
        r.left().max(to.left()),
        r.top().max(to.top()),
        r.right().min(to.right()),
        r.bottom().min(to.bottom()),
    )
}

fn canvas(r: IntRect) -> Canvas {
    Canvas {
        w: f64::from(r.width()),
        h: f64::from(r.height()),
    }
}

/// The layer resvg makes for a group: how far its own layers may reach, its transform and its size.
fn layer(group: &Group, around: IntRect, ts: Transform) -> Option<(IntRect, Transform, Canvas)> {
    let filtered = !group.filters().is_empty();
    let rest = if filtered {
        let (sx, sy) = (ts.sx.hypot(ts.ky), ts.kx.hypot(ts.sy));
        Transform::from_row(ts.sx / sx, ts.ky / sx, ts.kx / sy, ts.sy / sy, 0.0, 0.0)
    } else {
        Transform::identity()
    };
    let back = rest.invert()?;
    let around = around.to_rect().transform(back)?.round_out()?;
    let ts = back.pre_concat(ts);
    let bbox: NonZeroRect = group.layer_bounding_box().transform(ts)?;
    let margin = if filtered { 0 } else { 2 };
    let own = IntRect::from_xywh(
        (bbox.x().floor() as i32).checked_sub(margin)?,
        (bbox.y().floor() as i32).checked_sub(margin)?,
        (bbox.width().ceil().max(1.0) as u32).checked_add(2 * margin as u32)?,
        (bbox.height().ceil().max(1.0) as u32).checked_add(2 * margin as u32)?,
    )?;
    let own = cut(own, around)?;
    let ts = Transform::from_translate(-own.x() as f32, -own.y() as f32).pre_concat(ts);
    Some((around, ts, canvas(own)))
}

impl Work {
    fn spend(&mut self, ns: f64) -> Sum {
        self.left -= ns;
        // Not a number is over, too.
        if self.left >= 0.0 { Ok(()) } else { Err(Over) }
    }

    /// Hold a picture of `area` pixels while `inside` is drawn.
    fn hold(&mut self, area: f64, inside: impl FnOnce(&mut Self) -> Sum) -> Sum {
        let held = self.held;
        self.keep(area)?;
        inside(self)?;
        self.held = held;
        Ok(())
    }

    fn keep(&mut self, area: f64) -> Sum {
        self.held += area * 4.0;
        if self.held <= MAX_HELD {
            Ok(())
        } else {
            Err(Over)
        }
    }

    fn nodes(&mut self, group: &Group, around: IntRect, ts: Transform, on: Canvas) -> Sum {
        for node in group.children() {
            self.spend(PART)?;
            match node {
                Node::Group(g) => self.group(g, around, ts, on)?,
                Node::Path(p) => self.path(p, around, ts, on)?,
                Node::Image(i) => self.image(i, around, ts, on)?,
                Node::Text(t) => self.group(t.flattened(), around, ts, on)?,
            }
        }
        Ok(())
    }

    fn group(&mut self, group: &Group, around: IntRect, ts: Transform, on: Canvas) -> Sum {
        let ts = ts.pre_concat(group.transform());
        if !group.should_isolate() {
            return self.nodes(group, around, ts, on);
        }
        let Some((around, ts, on)) = layer(group, around, ts) else {
            return Ok(());
        };
        self.hold(on.area(), |work| {
            work.spend(on.area() * LAYER)?;
            work.nodes(group, around, ts, on)?;
            for filter in group.filters() {
                work.filter(filter, ts, on)?;
            }
            if let Some(clip) = group.clip_path() {
                work.clip(clip, ts, on)?;
            }
            if let Some(mask) = group.mask() {
                work.mask(mask, around, ts, on)?;
            }
            Ok(())
        })
    }

    fn clip(&mut self, clip: &ClipPath, ts: Transform, on: Canvas) -> Sum {
        self.hold(on.area(), |work| {
            work.spend(on.area() * LAYER)?;
            work.clip_nodes(clip.root(), ts.pre_concat(clip.transform()), on)?;
            clip.clip_path().map_or(Ok(()), |c| work.clip(c, ts, on))
        })
    }

    fn clip_nodes(&mut self, group: &Group, ts: Transform, on: Canvas) -> Sum {
        for node in group.children() {
            self.spend(PART)?;
            match node {
                Node::Path(p) => self.fill(p, PLAIN, ts, on)?,
                Node::Text(t) => self.clip_nodes(t.flattened(), ts, on)?,
                Node::Group(g) => {
                    let ts = ts.pre_concat(g.transform());
                    match g.clip_path() {
                        None => self.clip_nodes(g, ts, on)?,
                        Some(clip) => self.hold(on.area(), |work| {
                            work.spend(on.area() * LAYER)?;
                            work.clip_nodes(g, ts, on)?;
                            work.clip(clip, ts, on)
                        })?,
                    }
                }
                Node::Image(_) => {}
            }
        }
        Ok(())
    }

    fn mask(&mut self, mask: &Mask, around: IntRect, ts: Transform, on: Canvas) -> Sum {
        self.hold(on.area() * 1.5, |work| {
            work.spend(on.area() * LAYER * 2.0)?;
            work.nodes(mask.root(), around, ts, on)?;
            mask.mask().map_or(Ok(()), |m| work.mask(m, around, ts, on))
        })
    }

    fn path(&mut self, path: &Path, around: IntRect, ts: Transform, on: Canvas) -> Sum {
        if !path.is_visible() {
            return Ok(());
        }
        if let Some(fill) = path.fill() {
            let pixel = self.paint(fill.paint(), fill.opacity().get(), around, ts)?;
            self.fill(path, pixel, ts, on)?;
        }
        let Some(stroke) = path.stroke() else {
            return Ok(());
        };
        let pixel = self.paint(stroke.paint(), stroke.opacity().get(), around, ts)?;
        self.spend(path.data().len() as f64 * LINE_CORNER)?;
        let length = length(path);
        if let Some(dashes) = stroke.dasharray() {
            let period: f64 = dashes.iter().map(|d| f64::from(*d)).sum();
            // tiny-skia draws no more than a million.
            let count = (length / period * dashes.len() as f64).min(1e6);
            self.spend(count * DASH)?;
        }
        let Some(bbox) = path.stroke_bounding_box().transform(ts) else {
            return Ok(());
        };
        let width = f64::from(stroke.width().get()) * scale(ts) + 2.0;
        let edge = on.edge(bbox, path, length * scale(ts));
        self.spend(on.covered(bbox).min(edge * width) * pixel + 2.0 * edge * EDGE)
    }

    fn fill(&mut self, path: &Path, pixel: f64, ts: Transform, on: Canvas) -> Sum {
        self.spend(path.data().len() as f64 * CORNER)?;
        let Some(bbox) = path.data().bounds().transform(ts) else {
            return Ok(());
        };
        let edge = on.edge(bbox, path, length(path) * scale(ts));
        self.spend(on.covered(bbox) * pixel + edge * EDGE)
    }

    /// What a pixel of `paint` takes; a pattern is drawn first.
    fn paint(
        &mut self,
        paint: &Paint,
        opacity: f32,
        around: IntRect,
        ts: Transform,
    ) -> Result<f64, Over> {
        Ok(match paint {
            Paint::Color(_) if opacity < 1.0 => BLENDED,
            Paint::Color(_) => PLAIN,
            Paint::LinearGradient(_) => LINEAR,
            Paint::RadialGradient(_) => RADIAL,
            Paint::Pattern(pattern) => {
                self.pattern(pattern, around, ts)?;
                SAMPLED
            }
        })
    }

    fn pattern(&mut self, pattern: &Pattern, around: IntRect, ts: Transform) -> Sum {
        let (sx, sy) = ts.pre_concat(pattern.transform()).get_scale();
        let on = Canvas {
            w: f64::from((pattern.rect().width() * sx).round()),
            h: f64::from((pattern.rect().height() * sy).round()),
        };
        self.hold(on.area(), |work| {
            work.spend(on.area() * PLAIN)?;
            work.nodes(pattern.root(), around, Transform::from_scale(sx, sy), on)
        })
    }

    fn image(&mut self, image: &Image, around: IntRect, ts: Transform, on: Canvas) -> Sum {
        if !image.is_visible() {
            return Ok(());
        }
        let data = match image.kind() {
            // Not made: the options refuse a drawing in a drawing.
            ImageKind::SVG(tree) => return self.nodes(tree.root(), around, ts, on),
            ImageKind::JPEG(d) | ImageKind::PNG(d) | ImageKind::GIF(d) | ImageKind::WEBP(d) => d,
        };
        let size = imagesize::blob_size(data);
        let area = size.map_or(0.0, |s| s.width as f64 * s.height as f64);
        let covered = (image.bounding_box().transform(ts)).map_or(0.0, |r| on.covered(r));
        self.hold(area, |work| work.spend(area * DECODE + covered * SAMPLED))
    }

    fn filter(&mut self, filter: &filter::Filter, ts: Transform, on: Canvas) -> Sum {
        use filter::Kind;
        let region = filter.rect().transform(ts).map(|r| r.to_int_rect());
        let on = IntRect::from_xywh(0, 0, on.w as u32, on.h as u32);
        let Some(region) = region.zip(on).and_then(|(r, on)| cut(r, on)) else {
            return Ok(());
        };
        let ts = ts.post_translate(-region.x() as f32, -region.y() as f32);
        let on = canvas(region);
        let (sx, sy) = ts.get_scale();
        let reach = |r: f32, scale: f32, most: f64| (f64::from(r * scale) * 2.0 + 1.0).min(most);
        // Every step's picture is held until the last.
        self.hold(on.area(), |work| {
            for step in filter.primitives() {
                work.keep(on.area())?;
                let pixel = match step.kind() {
                    Kind::Flood(_) | Kind::Offset(_) => 2.0,
                    Kind::Blend(_) | Kind::Composite(_) | Kind::ColorMatrix(_) => 20.0,
                    Kind::ComponentTransfer(_) | Kind::DisplacementMap(_) | Kind::Tile(_) => 20.0,
                    Kind::Merge(m) => m.inputs().len() as f64 * 10.0,
                    Kind::GaussianBlur(b) => {
                        blur(b.std_dev_x().get() * sx, b.std_dev_y().get() * sy)
                    }
                    Kind::DropShadow(b) => {
                        20.0 + blur(b.std_dev_x().get() * sx, b.std_dev_y().get() * sy)
                    }
                    Kind::DiffuseLighting(_) | Kind::SpecularLighting(_) => 50.0,
                    Kind::Turbulence(t) => f64::from(t.num_octaves()) * 50.0,
                    Kind::ConvolveMatrix(c) => {
                        let (w, h) = (
                            f64::from(c.matrix().columns()),
                            f64::from(c.matrix().rows()),
                        );
                        // An edge that wraps is stepped over once per picture width.
                        w * h * (4.0 + w / on.w + h / on.h)
                    }
                    Kind::Morphology(m) => {
                        reach(m.radius_x().get(), sx, on.w)
                            * reach(m.radius_y().get(), sy, on.h)
                            * 2.0
                    }
                    Kind::Image(image) => {
                        let around = IntRect::from_xywh(0, 0, region.width(), region.height());
                        let at = step.rect().transform(ts).map(|r| r.to_int_rect());
                        if let (Some(around), Some(at)) = (around, at) {
                            let ts =
                                Transform::from_row(sx, 0.0, 0.0, sy, at.x() as f32, at.y() as f32);
                            work.nodes(image.root(), around, ts, on)?;
                        }
                        2.0
                    }
                };
                // 10: its inputs are copied and change colour space.
                work.spend(PART * 10.0 + on.area() * (pixel + 10.0))?;
            }
            Ok(())
        })
    }
}

/// What a pixel takes to blur: resvg has a slow way for a small blur and a fast one for the rest.
fn blur(x: f32, y: f32) -> f64 {
    if x < 2.0 && y < 2.0 { 200.0 } else { 40.0 }
}

fn scale(ts: Transform) -> f64 {
    let (sx, sy) = ts.get_scale();
    f64::from(sx.max(sy))
}

/// The length of a path's outline, a curve taken as the way over its control points.
fn length(path: &Path) -> f64 {
    let points = path.data().points();
    let steps = points
        .windows(2)
        .map(|p| f64::from((p[1].x - p[0].x).hypot(p[1].y - p[0].y)));
    steps.sum()
}
