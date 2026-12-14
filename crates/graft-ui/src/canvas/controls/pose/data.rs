//! The keypoint value a pose input holds: OpenPose JSON (\`canvas_width\`, \`canvas_height\`, \`people\`
//! with flat \`[x, y, confidence, …]\` lists: body 18, face 70, each hand 21), in canvas pixels. A
//! batch is a JSON array of such objects; the editor edits the first and keeps the rest. Fields it
//! does not know are kept as they were.

use serde_json::{Map, Value as Json, json};

pub const BODY: usize = 18;
pub const HAND: usize = 21;
pub const FACE: usize = 70;

/// The canvas a new pose gets when nothing gives one (no image, no size in the value).
pub const DEFAULT_SIZE: (f32, f32) = (1024.0, 1024.0);

/// One keypoint: x, y in canvas pixels and a confidence (0 = not visible).
pub type Point3 = [f32; 3];

/// Body-18 limbs (OpenPose order: nose, neck, right shoulder, elbow, wrist, left shoulder, elbow,
/// wrist, right hip, knee, ankle, left hip, knee, ankle, right eye, left eye, right ear, left ear).
pub const LIMBS: [(usize, usize); 17] =
    [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)];

/// The OpenPose colour of each body joint and of the limb with the same index (RGB).
pub const COLORS: [[u8; 3]; 18] = [
    [255, 0, 0],
    [255, 85, 0],
    [255, 170, 0],
    [255, 255, 0],
    [170, 255, 0],
    [85, 255, 0],
    [0, 255, 0],
    [0, 255, 85],
    [0, 255, 170],
    [0, 255, 255],
    [0, 170, 255],
    [0, 85, 255],
    [0, 0, 255],
    [85, 0, 255],
    [170, 0, 255],
    [255, 0, 255],
    [255, 0, 170],
    [255, 0, 85],
];

/// Hand bones (wrist 0, then four joints per finger from the thumb).
pub const HAND_BONES: [(usize, usize); 20] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
];

/// Body joints that swap places when the pose is mirrored (right and left).
const BODY_PAIRS: [(usize, usize); 8] = [(2, 5), (3, 6), (4, 7), (8, 11), (9, 12), (10, 13), (14, 15), (16, 17)];

/// The 70 face points (68 landmarks + 2 pupils) as they map under a horizontal mirror.
fn face_mirror(i: usize) -> usize {
    match i {
        0..=16 => 16 - i,
        17..=26 => 43 - i,
        27..=30 => i,
        31..=35 => 66 - i,
        36..=39 => 81 - i,
        40 => 47,
        41 => 46,
        42..=45 => 81 - i,
        46 => 41,
        47 => 40,
        48..=54 => 102 - i,
        55..=59 => 114 - i,
        60..=64 => 124 - i,
        65..=67 => 132 - i,
        68 => 69,
        69 => 68,
        _ => i,
    }
}

/// Which list a keypoint belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Body,
    Face,
    LeftHand,
    RightHand,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Person {
    pub body: Vec<Point3>,
    pub face: Vec<Point3>,
    pub left_hand: Vec<Point3>,
    pub right_hand: Vec<Point3>,
    /// The person's other fields (\`person_id\`, the 3-D lists), written back unchanged.
    extra: Map<String, Json>,
}

impl Person {
    pub fn part(&self, part: Part) -> &Vec<Point3> {
        match part {
            Part::Body => &self.body,
            Part::Face => &self.face,
            Part::LeftHand => &self.left_hand,
            Part::RightHand => &self.right_hand,
        }
    }

    pub fn part_mut(&mut self, part: Part) -> &mut Vec<Point3> {
        match part {
            Part::Body => &mut self.body,
            Part::Face => &mut self.face,
            Part::LeftHand => &mut self.left_hand,
            Part::RightHand => &mut self.right_hand,
        }
    }

    fn points_mut(&mut self) -> impl Iterator<Item = &mut Point3> {
        self.body.iter_mut().chain(self.face.iter_mut()).chain(self.left_hand.iter_mut()).chain(self.right_hand.iter_mut())
    }

    /// The mean of the visible body joints (of every visible point when the body has none).
    pub fn center(&self) -> Option<[f32; 2]> {
        let mean = |pts: &mut dyn Iterator<Item = &Point3>| {
            let (mut n, mut x, mut y) = (0.0f32, 0.0f32, 0.0f32);
            for p in pts.filter(|p| visible(p)) {
                n += 1.0;
                x += p[0];
                y += p[1];
            }
            (n > 0.0).then(|| [x / n, y / n])
        };
        mean(&mut self.body.iter()).or_else(|| mean(&mut self.face.iter().chain(&self.left_hand).chain(&self.right_hand)))
    }

    /// Moves every visible point by \`d\`.
    pub fn translate(&mut self, d: [f32; 2]) {
        for p in self.points_mut().filter(|p| visible(p)) {
            p[0] += d[0];
            p[1] += d[1];
        }
    }

    /// Mirrors the person about the vertical line \`x = axis\`: points flip, right and left swap.
    pub fn mirror(&mut self, axis: f32) {
        for p in self.points_mut().filter(|p| visible(p)) {
            p[0] = 2.0 * axis - p[0];
        }
        if self.body.len() >= BODY {
            for (a, b) in BODY_PAIRS {
                self.body.swap(a, b);
            }
        }
        if !self.face.is_empty() {
            let old = self.face.clone();
            for (i, p) in self.face.iter_mut().enumerate() {
                *p = old.get(face_mirror(i)).copied().unwrap_or(*p);
            }
        }
        std::mem::swap(&mut self.left_hand, &mut self.right_hand);
    }
}

pub fn visible(p: &Point3) -> bool {
    p[2] > 0.0
}

/// The first frame of a keypoint value, plus what the editor keeps but does not edit.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    pub width: f32,
    pub height: f32,
    pub people: Vec<Person>,
    /// The frame's other top-level fields (\`version\`, …).
    extra: Map<String, Json>,
    /// Frames after the first of a batch value, unchanged.
    rest: Vec<Json>,
    /// The value was a JSON array (a batch), so it is written back as one.
    batch: bool,
}

fn triples(v: Option<&Json>, len: usize, scale: [f32; 2]) -> Vec<Point3> {
    let flat: Vec<f32> = v.and_then(Json::as_array).map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_default();
    if flat.len() < 3 {
        return Vec::new();
    }
    let mut out: Vec<Point3> = flat
        .chunks_exact(3)
        .map(|c| {
            let ok = c.iter().all(|v| v.is_finite()) && c[2] > 0.0;
            if ok { [c[0] * scale[0], c[1] * scale[1], c[2]] } else { [0.0, 0.0, 0.0] }
        })
        .collect();
    out.resize(out.len().max(len), [0.0, 0.0, 0.0]);
    out
}

fn flat(points: &[Point3]) -> Json {
    let round = |v: f32| (f64::from(v) * 1000.0).round() / 1000.0;
    Json::Array(points.iter().flat_map(|p| if visible(p) { [round(p[0]), round(p[1]), round(p[2])] } else { [0.0; 3] }).map(|v| json!(v)).collect())
}

const PERSON_KEYS: [&str; 4] = ["pose_keypoints_2d", "face_keypoints_2d", "hand_left_keypoints_2d", "hand_right_keypoints_2d"];

impl Pose {
    pub fn empty(size: (f32, f32)) -> Self {
        Pose { width: size.0, height: size.1, people: Vec::new(), extra: Map::new(), rest: Vec::new(), batch: false }
    }

    /// Reads a keypoint value; an empty or unreadable one is an empty pose of \`size\`. Points given in
    /// 0..1 (normalised OpenPose JSON) are scaled to the canvas.
    pub fn parse(text: &str, size: (f32, f32)) -> Self {
        let Ok(json) = serde_json::from_str::<Json>(text) else { return Pose::empty(size) };
        let (first, rest, batch) = match json {
            Json::Array(mut frames) if !frames.is_empty() => {
                let first = frames.remove(0);
                (first, frames, true)
            }
            Json::Object(_) => (json, Vec::new(), false),
            _ => return Pose::empty(size),
        };
        let Json::Object(mut obj) = first else { return Pose::empty(size) };
        let dim = |obj: &Map<String, Json>, k: &str, d: f32| obj.get(k).and_then(Json::as_f64).map(|v| v as f32).filter(|v| *v >= 1.0).unwrap_or(d);
        let (width, height) = (dim(&obj, "canvas_width", size.0), dim(&obj, "canvas_height", size.1));
        let people_json = obj.remove("people").and_then(|p| if let Json::Array(a) = p { Some(a) } else { None }).unwrap_or_default();
        let normalised = people_json.iter().all(|p| {
            PERSON_KEYS.iter().all(|k| {
                p.get(k)
                    .and_then(Json::as_array)
                    .is_none_or(|a| a.chunks(3).all(|c| c.len() < 2 || (c[0].as_f64().unwrap_or(0.0) <= 1.0 && c[1].as_f64().unwrap_or(0.0) <= 1.0)))
            })
        }) && width > 2.0;
        let scale = if normalised { [width, height] } else { [1.0, 1.0] };
        let people = people_json
            .into_iter()
            .filter_map(|p| {
                let Json::Object(mut p) = p else { return None };
                let body = triples(p.get("pose_keypoints_2d"), BODY, scale);
                let face = triples(p.get("face_keypoints_2d"), FACE, scale);
                let left_hand = triples(p.get("hand_left_keypoints_2d"), HAND, scale);
                let right_hand = triples(p.get("hand_right_keypoints_2d"), HAND, scale);
                for k in PERSON_KEYS {
                    p.remove(k);
                }
                Some(Person { body, face, left_hand, right_hand, extra: p })
            })
            .collect();
        Pose { width, height, people, extra: obj, rest, batch }
    }

    /// The keypoint value text (\`""\` for a pose without people that came from nothing).
    pub fn to_text(&self) -> String {
        let mut obj = self.extra.clone();
        obj.entry("version").or_insert(json!(1.3));
        obj.insert("canvas_width".into(), json!(self.width.round() as i64));
        obj.insert("canvas_height".into(), json!(self.height.round() as i64));
        let people: Vec<Json> = self
            .people
            .iter()
            .map(|p| {
                let mut o = p.extra.clone();
                o.entry("person_id").or_insert(json!([-1]));
                o.insert("pose_keypoints_2d".into(), flat(&p.body));
                o.insert("face_keypoints_2d".into(), flat(&p.face));
                o.insert("hand_left_keypoints_2d".into(), flat(&p.left_hand));
                o.insert("hand_right_keypoints_2d".into(), flat(&p.right_hand));
                Json::Object(o)
            })
            .collect();
        obj.insert("people".into(), Json::Array(people));
        let frame = Json::Object(obj);
        if self.batch {
            let mut all = vec![frame];
            all.extend(self.rest.iter().cloned());
            Json::Array(all).to_string()
        } else {
            frame.to_string()
        }
    }

    /// A standing person (body only), placed so people added one after another stand side by side.
    pub fn add_person(&mut self) -> usize {
        const T: [[f32; 2]; BODY] = [
            [0.0, 0.10],
            [0.0, 0.20],
            [-0.09, 0.20],
            [-0.13, 0.35],
            [-0.15, 0.48],
            [0.09, 0.20],
            [0.13, 0.35],
            [0.15, 0.48],
            [-0.06, 0.50],
            [-0.07, 0.70],
            [-0.07, 0.90],
            [0.06, 0.50],
            [0.07, 0.70],
            [0.07, 0.90],
            [-0.025, 0.08],
            [0.025, 0.08],
            [-0.05, 0.09],
            [0.05, 0.09],
        ];
        let n = self.people.len();
        let slots = [0.5f32, 0.25, 0.75, 0.375, 0.625];
        let cx = self.width * slots[n % slots.len()];
        let unit = self.height.min(self.width * 1.2);
        let top = (self.height - unit) * 0.5;
        let body = T.iter().map(|t| [cx + t[0] * unit, top + t[1] * unit, 1.0]).collect();
        self.people.push(Person { body, ..Person::default() });
        n
    }

    /// Mirrors one person in place (about their centre), or every person about the canvas centre.
    pub fn mirror(&mut self, person: Option<usize>) {
        match person {
            Some(i) => {
                if let Some(p) = self.people.get_mut(i) {
                    if let Some(c) = p.center() {
                        p.mirror(c[0]);
                    }
                }
            }
            None => {
                let axis = self.width * 0.5;
                for p in &mut self.people {
                    p.mirror(axis);
                }
            }
        }
    }

    /// Scales every point to a new canvas size.
    pub fn resize(&mut self, width: f32, height: f32) {
        let (sx, sy) = (width / self.width.max(1.0), height / self.height.max(1.0));
        for p in self.people.iter_mut().flat_map(|p| p.points_mut()).filter(|p| visible(p)) {
            p[0] *= sx;
            p[1] *= sy;
        }
        self.width = width;
        self.height = height;
    }

    /// The visible point nearest to \`at\` within \`reach\` canvas pixels: body joints first (face and
    /// hand points are dense), then the rest.
    pub fn nearest(&self, at: [f32; 2], reach: f32) -> Option<(usize, Part, usize)> {
        let pick = |parts: &[Part]| {
            let mut best: Option<((usize, Part, usize), f32)> = None;
            for (pi, person) in self.people.iter().enumerate() {
                for &part in parts {
                    for (i, p) in person.part(part).iter().enumerate().filter(|(_, p)| visible(p)) {
                        let d = (p[0] - at[0]).hypot(p[1] - at[1]);
                        if d <= reach && best.is_none_or(|(_, b)| d < b) {
                            best = Some(((pi, part, i), d));
                        }
                    }
                }
            }
            best.map(|(hit, _)| hit)
        };
        pick(&[Part::Body]).or_else(|| pick(&[Part::LeftHand, Part::RightHand, Part::Face]))
    }

    /// Moves one point, kept on the canvas.
    pub fn move_point(&mut self, person: usize, part: Part, index: usize, to: [f32; 2]) {
        let (w, h) = (self.width, self.height);
        if let Some(p) = self.people.get_mut(person).and_then(|p| p.part_mut(part).get_mut(index)) {
            *p = [to[0].clamp(0.0, w), to[1].clamp(0.0, h), p[2].max(1.0)];
        }
    }
}
