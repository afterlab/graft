//! `view_result`: results as one picture, and what made them.

mod film;
mod pixels;
mod sheet;
mod sound;
mod words;

use crate::{
    args::{self, parse},
    assets::{self, Thing},
    call::Call,
    reply::{Reply, ToolResult, bad_args},
    shown,
    texts::TextPage,
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use graft_core::{
    FoundResult, JobId, MOST_RESULTS, NO_LONGER_KEPT, OutputKind, OutputRecord, PromptFact,
    ResultFind, ResultRef, SourceResult,
    graph::{EditOp, GraphDoc, Scope},
    types::{InPortRef, NodeId, NodeTypeRef, PortName},
};
use graft_std::svg::Svg;
use serde::Serialize;
use serde_json::{Map, Value};
use sheet::{Face, Tile};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

const MAX_SIDE: u32 = 1_568;
/// Moments of a film that is looked at alone.
const MOMENTS: usize = 6;
/// Characters of a prompt without `details`.
const PROMPT: usize = 300;
/// Characters of a page of text: for an MCP client, and for the Assistant.
const PAGE: usize = 20_000;
const WORDS_PAGE: usize = 6_000;
const MOST_TEXT: u64 = 16 << 20;
/// The longer side an SVG is drawn at, when its own is smaller.
const DRAWN: u32 = 1_024;

/// The picture is the image block after it; there is none when every result is a text.
#[derive(Serialize, schemars::JsonSchema)]
pub struct ViewedResults {
    pub results: Vec<ViewedResult>,
    /// The picture's width and height in pixels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<[u32; 2]>,
    /// Results of the names beyond these: name fewer, or one node of a job.
    #[serde(skip_serializing_if = "is_none_more")]
    pub more: usize,
}

fn is_none_more(n: &usize) -> bool {
    *n == 0
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct ViewedResult {
    /// Its number in the picture.
    pub number: usize,
    /// The name it was asked for by.
    pub of: ResultRef,
    pub job: JobId,
    pub node: String,
    pub port: String,
    pub kind: OutputKind,
    pub mime: String,
    pub path: PathBuf,
    pub bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    /// The seconds of a film that are shown.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub at: Vec<f64>,
    /// How large it is drawn: 1 is every pixel.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    /// Something can be seen through it: there it has a checkerboard, which is not in the file.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub see_through: bool,
    /// Why there is nothing to see of it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub not_shown: Option<String>,
    /// Of a text: this page of it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<TextPage>,
    /// What there is to know of a sound: channels, sample_rate, loudest_db (0 is the top) and loudest_at, average_db, silent
    /// (its silent parts, from and to in seconds), cut_off (how often it is cut off at the top) and cut_off_at.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub sound: BTreeMap<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_ms: Option<u64>,
    /// The title of the workflow.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub workflow: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub prompts: Vec<PromptFact>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub seeds: BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    /// What the run was given in place of the values of the workflow.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, Value>,
    /// The edits that take these values over, for `edit_graph`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub take_over: Vec<EditOp>,
    /// With `details`.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub settings: BTreeMap<String, Value>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub node_ms: BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cached: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<SourceResult>,
}

/// What a look gives: what is told, and the picture of all with its type.
pub struct Look {
    pub told: ViewedResults,
    pub picture: Option<(Vec<u8>, &'static str)>,
}

pub async fn view_result(c: &Call<'_>, a: Option<Map<String, Value>>) -> ToolResult {
    let things = assets::own_results(c).await;
    let look = look(c, a, &things, PAGE).await?;
    let reply = Reply::json(&look.told);
    Ok(match look.picture {
        Some((bytes, mime)) => reply.image(STANDARD.encode(bytes), mime),
        None => reply,
    })
}

/// The same for the Assistant: in words of a bounded size, and the picture. `things`: what `output:1` counts there.
pub async fn in_words(
    c: &Call<'_>,
    a: Option<Map<String, Value>>,
    things: &[Thing],
) -> Result<(String, Option<(Vec<u8>, &'static str)>), Reply> {
    let details = a
        .as_ref()
        .is_some_and(|a| a.get("details") == Some(&true.into()));
    let look = look(c, a, things, WORDS_PAGE).await?;
    let text = words::words(&look.told, details);
    let text = assets::without_places(c.engine, c.assets, &text).await;
    Ok((text, look.picture))
}

/// `things`: what `output:1` counts, the caller's own results; without any it counts all of the session. `page`:
/// characters of a text.
pub async fn look(
    c: &Call<'_>,
    a: Option<Map<String, Value>>,
    things: &[Thing],
    page: usize,
) -> Result<Look, Reply> {
    let a: args::ViewResult = parse("view_result", a)?;
    check(&a)?;
    let mut asked = Vec::new();
    for of in &a.of {
        asked.push(match of {
            ResultRef::Newest(n) if !things.is_empty() => match things.get(n - 1) {
                Some(thing) => ResultRef::Path(thing.path.clone()),
                None => {
                    return Err(Reply::error(format!(
                        "{of}: your results are output:1 to output:{}",
                        things.len()
                    )));
                }
            },
            other => other.clone(),
        });
    }
    let find = ResultFind {
        of: asked.clone(),
        details: a.details,
        origin: c.origin(),
    };
    let mut found = c.engine.find_results(find).await?;
    for one in &mut found {
        // By the name it was asked for.
        if let Some(i) = asked.iter().position(|r| *r == one.of) {
            one.of = a.of[i].clone();
        }
    }
    let more = found.len().saturating_sub(MOST_RESULTS);
    found.truncate(MOST_RESULTS);
    let records: Vec<OutputRecord> = found.iter().map(|f| f.output.clone()).collect();
    assets::may_see_results(c, &records)
        .await
        .map_err(Reply::error)?;
    fit_together(&a, &records)?;
    let kept = crate::shown::withheld(c, &records).await;
    let of_kept: Vec<Option<String>> = (0..records.len()).map(|i| kept.get(&i).cloned()).collect();
    let how = How {
        crop: a.crop,
        at: a.at,
        offset: a.offset,
        side: a.max_side.unwrap_or(MAX_SIDE),
        page: page / records.len().max(1),
        ffmpeg: graft_core::ffmpeg(),
    };
    let details = a.details;
    let work = move || -> Result<Look, String> {
        let mut rows = Vec::new();
        let mut results = Vec::new();
        for (i, (one, kept)) in found.into_iter().zip(of_kept).enumerate() {
            let mut told = about(i + 1, one, details);
            let tiles = match kept {
                Some(why) => {
                    told.not_shown = Some(why);
                    vec![Tile {
                        label: None,
                        face: Face::Blank,
                    }]
                }
                None => see(&mut told, &records[i], &how, records.len()).unwrap_or_else(|why| {
                    told.not_shown = Some(why);
                    Vec::new()
                }),
            };
            let number = (records.len() > 1).then(|| (i + 1).to_string());
            let tiles = tiles.into_iter().map(|t| Tile {
                label: match (&number, t.label) {
                    (Some(n), Some(moment)) => Some(format!("{n}  ·  {moment}")),
                    (Some(n), None) => Some(n.clone()),
                    (None, moment) => moment,
                },
                face: t.face,
            });
            let tiles: Vec<Tile> = tiles.collect();
            if !tiles.is_empty() {
                rows.push((i, tiles));
            }
            results.push(told);
        }
        let seen = |t: &Tile| !matches!(t.face, Face::Blank);
        let mut told = ViewedResults {
            results,
            size: None,
            more,
        };
        if !rows.iter().any(|(_, tiles)| tiles.iter().any(seen)) {
            return Ok(Look {
                told,
                picture: None,
            });
        }
        let (of, tiles): (Vec<usize>, Vec<Vec<Tile>>) = rows.into_iter().unzip();
        let sheet = sheet::draw(tiles, how.side)?;
        for (i, scales) in of.into_iter().zip(sheet.scales) {
            let scale = scales.into_iter().flatten().next();
            // A drawing was made larger before.
            let before = told.results[i].scale.unwrap_or(1.0);
            told.results[i].scale = scale.map(|s| (s * before * 1000.0).round() / 1000.0);
        }
        told.size = Some([sheet.picture.width(), sheet.picture.height()]);
        Ok(Look {
            told,
            picture: Some(pixels::packed(&sheet.picture)?),
        })
    };
    let look = tokio::task::spawn_blocking(work).await;
    let look = look
        .map_err(|e| e.to_string())
        .and_then(|l| l)
        .map_err(Reply::error)?;
    for r in look.told.results.iter().filter(|r| r.scale.is_some()) {
        c.assets.gave(&r.path);
    }
    Ok(look)
}

/// How the results are looked at.
struct How {
    crop: Option<[f64; 4]>,
    at: Option<f64>,
    offset: usize,
    side: u32,
    page: usize,
    ffmpeg: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sort {
    Picture,
    Film,
    Sound,
    Text,
    Other,
}

fn sort(mime: &str) -> Sort {
    match mime {
        // It can move.
        "image/gif" => Sort::Film,
        // Written in words.
        "image/svg+xml" | "application/json" | "application/vnd.graft.value+json" => Sort::Text,
        _ => match mime.split('/').next().unwrap_or_default() {
            "image" => Sort::Picture,
            "video" => Sort::Film,
            "audio" => Sort::Sound,
            "text" => Sort::Text,
            _ => Sort::Other,
        },
    }
}

/// What an argument asks for is never left out without a word.
fn fit_together(a: &args::ViewResult, records: &[OutputRecord]) -> Result<(), Reply> {
    let count = |wanted: Sort| records.iter().filter(|r| sort(&r.mime) == wanted).count();
    if a.at.is_some() && count(Sort::Film) == 0 {
        return Err(bad_args("view_result", "at is for films: there is none"));
    }
    if a.offset > 0 && (records.len() != 1 || count(Sort::Text) != 1) {
        return Err(bad_args("view_result", "offset is for one text alone"));
    }
    Ok(())
}

/// Everything that is known without opening it.
fn about(number: usize, f: FoundResult, details: bool) -> ViewedResult {
    let o = f.output;
    let made = f.made.unwrap_or_default();
    let take_over = match made.values.is_empty() {
        true => Vec::new(),
        false => shown::ran(&o.manifest).map_or_else(Vec::new, |g| take_over(&g, &made.values)),
    };
    let mut prompts = made.prompts;
    for p in prompts.iter_mut().filter(|_| !details) {
        p.text = cut(&p.text, PROMPT);
    }
    ViewedResult {
        number,
        of: f.of,
        job: o.job,
        node: o.node,
        port: o.port,
        kind: o.kind,
        mime: o.mime,
        path: o.path,
        bytes: o.bytes,
        width: o.width,
        height: o.height,
        duration_ms: o.duration_ms,
        at: Vec::new(),
        scale: None,
        see_through: false,
        not_shown: None,
        text: None,
        sound: BTreeMap::new(),
        run_ms: (!made.created.is_empty()).then_some(made.run_ms),
        workflow: made.workflow,
        prompts,
        seeds: made.seeds,
        models: made.models,
        values: made.values,
        take_over,
        settings: made.settings,
        node_ms: made.node_ms,
        cached: made.cached,
        sources: made.sources,
    }
}

/// The start of a text, with a mark where it was cut.
fn cut(text: &str, most: usize) -> String {
    match text.char_indices().nth(most) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_owned(),
    }
}

/// The edits that put these values into the workflow. Inside a subgraph an edit holds for every call of it, as the value
/// did in the run.
fn take_over(graph: &GraphDoc, values: &BTreeMap<String, Value>) -> Vec<EditOp> {
    let op = |(name, value): (&String, &Value)| {
        let (path, port) = name.rsplit_once(':')?;
        let (calls, node) = match path.rsplit_once('/') {
            Some((calls, node)) => (calls, node),
            None => ("", path),
        };
        let mut scope = Scope::Root;
        for call in calls.split('/').filter(|c| !c.is_empty()) {
            let call = graph.scope_nodes(&scope)?.get(&NodeId::new(call))?;
            let NodeTypeRef::Subgraph(inner) = &call.ty else {
                return None;
            };
            scope = Scope::Subgraph(inner.clone());
        }
        let to = InPortRef {
            node: NodeId::new(node),
            port: PortName::new(port),
        };
        Some(EditOp::SetInput {
            scope,
            to,
            value: value.clone(),
        })
    };
    values.iter().filter_map(op).collect()
}

/// Opens it and says what there is to see; `of`: how many are looked at together.
fn see(
    told: &mut ViewedResult,
    o: &OutputRecord,
    how: &How,
    of: usize,
) -> Result<Vec<Tile>, String> {
    let sort = sort(&o.mime);
    if o.removed && !(sort == Sort::Text && o.text.is_some()) {
        return Err(format!(
            "{NO_LONGER_KEPT}; run the workflow again to make it"
        ));
    }
    let one = |face| vec![Tile { label: None, face }];
    match sort {
        Sort::Picture => {
            let picture = match o.mime.as_str() {
                "image/png" | "image/jpeg" | "image/webp" => pixels::open(&o.path)?,
                // AVIF, TIFF and what else a node saves.
                _ => {
                    let ffmpeg = how.ffmpeg.as_deref().ok_or(
                        "a picture of this kind is shown with ffmpeg, which is not on this computer (Preferences > Python and Media)",
                    )?;
                    pixels::fits(&o.path)?;
                    film::picture(ffmpeg, &o.path, 0.0)
                        .map_err(|_| "it cannot be read as a picture")?
                }
            };
            [told.width, told.height] = picture.full.map(Some);
            told.see_through = picture.clear;
            Ok(one(Face::Picture(picture.crop(how.crop).at_most(how.side))))
        }
        Sort::Film => {
            let ffmpeg = how.ffmpeg.as_deref().ok_or(
                "a film is shown with ffmpeg, which is not on this computer (Preferences > Python and Media)",
            )?;
            let film = film::about(ffmpeg, &o.path)?;
            let length = film.seconds.or(o.duration_ms.map(|ms| ms as f64 / 1000.0));
            if let Some(seconds) = length {
                told.duration_ms = Some((seconds * 1000.0).round() as u64);
            }
            let moments = match (how.at, length) {
                (Some(at), Some(seconds)) if at > seconds => {
                    return Err(format!(
                        "it is {seconds:.2} s long: there is nothing at {at} s"
                    ));
                }
                (Some(at), _) => vec![at],
                (None, _) => {
                    let film = film::Film {
                        seconds: length,
                        ..film
                    };
                    film::moments(
                        film,
                        match of {
                            1 => MOMENTS,
                            2 | 3 => MOMENTS / 2,
                            _ => 1,
                        },
                    )
                }
            };
            let mut tiles = Vec::new();
            for at in moments {
                let picture = film::picture(ffmpeg, &o.path, at)?;
                [told.width, told.height] = picture.full.map(Some);
                told.see_through |= picture.clear;
                told.at.push((at * 1000.0).round() / 1000.0);
                tiles.push(Tile {
                    label: Some(format!("{at:.2} s")),
                    face: Face::Picture(picture.crop(how.crop).at_most(how.side)),
                });
            }
            Ok(tiles)
        }
        Sort::Sound => {
            let sound = sound::open(&o.path)?;
            told.duration_ms = Some((sound.seconds() * 1000.0).round() as u64);
            told.sound = sound.facts();
            let range = how
                .crop
                .map_or([0.0, 1.0], |[x, _, w, _]| [x, (x + w).min(1.0)]);
            Ok(one(Face::Curve(Box::new(sound), range)))
        }
        Sort::Text => {
            let text = match &o.text {
                Some(text) => text.clone(),
                None => read(&o.path)?,
            };
            told.text = Some(page(&text, how.offset, how.page)?);
            if o.mime != "image/svg+xml" || how.offset > 0 {
                return Ok(Vec::new());
            }
            // A drawing is a picture as well as its text.
            match drawing(&o.path, how.side) {
                Ok((picture, size, scale)) => {
                    [told.width, told.height] = size.map(Some);
                    told.scale = Some(scale);
                    told.see_through = picture.clear;
                    Ok(one(Face::Picture(picture.crop(how.crop).at_most(how.side))))
                }
                Err(why) => {
                    told.not_shown = Some(format!("it cannot be drawn: {why}"));
                    Ok(Vec::new())
                }
            }
        }
        Sort::Other => Err("only facts of this kind of file are told: open its path".into()),
    }
}

/// An SVG as a picture, its own size, and how much larger it is drawn: a small one large enough to see its lines.
fn drawing(path: &Path, side: u32) -> Result<(pixels::Pixels, [u32; 2], f64), String> {
    let svg = Svg::load(path)?;
    let (w, h) = svg.raster_size(0, 0)?;
    let large = side.min(DRAWN);
    let (width, height) = match w.max(h) >= large {
        true => (w, h),
        false if w >= h => svg.raster_size(large, 0)?,
        false => svg.raster_size(0, large)?,
    };
    let (png, ..) = svg.to_png(width, height, None)?;
    let picture = pixels::decode(std::io::Cursor::new(png))?;
    Ok((picture, [w, h], f64::from(width) / f64::from(w)))
}

fn read(path: &Path) -> Result<String, String> {
    let wrong = |e: std::io::Error| format!("it cannot be read: {e}");
    let bytes = std::fs::metadata(path).map_err(wrong)?.len();
    if bytes > MOST_TEXT {
        return Err(format!("the text has {bytes} bytes: open its path"));
    }
    let bytes = std::fs::read(path).map_err(wrong)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn page(text: &str, offset: usize, most: usize) -> Result<TextPage, String> {
    let chars = text.chars().count();
    if offset > 0 && offset >= chars {
        return Err(format!("the text has {chars} characters"));
    }
    let shown: String = text.chars().skip(offset).take(most).collect();
    let end = offset + shown.chars().count();
    Ok(TextPage {
        text: shown,
        chars,
        offset,
        next: (end < chars).then_some(end),
    })
}

fn check(a: &args::ViewResult) -> Result<(), Reply> {
    let wrong = |why: String| Err(bad_args("view_result", why));
    if !(1..=MOST_RESULTS).contains(&a.of.len()) {
        return wrong(format!("of: give 1 to {MOST_RESULTS} results"));
    }
    if let Some([x, y, w, h]) = a.crop {
        let inside = |from: f64, size: f64| from >= 0.0 && size > 0.0 && from + size <= 1.0 + 1e-6;
        if !inside(x, w) || !inside(y, h) {
            return wrong("crop is [x, y, width, height], each from 0 to 1 of the picture".into());
        }
    }
    if a.at.is_some_and(|at| !at.is_finite() || at < 0.0) {
        return wrong("at is a time in seconds".into());
    }
    if a.max_side.is_some_and(|m| !(64..=4096).contains(&m)) {
        return wrong("max_side is 64 to 4096".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Without ffmpeg, and with one that is not there, a film is told of and the words say what is missing.
    #[test]
    fn a_film_without_ffmpeg_says_so() {
        let how = |ffmpeg: Option<&str>| How {
            crop: None,
            at: None,
            offset: 0,
            side: MAX_SIDE,
            page: PAGE,
            ffmpeg: ffmpeg.map(PathBuf::from),
        };
        let film: OutputRecord = serde_json::from_value(json!({
            "job": "j1", "node": "save", "port": "video", "index": 0, "kind": "saved", "path": "film.mp4", "mime": "video/mp4",
            "bytes": 4, "width": 64, "height": 32, "duration_ms": 2000, "manifest": ""
        }))
        .unwrap();
        for (ffmpeg, why) in [
            (None, "not on this computer"),
            (Some("no-such-ffmpeg"), "does not start"),
        ] {
            let found = FoundResult {
                of: ResultRef::Newest(1),
                output: film.clone(),
                by: None,
                made: None,
            };
            let mut told = about(1, found, false);
            let Err(said) = see(&mut told, &film, &how(ffmpeg), 1) else {
                panic!("it was shown");
            };
            assert!(said.contains(why), "{said}");
            assert_eq!((told.width, told.duration_ms), (Some(64), Some(2000)));
        }
    }

    #[test]
    fn what_cannot_be_looked_at_is_refused_by_its_name() {
        let ask = |args: Value| {
            let args = args.as_object().cloned();
            let a = parse::<args::ViewResult>("view_result", args)?;
            check(&a)
        };
        let whole = json!({"of": ["output:1", "j1/save:images"], "crop": [0.5, 0, 0.5, 1], "at": 1.5, "details": true,
            "offset": 0, "max_side": 4096});
        assert!(ask(whole).is_ok());
        for wrong in [
            json!({}),
            json!({"of": []}),
            json!({"of": vec!["output:1"; 10]}),
            json!({"of": ["../secret.png"]}),
            json!({"of": ["output:1"], "crop": [0.6, 0, 0.5, 1]}),
            json!({"of": ["output:1"], "crop": [0, 0, 0, 1]}),
            json!({"of": ["output:1"], "crop": [0, 0, 1]}),
            json!({"of": ["output:1"], "at": -1}),
            json!({"of": ["output:1"], "max_side": 5000}),
            json!({"of": ["output:1"], "zoom": 2}),
        ] {
            assert!(ask(wrong.clone()).is_err(), "{wrong}");
        }
    }
}
