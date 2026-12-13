//! `get_outputs`: image thumbnails as MCP image blocks, everything else by path.

use crate::{
    args::{self, parse},
    call::Call,
    reply::{Reply, ToolResult},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use graft_core::{JobId, OutputRecord};
use image::{ImageFormat, ImageReader, imageops::FilterType};
use serde_json::{Map, Value, json};
use std::{io::Cursor, path::Path};

const DEFAULT_MAX_SIDE: u32 = 512;
/// Larger files are returned by path only, so one call never decodes or ships a huge file.
const MAX_THUMBNAIL_SOURCE_BYTES: u64 = 64 * 1024 * 1024;
/// At most this many image blocks per call; the rest are listed with their paths.
const MAX_IMAGE_BLOCKS: usize = 8;

/// A PNG no larger than `max_side` on its longest side (never upscaled).
fn thumbnail(path: &Path, max_side: u32) -> Result<Vec<u8>, String> {
    let len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if len > MAX_THUMBNAIL_SOURCE_BYTES {
        return Err(format!(
            "file is {len} bytes, over the {MAX_THUMBNAIL_SOURCE_BYTES} byte thumbnail limit"
        ));
    }
    let mut reader = ImageReader::open(path)
        .map_err(|e| e.to_string())?
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(1 << 30);
    reader.limits(limits);
    let img = reader.decode().map_err(|e| e.to_string())?;
    let img = if img.width().max(img.height()) > max_side {
        img.resize(max_side, max_side, FilterType::Triangle)
    } else {
        img
    };
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    Ok(out.into_inner())
}

fn describe(o: &OutputRecord) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("node".into(), json!(o.node));
    m.insert("port".into(), json!(o.port));
    m.insert("index".into(), json!(o.index));
    m.insert("kind".into(), json!(o.kind));
    m.insert("path".into(), json!(o.path));
    m.insert("manifest".into(), json!(o.manifest));
    m.insert("mime".into(), json!(o.mime));
    m.insert("bytes".into(), json!(o.bytes));
    if let Some(t) = &o.text {
        m.insert("text".into(), json!(t));
    }
    for (k, v) in [
        ("width", o.width.map(Value::from)),
        ("height", o.height.map(Value::from)),
        ("duration_ms", o.duration_ms.map(Value::from)),
    ] {
        if let Some(v) = v {
            m.insert(k.into(), v);
        }
    }
    m
}

/// The outputs of a job as a JSON block (listing every output with its path) followed by one image
/// block per previewable PNG output; each listing entry names its block in `image_block`.
pub(crate) async fn outputs_reply(
    c: &Call<'_>,
    job: JobId,
    thumbnails: bool,
    max_side: u32,
) -> ToolResult {
    let records = c.engine.outputs(job.clone()).await?;
    let max_side = max_side.clamp(16, 2048);
    let mut listing = Vec::with_capacity(records.len());
    let mut images: Vec<String> = Vec::new();
    for rec in &records {
        let mut entry = describe(rec);
        if thumbnails && rec.mime == "image/png" {
            if images.len() >= MAX_IMAGE_BLOCKS {
                entry.insert(
                    "thumbnail".into(),
                    json!(format!(
                        "skipped: more than {MAX_IMAGE_BLOCKS} images, open the path"
                    )),
                );
            } else {
                let path = rec.path.clone();
                match tokio::task::spawn_blocking(move || thumbnail(&path, max_side)).await {
                    Ok(Ok(png)) => {
                        entry.insert("image_block".into(), json!(images.len()));
                        images.push(STANDARD.encode(png));
                    }
                    Ok(Err(e)) => {
                        entry.insert("thumbnail".into(), json!(format!("unavailable: {e}")));
                    }
                    Err(e) => {
                        entry.insert("thumbnail".into(), json!(format!("unavailable: {e}")));
                    }
                }
            }
        } else if thumbnails && rec.mime.starts_with("image/") {
            entry.insert(
                "thumbnail".into(),
                json!("not provided for this image type; open the path"),
            );
        }
        listing.push(Value::Object(entry));
    }
    let mut reply = Reply::json(&json!({"job_id": job, "max_side": max_side, "outputs": listing}));
    for png in images {
        reply = reply.image(png, "image/png");
    }
    Ok(reply)
}

pub async fn get_outputs(c: &Call<'_>, a: Option<Map<String, Value>>) -> ToolResult {
    let a: args::GetOutputs = parse("get_outputs", a)?;
    outputs_reply(
        c,
        JobId(a.job_id),
        a.thumbnails.unwrap_or(true),
        a.max_side.unwrap_or(DEFAULT_MAX_SIDE),
    )
    .await
}
