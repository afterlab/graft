//! `get_outputs`: image thumbnails as MCP image blocks, everything else by path.

use crate::{
    args::{self, parse},
    call::Call,
    reply::{Reply, ToolResult},
    results::{Marked, Output, Outputs},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use graft_core::{JobId, OutputMark, OutputQuery};
use image::{ImageFormat, ImageReader, imageops::FilterType};
use serde_json::{Map, Value};
use std::{io::Cursor, path::Path};

const DEFAULT_MAX_SIDE: u32 = 512;
/// Larger files are returned by path only, so one call never decodes or ships a huge file.
const MAX_THUMBNAIL_SOURCE_BYTES: u64 = 64 * 1024 * 1024;
/// At most this many image blocks per call; the rest are listed with their paths.
const MAX_IMAGE_BLOCKS: usize = 8;

/// A PNG no larger than `max_side` on its longest side (never upscaled).
pub fn thumbnail(path: &Path, max_side: u32) -> Result<Vec<u8>, String> {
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
    let kept = crate::shown::withheld(c, &records).await;
    let mut listing = Vec::with_capacity(records.len());
    let mut images: Vec<String> = Vec::new();
    for (i, rec) in records.iter().enumerate() {
        let mut entry = Output::from(rec);
        if let Some(why) = kept.get(&i) {
            entry.text = None;
            entry.thumbnail = Some(format!("not shown: {why}"));
        } else if rec.removed {
            entry.thumbnail = Some(format!(
                "{}; run the workflow again to make it",
                graft_core::NO_LONGER_KEPT
            ));
        } else if thumbnails && rec.mime == "image/png" {
            if images.len() >= MAX_IMAGE_BLOCKS {
                entry.thumbnail = Some(format!(
                    "skipped: more than {MAX_IMAGE_BLOCKS} images, open the path"
                ));
            } else {
                let path = rec.path.clone();
                match tokio::task::spawn_blocking(move || thumbnail(&path, max_side)).await {
                    Ok(Ok(png)) => {
                        entry.image_block = Some(images.len());
                        c.assets.gave(&rec.path);
                        images.push(STANDARD.encode(png));
                    }
                    Ok(Err(e)) => entry.thumbnail = Some(format!("unavailable: {e}")),
                    Err(e) => entry.thumbnail = Some(format!("unavailable: {e}")),
                }
            }
        } else if thumbnails && rec.mime.starts_with("image/") {
            entry.thumbnail = Some("not provided for this image type; open the path".into());
        }
        listing.push(entry);
    }
    let mut reply = Reply::json(&Outputs {
        job_id: job,
        max_side,
        outputs: listing,
    });
    for png in images {
        reply = reply.image(png, "image/png");
    }
    Ok(reply)
}

pub(crate) async fn list_outputs(c: &Call<'_>, a: Option<Map<String, Value>>) -> ToolResult {
    let a: args::ListOutputs = parse("list_outputs", a)?;
    let all = OutputQuery::default();
    let q = OutputQuery {
        mark: a.mark,
        limit: a.limit.unwrap_or(all.limit),
        query: a.query,
        offset: a.offset,
    };
    Ok(Reply::json(&c.engine.list_outputs(q).await?))
}

pub(crate) async fn mark_outputs(c: &Call<'_>, a: Option<Map<String, Value>>) -> ToolResult {
    let a: args::MarkOutputs = parse("mark_outputs", a)?;
    let mark = match a.mark {
        args::Mark::Keep => Some(OutputMark::Keep),
        args::Mark::Reject => Some(OutputMark::Reject),
        args::Mark::None => None,
    };
    let marked = a.paths.len();
    c.engine.mark_outputs(a.paths, mark).await?;
    Ok(Reply::json(&Marked { marked }))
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
