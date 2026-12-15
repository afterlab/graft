//! The Pick node (`graft.std` Pick, entry [`graft_std::PICK`]): a human choice in the middle of a run, without
//! suspending the engine. Its candidates (an image batch) are written as preview PNGs and shown on the node's
//! card. With nothing picked the run stops there: Pick and every node that reads it are skipped, the rest of the
//! graph finishes. Picking candidates (their numbers in the `pick` input) and running again continues from the
//! run cache: everything upstream is a cache hit and Pick passes the picked frames on as a smaller batch.

use super::{Fail, Instance, Outs};
use crate::{
    outputs,
    value::{Ident, Val, Value, sub_ident},
};
use graft_compile::PlanNode;
use graft_protocol::{ValueMeta, ValueRepr};
use graft_types::{ConstValue, FileRef, PortName, Type};
use graft_workers::{HostData, HostTensor, HostValue, TensorBundle};
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

const IMAGES: &str = "images";
const PICK: &str = "pick";
const IMAGE: &str = "image";
const CANDIDATES: &str = "candidates";
/// The tensor an image bundle carries (`[batch, height, width, channels]`, the worker's image codec).
const TENSOR: &str = "image";

/// Candidate numbers (1 = the first) from text such as `3`, `2, 5` or `1-3`, in the order written;
/// empty text is no pick.
pub(crate) fn parse_picks(text: &str, count: usize) -> Result<Vec<usize>, String> {
    let mut picks = Vec::new();
    for part in text
        .split([',', ' ', ';'])
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        let num = |s: &str| {
            s.trim()
                .parse::<usize>()
                .map_err(|_| format!("\"{part}\" is not a candidate number"))
        };
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (num(a)?, num(b)?),
            None => (num(part)?, num(part)?),
        };
        for n in if a <= b { a..=b } else { b..=a } {
            if n == 0 || n > count {
                return Err(format!(
                    "candidate {n} does not exist (there are {count}, numbered from 1)"
                ));
            }
            if !picks.contains(&(n - 1)) {
                picks.push(n - 1);
            }
        }
    }
    Ok(picks)
}

/// The image batch on the host: a disk-cache bundle as it is, a worker's resident image exported.
async fn host_images(inst: &Instance, v: &Value, path: &str) -> Result<Arc<HostValue>, Fail> {
    let job = &inst.job;
    match &v.v {
        Val::Host(h) => Ok(h.clone()),
        Val::Worker { env, desc, .. } => match &desc.repr {
            ValueRepr::Resident { id, worker, .. } => {
                let h = job
                    .rt
                    .live_handle(env)
                    .filter(|h| h.worker_id() == worker)
                    .ok_or_else(|| {
                        Fail::error(
                            path,
                            "internal",
                            "the worker that made the candidates stopped",
                        )
                    })?;
                let (host, _) = h.export_auto(*id).await.map_err(|e| {
                    Fail::error(
                        path,
                        "internal",
                        format!("could not read the candidates: {e}"),
                    )
                })?;
                Ok(Arc::new(host))
            }
            _ => Err(Fail::error(
                path,
                "invalid_input",
                "Pick reads an image batch; this input is not one",
            )),
        },
        _ => Err(Fail::error(
            path,
            "invalid_input",
            "Pick reads an image batch; wire one into its images input",
        )),
    }
}

/// The batch layout of an image tensor: (batch, height, width, channels, bytes per element).
fn layout(t: &HostTensor) -> Result<(usize, usize, usize, usize, usize), String> {
    let elem = match t.dtype.as_str() {
        "F32" => 4,
        "F16" | "BF16" => 2,
        "U8" => 1,
        other => return Err(format!("image tensors of type {other} are not supported")),
    };
    let s: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
    let (b, h, w, c) = match s.as_slice() {
        [b, h, w, c] => (*b, *h, *w, *c),
        [h, w, c] => (1, *h, *w, *c),
        _ => {
            return Err(format!(
                "an image tensor has 3 or 4 dimensions, not {}",
                s.len()
            ));
        }
    };
    if !matches!(c, 1 | 3 | 4) {
        return Err(format!("an image has 1, 3 or 4 channels, not {c}"));
    }
    if t.data.len() != b * h * w * c * elem {
        return Err("the image tensor's bytes do not match its shape".into());
    }
    Ok((b, h, w, c, elem))
}

/// One element as a 0..=255 byte.
fn to_u8(dtype: &str, b: &[u8]) -> u8 {
    let f = match dtype {
        "F32" => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        "BF16" => f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16),
        "F16" => f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        _ => return b[0],
    };
    if f.is_nan() {
        0
    } else {
        (f.clamp(0.0, 1.0) * 255.0).round() as u8
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x3ff) as f32;
    sign * match exp {
        0 => frac * 2f32.powi(-24),
        0x1f => {
            if frac == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        e => (1.0 + frac / 1024.0) * 2f32.powi(e as i32 - 15),
    }
}

/// Frame `i` of the batch as an 8-bit PNG at `to`.
fn write_png(t: &HostTensor, i: usize, to: &std::path::Path) -> Result<(), String> {
    let (_, h, w, c, elem) = layout(t)?;
    let frame = h * w * c * elem;
    let bytes = &t.data[i * frame..(i + 1) * frame];
    let pixels: Vec<u8> = bytes
        .chunks_exact(elem)
        .map(|b| to_u8(&t.dtype, b))
        .collect();
    let file = std::fs::File::create(to).map_err(|e| format!("{}: {e}", to.display()))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
    enc.set_color(match c {
        1 => png::ColorType::Grayscale,
        3 => png::ColorType::Rgb,
        _ => png::ColorType::Rgba,
    });
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut wr = enc.write_header().map_err(|e| e.to_string())?;
    wr.write_image_data(&pixels).map_err(|e| e.to_string())?;
    wr.finish().map_err(|e| e.to_string())
}

/// The picked frames, in pick order, as one batch.
fn slice(t: &HostTensor, picks: &[usize]) -> Result<HostTensor, String> {
    let (_, h, w, c, elem) = layout(t)?;
    let frame = h * w * c * elem;
    let mut data = Vec::with_capacity(frame * picks.len());
    for &i in picks {
        data.extend_from_slice(&t.data[i * frame..(i + 1) * frame]);
    }
    Ok(HostTensor {
        name: t.name.clone(),
        dtype: t.dtype.clone(),
        shape: vec![picks.len() as u64, h as u64, w as u64, c as u64],
        data,
    })
}

pub(crate) async fn run(
    inst: &Arc<Instance>,
    n: &PlanNode,
    inputs: BTreeMap<PortName, Value>,
    path: &str,
    ident: Ident,
) -> Result<Outs, Fail> {
    let job = inst.job.clone();
    let images = inputs
        .get(&PortName::new(IMAGES))
        .ok_or_else(|| Fail::error(path, "invalid_input", "Pick has no candidates wired in"))?;
    let text = match inputs.get(&PortName::new(PICK)).and_then(Value::as_const) {
        Some(ConstValue::String(s)) => s.clone(),
        Some(ConstValue::Int(i)) => i.to_string(),
        _ => String::new(),
    };
    let host = host_images(inst, images, path).await?;
    let HostData::Bundle(bundle) = &host.data else {
        return Err(Fail::error(
            path,
            "invalid_input",
            "Pick reads an image batch",
        ));
    };
    let tensor = bundle
        .tensors
        .iter()
        .find(|t| t.name == TENSOR)
        .cloned()
        .ok_or_else(|| Fail::error(path, "invalid_input", "Pick reads an image batch"))?;
    let (count, h, w, c, _) = layout(&tensor).map_err(|m| Fail::error(path, "invalid_input", m))?;
    let picks = parse_picks(&text, count).map_err(|m| Fail::error(path, "invalid_input", m))?;

    // The candidates as preview files in the job's folder, one per frame.
    let dir = job.temp_dir();
    let safe: String = path
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let files: Vec<PathBuf> = (0..count)
        .map(|i| dir.join(format!("pick-{safe}-{:02}.png", i + 1)))
        .collect();
    let (t2, files2, picks2) = (tensor.clone(), files.clone(), picks.clone());
    let made = tokio::task::spawn_blocking(move || -> Result<Option<HostTensor>, String> {
        std::fs::create_dir_all(files2[0].parent().unwrap_or(std::path::Path::new(".")))
            .map_err(|e| e.to_string())?;
        for (i, f) in files2.iter().enumerate() {
            write_png(&t2, i, f)?;
        }
        if picks2.is_empty() {
            Ok(None)
        } else {
            slice(&t2, &picks2).map(Some)
        }
    })
    .await
    .map_err(|e| Fail::error(path, "internal", format!("Pick panicked: {e}")))?
    .map_err(|m| Fail::error(path, "internal", m))?;
    let candidates = Value {
        v: Val::List(
            files
                .iter()
                .enumerate()
                .map(|(i, f)| Value {
                    v: Val::Const(ConstValue::File(FileRef {
                        path: f.to_string_lossy().into_owned(),
                        sha256: None,
                    })),
                    id: sub_ident(&ident, CANDIDATES, i as u64),
                })
                .collect(),
        ),
        id: sub_ident(&ident, CANDIDATES, u64::MAX),
    };
    let mut outs = Outs::new();
    outs.insert(PortName::new(CANDIDATES), candidates);
    let Some(picked) = made else {
        // Nothing picked: show the candidates and stop this branch of the run here.
        outputs::record(&job, n, path, &outs, true, inst.element());
        job.node_info(
            path,
            serde_json::json!({"kind": "pick", "waiting": true, "candidates": count}),
        );
        job.log(
            "info",
            path,
            format!(
                "Pick: {count} candidates; pick one (their numbers in Pick, 1 = the first) and run again"
            ),
        );
        return Err(Fail::Skipped);
    };
    job.node_info(
        path,
        serde_json::json!({"kind": "pick", "waiting": false, "candidates": count, "picked": picks.iter().map(|i| i + 1).collect::<Vec<_>>()}),
    );
    let value = HostValue {
        ty: Type::Image,
        meta: ValueMeta::Image {
            batch: picks.len() as u32,
            height: h as u32,
            width: w as u32,
            channels: c as u32,
        },
        data: HostData::Bundle(TensorBundle {
            tensors: vec![picked],
            meta: bundle.meta.clone(),
        }),
    };
    outs.insert(
        PortName::new(IMAGE),
        Value {
            v: Val::Host(Arc::new(value)),
            id: sub_ident(&ident, IMAGE, 0),
        },
    );
    Ok(outs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_and_slices() {
        assert_eq!(parse_picks("", 4).unwrap(), Vec::<usize>::new());
        assert_eq!(parse_picks("3", 4).unwrap(), vec![2]);
        assert_eq!(parse_picks("2, 4 1", 4).unwrap(), vec![1, 3, 0]);
        assert_eq!(parse_picks("1-3,2", 4).unwrap(), vec![0, 1, 2]);
        assert!(parse_picks("5", 4).is_err());
        assert!(parse_picks("0", 4).is_err());
        assert!(parse_picks("x", 4).is_err());
        // 3 frames of 2x1 RGB F32, frame k filled with k / 2.
        let data: Vec<u8> = (0..3)
            .flat_map(|k| std::iter::repeat_n(k as f32 / 2.0, 6))
            .flat_map(f32::to_le_bytes)
            .collect();
        let t = HostTensor {
            name: TENSOR.into(),
            dtype: "F32".into(),
            shape: vec![3, 1, 2, 3],
            data,
        };
        let s = slice(&t, &[2, 0]).unwrap();
        assert_eq!(s.shape, vec![2, 1, 2, 3]);
        assert_eq!(f32::from_le_bytes(s.data[0..4].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(s.data[24..28].try_into().unwrap()), 0.0);
        let dir = std::env::temp_dir().join(format!("pick-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("c.png");
        write_png(&t, 1, &f).unwrap();
        let dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(&f).unwrap()));
        let mut r = dec.read_info().unwrap();
        let mut buf = vec![0; r.output_buffer_size().unwrap()];
        let info = r.next_frame(&mut buf).unwrap();
        assert_eq!((info.width, info.height), (2, 1));
        assert_eq!(&buf[..info.buffer_size()], &[128u8; 6]);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(to_u8("BF16", &0x3f80u16.to_le_bytes()), 255);
        std::fs::remove_dir_all(&dir).ok();
    }
}
