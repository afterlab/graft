//! Writes a folder of sample outputs in the documented layout: PNGs with the `graft.manifest` and
//! `graft.graph` iTXt chunks, a `.graft-manifest.json` sidecar next to each file, a plain PNG
//! without any manifest, a PNG with transparency, and a non-image `File<audio/wav>` output.
//!
//! `cargo run -p graft-ui --example viewer_samples -- --out DIR [--base IMAGE.png]...`
//!
//! Each `--base` image becomes one output; the runs differ the way real runs do (sampler,
//! scheduler, steps, guidance, seed, a LoRA), so compare and manifest diff have something to show.
//! Without `--base` the pictures are procedural. Model names are placeholders.

use graft_engine::RunManifest;
use graft_ui::viewer::{png_meta, sidecar_of};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

struct Variant {
    sampler: &'static str,
    scheduler: &'static str,
    steps: u32,
    cfg: f64,
    seed: u64,
    lora: Option<(&'static str, f64)>,
    plugin_version: &'static str,
}

const VARIANTS: [Variant; 5] = [
    Variant {
        sampler: "euler",
        scheduler: "normal",
        steps: 28,
        cfg: 6.5,
        seed: 1_234_567,
        lora: None,
        plugin_version: "0.1.0",
    },
    Variant {
        sampler: "dpmpp_2m",
        scheduler: "karras",
        steps: 28,
        cfg: 6.5,
        seed: 1_234_567,
        lora: None,
        plugin_version: "0.1.0",
    },
    Variant {
        sampler: "dpmpp_2m_sde",
        scheduler: "karras",
        steps: 28,
        cfg: 6.5,
        seed: 1_234_567,
        lora: None,
        plugin_version: "0.1.0",
    },
    Variant {
        sampler: "dpmpp_2m",
        scheduler: "karras",
        steps: 40,
        cfg: 7.5,
        seed: 1_234_567,
        lora: Some(("detail-lora.safetensors", 0.6)),
        plugin_version: "0.1.1",
    },
    Variant {
        sampler: "euler",
        scheduler: "normal",
        steps: 28,
        cfg: 6.5,
        seed: 7_654_321,
        lora: None,
        plugin_version: "0.1.0",
    },
];

/// A stable hex digest stand-in (placeholder hashes, not a cryptographic hash).
fn fake_hash(text: &str) -> String {
    let mut state = 0xcbf2_9ce4_8422_2325u64;
    let mut out = String::new();
    for round in 0..4u64 {
        for b in text.bytes().chain(round.to_le_bytes()) {
            state = (state ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        out.push_str(&format!("{state:016x}"));
    }
    out
}

fn graph(v: &Variant, size: (u32, u32)) -> Value {
    let mut nodes = json!({
        "n_ckpt": { "type": "graft.core@1.0/LoadCheckpoint", "inputs": { "ckpt": { "value": { "name": "sdxl-base.safetensors", "kind": "checkpoint", "arch": "sdxl" } } } },
        "n_pos": { "type": "graft.core@1.0/TextEncode", "inputs": { "clip": { "from": "n_ckpt:clip" }, "text": { "value": "a quiet harbour town at dusk, warm lamps, long exposure" } } },
        "n_neg": { "type": "graft.core@1.0/TextEncode", "inputs": { "clip": { "from": "n_ckpt:clip" }, "text": { "value": "blurry, low quality" } } },
        "n_latent": { "type": "graft.core@1.0/EmptyLatent", "inputs": { "width": { "value": size.0 }, "height": { "value": size.1 } } },
        "n_samp": { "type": "graft.core@1.0/Sampler", "title": "Base pass", "inputs": {
            "model": { "from": "n_ckpt:model" }, "positive": { "from": "n_pos:conditioning" }, "negative": { "from": "n_neg:conditioning" },
            "latent": { "from": "n_latent:latent" }, "seed": { "value": { "mode": "fixed", "value": v.seed } },
            "steps": { "value": v.steps }, "cfg": { "value": v.cfg }, "sampler": { "value": v.sampler }, "scheduler": { "value": v.scheduler } } },
        "n_dec": { "type": "graft.core@1.0/VAEDecode", "inputs": { "latent": { "from": "n_samp:latent" }, "vae": { "from": "n_ckpt:vae" } } },
        "n_save": { "type": "graft.core@1.0/SaveImage", "inputs": { "images": { "from": "n_dec:image" } } }
    });
    if let Some((name, weight)) = v.lora {
        nodes["n_lora"] = json!({ "type": "graft.core@1.0/LoadLora", "inputs": {
            "model": { "from": "n_ckpt:model" }, "lora": { "value": { "name": name, "kind": "lora", "arch": "sdxl" } }, "weight": { "value": weight } } });
        nodes["n_samp"]["inputs"]["model"] = json!({ "from": "n_lora:model" });
    }
    json!({ "format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-00000000a600",
            "meta": { "title": "Harbour at dusk" }, "nodes": nodes })
}

fn manifest(v: &Variant, graph: &Value, file: &str, job: &str, total_ms: u64) -> RunManifest {
    let mut models = vec![
        json!({ "sha256": fake_hash("sdxl-base"), "name": "sdxl-base.safetensors", "kind": "checkpoint", "arch": "sdxl" }),
    ];
    if let Some((name, _)) = v.lora {
        models.push(
            json!({ "sha256": fake_hash(name), "name": name, "kind": "lora", "arch": "sdxl" }),
        );
    }
    let value = json!({
        "format": "graft.manifest", "version": 1, "job": job, "created": "2026-12-12T10:00:00Z",
        "app": { "version": "0.1.0", "os": "linux" }, "graph": graph,
        "seeds": { "n_samp": v.seed }, "models": models,
        "plugins": [{ "name": "graft.core", "version": v.plugin_version, "manifest_hash": fake_hash("core-manifest"), "code_hash": fake_hash(v.plugin_version) }],
        "workers": [{ "env": "core", "python": "3.13", "torch": "2.x", "device": "sample-gpu", "lock_hash": fake_hash("lock") }],
        "outputs": [{ "node": "n_save", "port": "images", "index": 0, "file": file, "sha256": fake_hash(file) }],
        "timings": { "total_ms": total_ms, "nodes": { "n_samp": total_ms - 400, "n_dec": 180, "n_save": 12 } },
        "cache": { "hits": 2, "misses": 5 }
    });
    serde_json::from_value(value).expect("the sample manifest follows the documented format")
}

/// A procedural picture: a seeded plasma, so different seeds look different.
fn procedural(seed: u64, (w, h): (u32, u32)) -> Vec<u8> {
    let phase = (seed % 97) as f32 / 97.0 * std::f32::consts::TAU;
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
            let a = (u * 7.0 + phase).sin() + (v * 5.0 - phase).cos() + ((u + v) * 9.0).sin() * 0.5;
            out.extend([
                (128.0 + 90.0 * a.sin()) as u8,
                (128.0 + 90.0 * (a + 2.1).sin()) as u8,
                (128.0 + 90.0 * (a + 4.2).sin()) as u8,
            ]);
        }
    }
    out
}

fn write_output(
    dir: &Path,
    name: &str,
    size: (u32, u32),
    color: png::ColorType,
    pixels: &[u8],
    v: &Variant,
    job: &str,
) -> std::io::Result<()> {
    let graph = graph(v, size);
    let m = manifest(v, &graph, name, job, 5200 + u64::from(v.steps) * 40);
    let text = serde_json::to_string_pretty(&m).expect("manifest serialises");
    let path = dir.join(name);
    png_meta::write_png_with_meta(
        &path,
        size,
        color,
        pixels,
        &text,
        &serde_json::to_string(&graph).expect("graph serialises"),
    )?;
    fs::write(sidecar_of(&path), text)
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = args
        .iter()
        .position(|a| a == "--out")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            eprintln!("viewer_samples: --out DIR is required");
            std::process::exit(2)
        });
    let bases: Vec<&String> = args
        .iter()
        .enumerate()
        .filter(|(i, a)| *a == "--base" && args.get(i + 1).is_some())
        .map(|(i, _)| &args[i + 1])
        .collect();
    fs::create_dir_all(&out)?;
    let count = if bases.is_empty() {
        VARIANTS.len()
    } else {
        bases.len().min(VARIANTS.len())
    };
    for (i, v) in VARIANTS.iter().take(count).enumerate() {
        let name = format!("harbour-{i:02}-{}-{}.png", v.sampler, v.scheduler);
        let (size, pixels) = match bases.get(i) {
            Some(base) => {
                let img = image::open(base).expect("base image decodes").into_rgb8();
                ((img.width(), img.height()), img.into_raw())
            }
            None => ((768, 512), procedural(v.seed + i as u64, (768, 512))),
        };
        write_output(
            &out,
            &name,
            size,
            png::ColorType::Rgb,
            &pixels,
            v,
            &format!("j{:032x}", 0xa600 + i),
        )?;
        println!("wrote {name}");
    }
    // A picture with transparency (checkerboard under it in the viewer).
    let size = (512, 320);
    let mut rgba = Vec::new();
    for y in 0..size.1 {
        for x in 0..size.0 {
            let (dx, dy) = (x as f32 - 256.0, y as f32 - 160.0);
            let inside = (dx * dx / 40000.0 + dy * dy / 14400.0) < 1.0;
            rgba.extend([
                230,
                (x * 255 / size.0) as u8,
                90,
                if inside { 255 } else { 0 },
            ]);
        }
    }
    write_output(
        &out,
        "badge-alpha.png",
        size,
        png::ColorType::Rgba,
        &rgba,
        &VARIANTS[0],
        "j000000000000000000000000000a6ff",
    )?;
    // A PNG from elsewhere: no manifest of any kind.
    let plain = procedural(5, (640, 400));
    let file = fs::File::create(out.join("plain-no-manifest.png"))?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), 640, 400);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .write_header()
        .and_then(|mut w| w.write_image_data(&plain))
        .map_err(std::io::Error::other)?;
    // A WAV tone with a sidecar: an output type the app has no viewer for.
    let samples: Vec<u8> = (0..16_000u32)
        .flat_map(|n| (((n as f32 * 0.05).sin() * 8000.0) as i16).to_le_bytes())
        .collect();
    let mut wav = Vec::new();
    wav.extend(b"RIFF");
    wav.extend((36 + samples.len() as u32).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(
        [
            16u32.to_le_bytes().as_slice(),
            &1u16.to_le_bytes(),
            &1u16.to_le_bytes(),
            &16_000u32.to_le_bytes(),
            &32_000u32.to_le_bytes(),
            &2u16.to_le_bytes(),
            &16u16.to_le_bytes(),
        ]
        .concat(),
    );
    wav.extend(b"data");
    wav.extend((samples.len() as u32).to_le_bytes());
    wav.extend(samples);
    fs::write(out.join("tone.wav"), wav)?;
    let wav_manifest = manifest(
        &VARIANTS[0],
        &graph(&VARIANTS[0], (1, 1)),
        "tone.wav",
        "j000000000000000000000000000a6fe",
        900,
    );
    fs::write(
        sidecar_of(&out.join("tone.wav")),
        serde_json::to_string_pretty(&wav_manifest).expect("manifest serialises"),
    )?;
    println!("wrote badge-alpha.png, plain-no-manifest.png, tone.wav");
    Ok(())
}
