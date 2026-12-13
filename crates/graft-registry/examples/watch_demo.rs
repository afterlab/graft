//! Folder watcher and decoder-only VAE detection on synthetic files. Writes tiny safetensors files
//! (zero-filled tensors with the real key names and shapes) into a scratch folder that the registry
//! watches as a flat root, and prints how each arrival, change and removal shows up: detection,
//! capabilities, hashing and the rule that matched.
//!
//! `cargo run -p graft-registry --example watch_demo -- <scratch dir>`

use graft_registry::{ModelEntry, ModelQuery, ModelRegistry, ModelRoot, RootLayout};
use std::{
    fs,
    path::Path,
    sync::mpsc,
    time::{Duration, Instant},
};

type Tensor<'a> = (&'a str, &'a str, &'a [u64]);

fn main() {
    let dir = std::env::args()
        .nth(1)
        .expect("usage: watch_demo <scratch dir>");
    let root = Path::new(&dir).join("models");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&root).expect("create scratch root");

    let registry = ModelRegistry::open(
        vec![ModelRoot {
            path: root.clone(),
            layout: RootLayout::Flat,
            read_only: false,
        }],
        Path::new(&dir).join("index.json"),
    )
    .expect("open");
    let first = registry.scan().expect("scan");
    println!("initial scan of the empty root: {} files", first.files);

    let (tx, rx) = mpsc::channel();
    let _watcher = registry
        .watch(Duration::from_millis(300), move |report| {
            tx.send(report).expect("main is waiting")
        })
        .expect("watch");

    let full_vae: Vec<Tensor> = vec![
        ("decoder.conv_in.weight", "F16", &[512, 4, 3, 3]),
        ("post_quant_conv.weight", "F16", &[4, 4, 1, 1]),
        ("encoder.conv_in.weight", "F16", &[128, 3, 3, 3]),
        ("encoder.conv_out.weight", "F16", &[8, 512, 3, 3]),
        ("quant_conv.weight", "F16", &[8, 8, 1, 1]),
    ];
    let no_encoder: Vec<Tensor> = full_vae
        .iter()
        .filter(|t| !t.0.starts_with("encoder.") && !t.0.starts_with("quant"))
        .cloned()
        .collect();
    let no_quant: Vec<Tensor> = full_vae
        .iter()
        .filter(|t| !t.0.starts_with("quant_conv"))
        .cloned()
        .collect();
    let flux_ae: Vec<Tensor> = vec![
        ("decoder.conv_in.weight", "F32", &[512, 16, 3, 3]),
        ("encoder.conv_out.weight", "F32", &[32, 512, 3, 3]),
    ];

    step(
        &registry,
        &rx,
        "a full SD-family VAE arrives",
        &root,
        "vae-full.safetensors",
        Some(&full_vae),
    );
    step(
        &registry,
        &rx,
        "a decoder-only VAE (no encoder.* keys) arrives",
        &root,
        "vae-decoder-only.safetensors",
        Some(&no_encoder),
    );
    step(
        &registry,
        &rx,
        "a VAE with encoder.* but no quant_conv.* arrives",
        &root,
        "vae-encoder-no-quant.safetensors",
        Some(&no_quant),
    );
    step(
        &registry,
        &rx,
        "a FLUX autoencoder (16 channels, no quant conv by design) arrives",
        &root,
        "ae-flux.safetensors",
        Some(&flux_ae),
    );
    let no_quants: Vec<Tensor> = full_vae
        .iter()
        .filter(|t| !t.0.contains("quant_conv"))
        .cloned()
        .collect();
    step(
        &registry,
        &rx,
        "an SD-family VAE with encoder.* and no quant convs at all arrives",
        &root,
        "vae-no-quant-convs.safetensors",
        Some(&no_quants),
    );
    // A download cut short: the header promises more data than the file holds.
    let cut = root.join("cut-short.safetensors");
    fs::write(
        &cut,
        [
            &900u64.to_le_bytes()[..],
            br#"{"x":{"dtype":"F16","shape":[512,512],"data_offsets":[0,524288]}}"#,
            &[0u8; 16],
        ]
        .concat(),
    )
    .expect("write");
    wait_update(&rx, "a truncated download arrives");
    show(&registry);
    step(
        &registry,
        &rx,
        "the full VAE is replaced by a different file (same name)",
        &root,
        "vae-full.safetensors",
        Some(&no_quant),
    );
    fs::remove_file(root.join("vae-decoder-only.safetensors")).expect("remove");
    wait_update(&rx, "a file is deleted");
    show(&registry);
    fs::write(root.join(".hidden.safetensors"), b"ignored").expect("write");
    fs::write(root.join("notes.txt"), b"ignored").expect("write");
    println!(
        "\nhidden files and non-model files cause no update: {}",
        rx.recv_timeout(Duration::from_secs(2)).is_err()
    );
}

fn step(
    registry: &ModelRegistry,
    rx: &mpsc::Receiver<graft_registry::ScanReport>,
    what: &str,
    root: &Path,
    name: &str,
    tensors: Option<&[Tensor]>,
) {
    write_safetensors(&root.join(name), tensors.unwrap_or_default());
    wait_update(rx, what);
    show(registry);
}

fn wait_update(rx: &mpsc::Receiver<graft_registry::ScanReport>, what: &str) {
    let report = rx
        .recv_timeout(Duration::from_secs(10))
        .expect("the watcher reported nothing");
    println!(
        "\n== {what}: watcher scan -> {} files, {} new, {} changed, {} removed",
        report.files, report.new, report.changed, report.removed
    );
}

/// The background hashing run starts with the scan; wait for it, then print every entry.
fn show(registry: &ModelRegistry) {
    let start = Instant::now();
    while registry
        .list(&ModelQuery::default())
        .iter()
        .any(|e| e.sha256.is_none() && e.detected.rule != "header unreadable")
        && start.elapsed() < Duration::from_secs(10)
    {
        std::thread::sleep(Duration::from_millis(50));
    }
    for e in registry.list(&ModelQuery::default()) {
        print_entry(&e);
    }
}

fn print_entry(e: &ModelEntry) {
    let d = &e.detected;
    println!(
        "  {:<28} kind={} arch={} caps=[{}] sha256={}\n      rule: {}{}",
        e.name,
        d.kind,
        d.arch.as_ref().map_or("-".into(), |a| a.to_string()),
        d.capabilities.join(","),
        e.sha256
            .as_ref()
            .map_or("-".into(), |h| h.as_str()[..12].to_string()),
        d.rule,
        d.unsupported
            .as_ref()
            .map_or(String::new(), |u| format!("\n      UNSUPPORTED: {u}"))
    );
}

fn write_safetensors(path: &Path, tensors: &[Tensor]) {
    let mut offset = 0u64;
    let mut header = serde_json::Map::new();
    for (name, dtype, shape) in tensors {
        let bytes = shape.iter().product::<u64>() * if *dtype == "F32" { 4 } else { 2 };
        header.insert((*name).into(), serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes] }));
        offset += bytes;
    }
    let json = serde_json::to_vec(&header).expect("header");
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend(json);
    out.resize(out.len() + offset as usize, 0);
    fs::write(path, out).expect("write safetensors");
}
