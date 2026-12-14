//! Scans the configured model roots and prints what the registry detected for every file: kind,
//! architecture, prediction type, dtype, capabilities, adapter, the rule that matched and, for files
//! the prototype cannot run, why. Run it twice: the second run reuses detection and hashes from the
//! persisted index (timings are printed).
//!
//! `cargo run -p graft-registry --example scan -- [--index FILE] [--no-hash] [--root DIR[:flat]]... [--plugins DIR...]`
//!
//! `--plugins` takes plugin folders (each with a `graft-plugin.json`); the model rules they declare are applied
//! after the built-in ones, as the app does, so a plugin family's files are detected too.
//!
//! Roots come from `--root`, else the `[[models.roots]]` of the dev config (`GRAFT_DEV_CONFIG`),
//! else `GRAFT_MODEL_DIRS` (a path list).

use graft_registry::{
    ModelEntry, ModelQuery, ModelRegistry, ModelRoot, PluginModelRule, RootLayout, read_manifest,
};
use std::{collections::BTreeMap, path::PathBuf, sync::atomic::AtomicBool, time::Instant};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut index = None;
    let mut hash = true;
    let mut roots: Vec<ModelRoot> = Vec::new();
    let mut rules: Vec<PluginModelRule> = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--index" => index = it.next().map(PathBuf::from),
            "--no-hash" => hash = false,
            "--root" => {
                let spec = it.next().expect("--root needs a value");
                let (path, layout) = spec
                    .strip_suffix(":flat")
                    .map_or((spec.as_str(), RootLayout::Comfy), |p| {
                        (p, RootLayout::Flat)
                    });
                roots.push(ModelRoot {
                    path: path.into(),
                    layout,
                    read_only: true,
                });
            }
            "--plugins" => {
                // Every following value up to the next flag is a plugin folder.
                while let Some(dir) = it.as_slice().first().filter(|a| !a.starts_with("--")) {
                    let manifest =
                        read_manifest(std::path::Path::new(dir)).expect("read plugin manifest");
                    rules.extend(manifest.model_rules.iter().map(|spec| PluginModelRule {
                        plugin: manifest.name.clone(),
                        spec: spec.clone(),
                    }));
                    it.next();
                }
            }
            other => panic!("unknown argument {other}"),
        }
    }
    if roots.is_empty() {
        roots = configured_roots();
    }
    let index = index.unwrap_or_else(|| {
        PathBuf::from(std::env::var("GRAFT_DATA_DIR").unwrap_or_else(|_| ".graft-dev".into()))
            .join("model-index.json")
    });
    println!("roots: {}   index: {}", roots.len(), index.display());

    let registry = ModelRegistry::open(roots, index).expect("open registry");
    if !rules.is_empty() {
        println!("plugin rules: {}", rules.len());
        registry.set_plugin_rules(rules);
    }
    let before = registry.list(&ModelQuery::default());
    println!(
        "index on disk: {} entries, {} with a hash",
        before.len(),
        before.iter().filter(|e| e.sha256.is_some()).count()
    );

    let t = Instant::now();
    let report = registry.scan().expect("scan");
    println!(
        "scan: {} files ({} new, {} changed, {} removed, {} unreadable) in {:.0} ms; {} still without a hash",
        report.files,
        report.new,
        report.changed,
        report.removed,
        report.unreadable,
        t.elapsed().as_secs_f64() * 1e3,
        report.pending_hash
    );

    if hash {
        let t = Instant::now();
        let cancel = AtomicBool::new(false);
        let h = registry.hash_pending(4, &cancel, &|p| {
            eprintln!(
                "  hashed {}/{} {} ({:.2} GiB, {:.1}s)",
                p.done,
                p.total,
                p.name,
                p.bytes as f64 / 1073741824.0,
                p.elapsed.as_secs_f64()
            )
        });
        let cached = report.files - report.pending_hash;
        println!(
            "hashes: {} reused from the index, {} computed ({:.2} GiB, {} failed) in {:.2} s",
            cached,
            h.hashed,
            h.bytes as f64 / 1073741824.0,
            h.failed,
            t.elapsed().as_secs_f64()
        );
    }

    let entries = registry.list(&ModelQuery::default());
    if let Some(first) = entries.first() {
        let t = Instant::now();
        let again = registry.hash_now(&first.path).expect("hash_now");
        println!(
            "hash_now on an indexed, hashed file: {} in {:.3} ms (cached: {})",
            &again.as_str()[..16],
            t.elapsed().as_secs_f64() * 1e3,
            Some(&again) == first.sha256.as_ref()
        );
        println!(
            "hash_now on a path outside the index: {:?}",
            registry
                .hash_now(std::path::Path::new("/nonexistent/model.safetensors"))
                .map_err(|e| e.to_string())
        );
    }
    println!();
    for e in &entries {
        print_entry(e);
    }
    summary(&entries);
}

fn configured_roots() -> Vec<ModelRoot> {
    if let Ok(path) = std::env::var("GRAFT_DEV_CONFIG") {
        let text = std::fs::read_to_string(&path).expect("read dev config");
        let value: toml::Value = toml::from_str(&text).expect("parse dev config");
        let roots = value
            .get("models")
            .and_then(|m| m.get("roots"))
            .cloned()
            .unwrap_or(toml::Value::Array(vec![]));
        return roots.try_into().expect("models.roots");
    }
    std::env::var_os("GRAFT_MODEL_DIRS")
        .map(|v| {
            std::env::split_paths(&v)
                .map(|path| ModelRoot {
                    path,
                    layout: RootLayout::Comfy,
                    read_only: true,
                })
                .collect()
        })
        .unwrap_or_default()
}

fn print_entry(e: &ModelEntry) {
    let d = &e.detected;
    let opt = |o: &Option<String>| o.clone().unwrap_or_else(|| "-".into());
    println!(
        "{}  [{:?}, {:.2} GiB]",
        e.name,
        e.format,
        e.size as f64 / 1073741824.0
    );
    println!(
        "    kind={} arch={} subtype={} prediction={} dtype={} adapter={} caps=[{}] sha256={}",
        d.kind,
        d.arch.as_ref().map_or("-".into(), |a| a.to_string()),
        opt(&d.subtype),
        opt(&d.prediction),
        opt(&d.dtype),
        opt(&d.adapter),
        d.capabilities.join(","),
        e.sha256
            .as_ref()
            .map_or("pending".into(), |h| h.as_str()[..16].to_string())
    );
    println!("    rule: {}", d.rule);
    if let Some(why) = &d.unsupported {
        println!("    UNSUPPORTED: {why}");
    }
}

fn summary(entries: &[ModelEntry]) {
    let mut by_kind: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for e in entries {
        let c = by_kind.entry(e.detected.kind.as_str()).or_default();
        c.0 += 1;
        c.1 += usize::from(e.detected.unsupported.is_some());
    }
    println!("\nsummary by kind (files, unsupported):");
    for (k, (n, u)) in by_kind {
        println!("  {k:<16} {n:>3} {u:>3}");
    }
    println!("\nVAEs and their encoder capability:");
    for e in entries.iter().filter(|e| e.detected.kind.as_str() == "vae") {
        let enc = e.detected.capabilities.iter().any(|c| c == "encoder");
        println!(
            "  {:<40} arch={} encoder={}",
            e.name,
            e.detected
                .arch
                .as_ref()
                .map_or("-".into(), |a| a.to_string()),
            if enc { "yes" } else { "no" }
        );
    }
    println!("\nnon-SDXL files in checkpoint folders:");
    for e in entries.iter().filter(|e| {
        e.name.starts_with("checkpoints/")
            && e.detected
                .arch
                .as_ref()
                .is_none_or(|a| a.as_str() != "sdxl")
    }) {
        println!(
            "  {:<40} unsupported={}",
            e.name,
            e.detected
                .unsupported
                .as_deref()
                .unwrap_or("NO (listed as supported)")
        );
    }
}
