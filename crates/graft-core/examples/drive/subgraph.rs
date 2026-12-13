//! A plugin subgraph node (`graft.detect@1.0/FaceDetailer`) compiled through the engine facade: root
//! `interface.inputs` with `bind` lists of non-constant types, implicit list mapping inside, optional
//! `sam` and `negative`. Dry compile only (nothing runs). Plugin folders come from
//! `GRAFT_DRIVE_PLUGINS` (a path list) when set, else this checkout's.

use crate::support::*;
use graft_core::*;
use graft_graph::Origin;
use serde_json::{Value, json};

const CORE: &str = "graft.core@1.0";

fn first(engine: &LocalEngine, kind: &str, arch: Option<&str>) -> Option<ModelEntry> {
    let q = ModelQuery {
        kind: Some(kind.into()),
        arch: arch.map(Into::into),
        query: None,
        folder: None,
    };
    engine
        .models()
        .list(&q)
        .into_iter()
        .find(|m| m.detected.unsupported.is_none())
}

fn model_ref(m: &ModelEntry) -> Value {
    json!({"name": m.name, "kind": m.detected.kind, "arch": m.detected.arch})
}

pub async fn subgraph() {
    let mut cfg = config(true);
    if let Some(list) = std::env::var_os("GRAFT_DRIVE_PLUGINS") {
        cfg.plugin_dirs = std::env::split_paths(&list).collect();
    }
    let engine = start(cfg, true);
    engine.scan_models().await.expect("scan");
    let fd: graft_types::NodeTypeRef = "graft.detect@1.0/FaceDetailer".parse().unwrap();
    let Ok(spec) = engine.describe_node(fd.clone()).await else {
        say(
            "FaceDetailer is not installed in these plugin folders (set GRAFT_DRIVE_PLUGINS); skipped",
        );
        for d in engine.registry().diagnostics() {
            say(format!("  plugins: {:?} {}", d.severity, d.message));
        }
        for d in engine.registry().disabled() {
            say(format!(
                "  disabled: {} {}: {}",
                d.name, d.version, d.reason
            ));
        }
        return engine.shutdown().await;
    };
    say(format!(
        "FaceDetailer as a node: inputs {:?}",
        spec.inputs
            .iter()
            .map(|p| format!("{}: {}{}", p.name, p.ty, if p.optional { "?" } else { "" }))
            .collect::<Vec<_>>()
    ));
    say(format!(
        "                        outputs {:?}",
        spec.outputs
            .iter()
            .map(|o| format!("{}: {}", o.name, o.ty))
            .collect::<Vec<_>>()
    ));
    let (Some(ckpt), Some(det)) = (
        first(&engine, "checkpoint", Some("sdxl")),
        first(&engine, "detector", None),
    ) else {
        say("no SDXL checkpoint or detector in the model roots; skipped");
        return engine.shutdown().await;
    };
    let sam = first(&engine, "sam", None);
    say(format!(
        "models: checkpoint, detector{}",
        if sam.is_some() {
            ", sam"
        } else {
            " (no sam file)"
        }
    ));
    for (label, with_sam, with_negative) in [
        ("with sam and negative", true, true),
        ("without sam and negative (both optional)", false, false),
    ] {
        let mut fd_inputs = json!({
            "image": {"from": "n_dec:image"}, "model": {"from": "n_ckpt:model"}, "positive": {"from": "n_pos:conditioning"},
            "vae": {"from": "n_ckpt:vae"}, "detector": {"value": model_ref(&det)}, "denoise": {"value": 0.35},
        });
        if with_negative {
            fd_inputs["negative"] = json!({"from": "n_neg:conditioning"});
        }
        if let (true, Some(s)) = (with_sam, &sam) {
            fd_inputs["sam"] = json!({"value": model_ref(s)});
        }
        let g = graph(
            5,
            "K8 face detailer",
            json!({
                "n_ckpt": {"type": format!("{CORE}/LoadCheckpoint"), "inputs": {"ckpt": {"value": model_ref(&ckpt)}}},
                "n_pos": {"type": format!("{CORE}/TextEncodeSDXL"), "inputs": {"clip": {"from": "n_ckpt:clip"}, "text": {"value": "a portrait"}}},
                "n_neg": {"type": format!("{CORE}/TextEncodeSDXL"), "inputs": {"clip": {"from": "n_ckpt:clip"}, "text": {"value": "blurry"}}},
                "n_lat": {"type": format!("{CORE}/EmptyLatent"), "inputs": {}},
                "n_base": {"type": format!("{CORE}/Sampler"), "inputs": {"model": {"from": "n_ckpt:model"}, "positive": {"from": "n_pos:conditioning"}, "negative": {"from": "n_neg:conditioning"}, "latent": {"from": "n_lat:latent"}, "seed": {"value": {"mode": "fixed", "value": 1}}}},
                "n_dec": {"type": format!("{CORE}/VAEDecode"), "inputs": {"vae": {"from": "n_ckpt:vae"}, "latent": {"from": "n_base:latent"}}},
                "n_fd": {"type": fd.to_string(), "inputs": fd_inputs},
                "n_save": {"type": format!("{CORE}/SaveImage"), "inputs": {"images": {"from": "n_fd:image"}}},
            }),
        );
        say(format!("--- {label}"));
        let diags = engine
            .validate(GraphSource::Graph { graph: g.clone() })
            .await
            .expect("validate");
        say(format!(
            "validate: {} diagnostic(s) {:?}",
            diags.0.len(),
            diags
                .0
                .iter()
                .map(|d| format!("{:?} {} {}", d.severity, d.code, d.message))
                .collect::<Vec<_>>()
        ));
        match engine
            .dry_compile(&run_request(GraphSource::Graph { graph: g }, Origin::Cli))
            .await
        {
            Ok(plan) => {
                let text = plan.render();
                say(format!(
                    "compiled: {} plan line(s); inlined FaceDetailer nodes:",
                    text.lines().count()
                ));
                for line in text.lines().filter(|l| l.contains("n_fd/")) {
                    say(format!("  {line}"));
                }
            }
            Err(CoreError::Invalid { diagnostics }) => say(format!(
                "refused: {:?}",
                diagnostics
                    .0
                    .iter()
                    .map(|d| format!("{} {}", d.code, d.message))
                    .collect::<Vec<_>>()
            )),
            Err(e) => say(format!("error: {e}")),
        }
    }
    engine.shutdown().await;
}
