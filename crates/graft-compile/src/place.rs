//! Step 10: placement. Rust nodes run in-process; Python nodes go to the worker of their plugin's
//! environment. The highest-priority implementation available on this platform wins; declared worker
//! kinds without a runtime (native, WSL2, ComfyUI-compatible) are never chosen.

use crate::check::Typed;
use crate::flat::{FIn, FNode, Flat, Idx};
use crate::{Ctx, ExecTarget, ResolvedResources};
use graft_types::*;
use std::collections::BTreeSet;

fn platform() -> Platform {
    if cfg!(windows) {
        Platform::Windows
    } else if cfg!(target_os = "macos") {
        Platform::Macos
    } else {
        Platform::Linux
    }
}

pub(crate) fn target(cx: &Ctx<'_>, n: &FNode) -> Result<ExecTarget, String> {
    let here = platform();
    let mut impls: Vec<&ImplSpec> = n
        .spec
        .implementations
        .iter()
        .filter(|s| s.platforms.is_empty() || s.platforms.contains(&here))
        .collect();
    impls.sort_by_key(|s| std::cmp::Reverse(s.priority));
    for s in impls {
        match s.worker {
            WorkerKind::Rust => {
                return Ok(ExecTarget::Rust {
                    entry: s.entry.clone(),
                });
            }
            WorkerKind::Python => {
                if let Some(env) = cx.opts.environments.get(&n.plugin) {
                    return Ok(ExecTarget::Worker {
                        env: env.clone(),
                        kind: WorkerKind::Python,
                        entry: s.entry.clone(),
                    });
                }
            }
            _ => {}
        }
    }
    Err(format!(
        "{} has no implementation that can run here (plugin {} has no environment for it)",
        n.spec.title, n.plugin
    ))
}

/// Device and chain from the spec; the model files of the ports it declares as models (direct model
/// files and the files behind model handles), with their total size.
pub(crate) fn resources(cx: &Ctx<'_>, flat: &Flat, t: &Typed, i: Idx) -> ResolvedResources {
    let n = &flat.nodes[i];
    let r = &n.spec.resources;
    let mut models = BTreeSet::new();
    for (_, v) in n
        .inputs
        .iter()
        .filter(|(p, _)| r.models.iter().any(|m| m.as_str() == p.base()))
    {
        match v {
            FIn::Const(value) => {
                let m = serde_json::from_value::<ModelRef>(value.clone()).ok();
                models.extend(m.and_then(|m| cx.model(&m)).map(|m| m.sha256));
            }
            linked => models.extend(t.models_in(flat, linked).into_iter().flatten().cloned()),
        }
    }
    let model_bytes = models.iter().filter_map(|m| t.sizes.get(m)).sum();
    ResolvedResources {
        device: r.device,
        models: models.into_iter().collect(),
        model_bytes,
        vram_hint_mb: r.vram_hint_mb,
        chain: r.chain,
    }
}
