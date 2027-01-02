//! The memory nodes of `graft.std` (category `utils/memory`): Free VRAM and Unload model. Their specs
//! live here; the engine runs them itself (they talk to the worker pool), so `graft_std::node` has no
//! implementation for their entries.

use super::{input, node, output, with};
use serde_json::{Value, json};

pub const FREE_VRAM: &str = "std.free_vram";
pub const UNLOAD_MODEL: &str = "std.unload_model";

fn type_param(name: &str) -> Value {
    json!({"name": name, "kind": {"type": {}}})
}

/// Never folded, never cached, and transparent for the cache keys downstream.
fn passthrough(mut n: Value) -> Value {
    n["pure"] = json!(false);
    n["cache"] = json!("passthrough");
    n
}

pub(super) fn nodes() -> Vec<Value> {
    let free = node(
        "FreeVRAM",
        "Free VRAM",
        "utils/memory",
        "Passes its value on after freeing VRAM: models not in use (and not kept loaded) leave the GPU, then the GPU cache is \
         emptied. Wire it between stages (decode the FLUX image, Free VRAM, then the SDXL stage). Freed and remaining VRAM go to \
         the log and the node's run info.",
        FREE_VRAM,
        vec![
            with(
                input("value", "T"),
                json!({"link_only": true, "description": "Any value; passed on unchanged."}),
            ),
            with(
                input("mode", "String"),
                json!({
                    "default": "offload",
                    "constraints": {"choices": ["offload", "unload", "trim"]},
                    "widget": {"select": {}},
                    "description": "offload: models move to RAM (quick to bring back). unload: models leave the worker. trim: offload the least recently used models until the target is free."
                }),
            ),
            with(
                input("target_free_gb", "Float"),
                json!({
                    "default": 8.0,
                    "label": "Target Free (GB)",
                    "constraints": {"min": 0.0, "max": 1024.0, "step": 0.5},
                    "widget": {"number": {}},
                    "advanced": true,
                    "description": "trim only: VRAM to have free afterwards."
                }),
            ),
        ],
        vec![output("value", "T")],
    );
    let mut free = passthrough(free);
    free["type_params"] = json!([type_param("T")]);

    let handle = |name: &str, var: &str, label: &str| {
        with(
            input(name, var),
            json!({"optional": true, "link_only": true, "label": label, "description": "A model handle to unload."}),
        )
    };
    let unload = node(
        "UnloadModel",
        "Unload model",
        "utils/memory",
        "Unloads exactly the models wired in (VRAM and RAM) once every other node that uses them has finished, then passes the \
         trigger on. Models kept loaded are unloaded too: this is an explicit request.",
        UNLOAD_MODEL,
        vec![
            with(
                input("trigger", "T"),
                json!({"link_only": true, "description": "Passed on once the models are unloaded; orders what comes next."}),
            ),
            handle("model", "M", "Model"),
            handle("clip", "C", "Text encoder"),
            handle("vae", "V", "VAE"),
            handle("other", "O", "Other"),
        ],
        vec![output("trigger", "T")],
    );
    let mut unload = passthrough(unload);
    unload["type_params"] = json!(["T", "M", "C", "V", "O"].map(type_param));
    // Always part of the run, also when nothing reads its trigger.
    unload["output_node"] = json!(true);
    unload["writes"] = json!("session");
    vec![free, unload]
}
