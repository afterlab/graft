//! The graphs the transcripts run: diagnostic worker nodes, `graft.std` primitives, the demo
//! plugin's side-effect node and viewer, and every region kind the scenarios need.

use graft_graph::GraphDoc;
use serde_json::{Value, json};

const DIAG: &str = "graft.diag@1.0";
const STD: &str = "graft.std@1.0";
const DEMO: &str = "graft.demo@1.0";
const CORE: &str = "graft.core@1.0";

fn doc(id: u32, title: &str, nodes: Value, subgraphs: Value) -> GraphDoc {
    let text = json!({
        "format": "graft.graph", "version": 1,
        "id": format!("0193c6a8-0000-7000-8000-0000000c6{id:03x}"),
        "meta": {"title": title},
        "nodes": nodes, "subgraphs": subgraphs,
    });
    GraphDoc::load(&text.to_string()).unwrap_or_else(|e| panic!("{title}: {e}"))
}

fn node(ty: String, inputs: Value) -> Value {
    json!({"type": ty, "inputs": inputs})
}

fn v(value: Value) -> Value {
    json!({"value": value})
}

fn from(src: &str) -> Value {
    json!({"from": src})
}

fn show(src: &str) -> Value {
    node(format!("{DEMO}/ShowText"), json!({"value": from(src)}))
}

/// A tensor kept resident (disk-cached), saved as PNG, digested in the worker; plus a noise hash.
pub fn cache() -> GraphDoc {
    doc(
        1,
        "K6 cache: tensor source, PNG, digests",
        json!({
            "n_src": node(format!("{DIAG}/TensorSource"), json!({"seed": v(json!(7)), "side": v(json!(256))})),
            "n_save": node(format!("{DIAG}/SavePng"), json!({"image": from("n_src:image")})),
            "n_digest": node(format!("{DIAG}/TensorDigest"), json!({"image": from("n_src:image")})),
            "n_noise": node(format!("{DIAG}/NoiseHash"), json!({"seed": v(json!({"mode": "fixed", "value": 1234})), "batch": v(json!(2)), "channels": v(json!(4)), "height": v(json!(32)), "width": v(json!(32))})),
            "n_show_src": show("n_src:sha256"),
            "n_show_digest": show("n_digest:sha256"),
            "n_show_noise": show("n_noise:hash"),
        }),
        json!({}),
    )
}

/// A large picture from a seed, scaled, then digested: three worker tasks whose results stay in the worker.
pub fn long(seed: usize, side: usize, factor: f64) -> GraphDoc {
    doc(
        22,
        "A long session of large pictures",
        json!({
            "n_src": node(format!("{DIAG}/TensorSource"), json!({"seed": v(json!(seed)), "side": v(json!(side))})),
            "n_scale": node(format!("{CORE}/ImageScale"), json!({"image": from("n_src:image"), "mode": v(json!("by_factor")), "factor": v(json!(factor)), "method": v(json!("bilinear"))})),
            "n_digest": node(format!("{DIAG}/TensorDigest"), json!({"image": from("n_scale:image")})),
            "n_show": show("n_digest:sha256"),
        }),
        json!({}),
    )
}

/// One long diagnostic task (cancel and kill scenarios).
pub fn sleep(seconds: f64, steps: u32) -> GraphDoc {
    doc(
        2,
        "K6 sleep",
        json!({
            "n_sleep": node(format!("{DIAG}/Sleep"), json!({"seconds": v(json!(seconds)), "steps": v(json!(steps))})),
            "n_show": show("n_sleep:elapsed"),
        }),
        json!({}),
    )
}

/// A short task (warms the worker up, and shows it works after a cancel or a crash).
pub fn short(label: &str) -> GraphDoc {
    doc(
        3,
        &format!("K6 short task: {label}"),
        json!({
            "n_sleep": node(format!("{DIAG}/Sleep"), json!({"seconds": v(json!(0.2)), "steps": v(json!(2))})),
            "n_show": show("n_sleep:elapsed"),
        }),
        json!({}),
    )
}

/// A list of constants for `MakeList` (`items.0`, `items.1`, …).
fn items(values: impl IntoIterator<Item = Value>) -> Value {
    Value::Object(
        values
            .into_iter()
            .enumerate()
            .map(|(i, x)| (format!("items.{i}"), v(x)))
            .collect(),
    )
}

/// Two fake models used by every element of a map: a model set per node, two sets in the graph.
/// `first` numbers the prompts (another first prompt gives other map elements, same loaders).
pub fn swap(prompts: usize, first: usize) -> GraphDoc {
    let items = items((first..first + prompts).map(|i| json!(format!("p{i}"))));
    doc(
        4,
        "K6 model sets: a map over prompts using model A and model B",
        json!({
            "n_a": node(format!("{DIAG}/FakeModelLoad"), json!({"name": v(json!("model-A")), "size_mb": v(json!(400)), "load_ms": v(json!(300))})),
            "n_b": node(format!("{DIAG}/FakeModelLoad"), json!({"name": v(json!("model-B")), "size_mb": v(json!(400)), "load_ms": v(json!(300))})),
            "n_list": node(format!("{STD}/MakeList"), items),
            "n_map": {"type": "graft.flow@1.0/Map", "props": {"body": "sg_pair", "over": ["prompt"]},
                      "inputs": {"prompt": from("n_list:list"), "ma": from("n_a:model"), "mb": from("n_b:model")}},
            "n_show": show("n_map:text"),
        }),
        json!({
            "sg_pair": {
                "title": "Use A, then B",
                "inputs": [{"name": "prompt", "type": "String"}, {"name": "ma", "type": "Model<diag>"}, {"name": "mb", "type": "Model<diag>"}],
                "outputs": [{"name": "text", "type": "String", "from": "n_cat:text"}],
                "nodes": {
                    "n_ua": node(format!("{DIAG}/FakeModelUse"), json!({"model": from("$in:ma")})),
                    "n_ub": node(format!("{DIAG}/FakeModelUse"), json!({"model": from("$in:mb")})),
                    "n_cat": node(format!("{STD}/StringConcat"), json!({"parts.0": from("$in:prompt"), "parts.1": from("n_ua:label"), "parts.2": from("n_ub:label"), "separator": v(json!(" | "))})),
                }
            }
        }),
    )
}

/// The side-effect node in a Retry body: the demo plugin's Rust `Notify`, or the diagnostic worker's
/// `EffectWrite` (the worker-side effect path: `Execute.effect` with the idempotency key).
#[derive(Clone, Copy)]
pub enum Effect {
    Notify,
    DiagWrite,
}

/// Retry until the attempt number reaches 2 (checked through a worker node); the body's effect node
/// is a side effect, so only the accepted attempt may run it.
pub fn retry(fx: Effect) -> GraphDoc {
    let (id, title, fx_node, receipts) = match fx {
        Effect::Notify => (
            5,
            "K6 retry with a side effect",
            node(
                format!("{DEMO}/Notify"),
                json!({"text": from("n_noise:hash")}),
            ),
            vec![("receipt", "String")],
        ),
        Effect::DiagWrite => (
            13,
            "K6 retry with a diagnostic effect node",
            node(
                format!("{DIAG}/EffectWrite"),
                json!({"text": from("n_noise:hash")}),
            ),
            vec![
                ("idempotency_key", "String"),
                ("approved", "Bool"),
                ("performed", "Bool"),
            ],
        ),
    };
    let mut outputs = vec![
        json!({"name": "accept", "type": "Bool", "from": "n_ok:result"}),
        json!({"name": "hash", "type": "String", "from": "n_noise:hash"}),
    ];
    let mut nodes = json!({
        "n_retry": {"type": "graft.flow@1.0/Retry", "props": {"body": "sg_try", "on_exhausted": "fail"},
                    "inputs": {"max_attempts": v(json!(5)), "seed": v(json!({"mode": "fixed", "value": 100}))}},
        "n_show_hash": show("n_retry:hash"),
        "n_show_attempts": show("n_retry:attempts"),
    });
    for (port, ty) in receipts {
        outputs.push(json!({"name": port, "type": ty, "from": format!("n_fx:{port}")}));
        nodes[format!("n_show_{port}")] = show(&format!("n_retry:{port}"));
    }
    doc(
        id,
        title,
        nodes,
        json!({
            "sg_try": {
                "title": "Attempt",
                "inputs": [{"name": "attempt", "type": "Int"}, {"name": "seed", "type": "Seed"}],
                "outputs": outputs,
                "nodes": {
                    "n_echo": node(format!("{DIAG}/Echo"), json!({"value": from("$in:attempt")})),
                    "n_ok": node(format!("{STD}/Compare"), json!({"op": v(json!("ge")), "a": from("n_echo:value"), "b": v(json!(2))})),
                    "n_noise": node(format!("{DIAG}/NoiseHash"), json!({"seed": from("$in:seed"), "batch": v(json!(1)), "channels": v(json!(4)), "height": v(json!(16)), "width": v(json!(16))})),
                    "n_fx": fx_node,
                }
            }
        }),
    )
}

/// Only Rust nodes: a template folded at compile time and a viewer (runs beside worker jobs).
pub fn rust_only(label: &str) -> GraphDoc {
    doc(
        7,
        &format!("K6 Rust-only job: {label}"),
        json!({
            "n_text": node(format!("{STD}/StringConcat"), json!({"parts.0": v(json!("rust-only job")), "parts.1": v(json!(label)), "separator": v(json!(": "))})),
            "n_show": show("n_text:text"),
        }),
        json!({}),
    )
}

/// A Map over seeds: each element makes a resident tensor, digests it in the worker and passes out
/// only the digest (a string), so the element's tensor can be released when the element ends.
pub fn release_map(elements: u32) -> GraphDoc {
    doc(
        8,
        "K6 release per map element",
        json!({
            "n_seeds": node(format!("{STD}/MakeList"), items((1..=elements).map(|s| json!(s)))),
            "n_map": {"type": "graft.flow@1.0/Map", "props": {"body": "sg_digest", "over": ["seed"]},
                      "inputs": {"seed": from("n_seeds:list")}},
            "n_show": show("n_map:sha256"),
        }),
        json!({
            "sg_digest": {
                "title": "Tensor, then its digest",
                "inputs": [{"name": "seed", "type": "Int"}],
                "outputs": [{"name": "sha256", "type": "String", "from": "n_digest:sha256"}],
                "nodes": {
                    "n_src": node(format!("{DIAG}/TensorSource"), json!({"seed": from("$in:seed"), "side": v(json!(64))})),
                    "n_digest": node(format!("{DIAG}/TensorDigest"), json!({"image": from("n_src:image")})),
                }
            }
        }),
    )
}

/// A map over delays whose body ends in an output node: the element with the longest delay is first
/// in the list, so it finishes its work last; its output must still be recorded first.
pub fn order_map(delays: &[i64]) -> GraphDoc {
    doc(
        21,
        "Map element order of output nodes",
        json!({
            "n_list": node(format!("{STD}/MakeList"), items(delays.iter().map(|d| json!(d)))),
            "n_map": {"type": "graft.flow@1.0/Map", "props": {"body": "sg_order", "over": ["ms"]},
                      "inputs": {"ms": from("n_list:list")}},
            "n_show": show("n_map:receipt"),
        }),
        json!({
            "sg_order": {
                "title": "Delay, then record",
                "inputs": [{"name": "ms", "type": "Int"}],
                "outputs": [{"name": "receipt", "type": "String", "from": "n_record:receipt"}],
                "nodes": {
                    "n_delay": node(format!("{DEMO}/Delay"), json!({"ms": from("$in:ms")})),
                    "n_record": node(format!("{DEMO}/Record"), json!({"value": from("n_delay:ms")})),
                }
            }
        }),
    )
}

/// Out of memory after a node with a `memory_mode` input (the demo's loader stand-in): the failure
/// carries the `SetInput` that sets it to `model_offload`.
pub fn oom_fix() -> GraphDoc {
    doc(
        9,
        "K6 out of memory with a memory_mode input upstream",
        json!({
            "n_loader": node(format!("{DEMO}/MemorySettings"), json!({"memory_mode": v(json!("auto")), "steps": v(json!(3))})),
            "n_crash": node(format!("{DIAG}/Crash"), json!({"mode": v(json!("out_of_memory")), "after_steps": from("n_loader:steps")})),
            "n_show": show("n_crash:never"),
        }),
        json!({}),
    )
}

/// The diagnostic memory-mode loader (a 1536 MiB fake model, `memory_mode` = `mode`) feeding a node
/// that runs it on a pretend 1024 MiB card: `gpu` needs all of it (out of memory), `model_offload`
/// half, `auto` tries `gpu` and on the host's one retry `sequential_offload`.
pub fn oom_diag(mode: &str) -> GraphDoc {
    doc(
        14,
        "K6 out of memory with the diagnostic memory-mode loader",
        json!({
            "n_load": node(format!("{DIAG}/FakeMemoryModelLoad"), json!({"name": v(json!("fake-big-model")), "size_mb": v(json!(1536)), "memory_mode": v(json!(mode))})),
            "n_use": node(format!("{DIAG}/FakeMemoryModelUse"), json!({"model": from("n_load:model"), "card_mb": v(json!(1024))})),
            "n_show": show("n_use:report"),
        }),
        json!({}),
    )
}

/// Echo with constants only: `T` binds from each constant (Int, String), so the readers get values.
pub fn typing_const() -> GraphDoc {
    doc(
        10,
        "K6 whole-type variable bound by a constant",
        json!({
            "n_echo_int": node(format!("{DIAG}/Echo"), json!({"value": v(json!(41))})),
            "n_echo_text": node(format!("{DIAG}/Echo"), json!({"value": v(json!("forty-one"))})),
            "n_show_int": show("n_echo_int:value"),
            "n_show_text": show("n_echo_text:value"),
        }),
        json!({}),
    )
}

/// Echo with a list constant (lists never bind `T`): the reader's link is a compile error.
pub fn typing_unbound() -> GraphDoc {
    doc(
        11,
        "K6 whole-type variable left unbound",
        json!({
            "n_echo": node(format!("{DIAG}/Echo"), json!({"value": v(json!([1, 2]))})),
            "n_show": show("n_echo:value"),
        }),
        json!({}),
    )
}
