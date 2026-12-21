//! The Sampler settings that fit a wired model (#171): what is set, what is never touched, one undo step.

use crate::*;
use graft_types::*;
use serde_json::{Value, json};
use std::sync::Arc;

struct Specs(Vec<Arc<NodeSpec>>);

impl SpecSource for Specs {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        let NodeTypeRef::Plugin { name, .. } = ty else {
            return None;
        };
        self.0.iter().find(|s| &s.id == name).cloned()
    }
    fn arch_parent(&self, arch: &ArchId) -> Option<ArchId> {
        arch.parent()
    }
    fn sampling(&self, arch: &ArchId) -> Option<ArchSampling> {
        let block =
            |v: Value| Some(serde_json::from_value::<ArchSampling>(v).expect("a sampling block"));
        match arch.as_str() {
            "sdxl" => {
                block(json!({"steps": 28, "cfg": 6.0, "sampler": "euler", "scheduler": "normal"}))
            }
            "zimage" => block(
                json!({"steps": 9, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "variants": [
                {"name": "turbo", "words": ["turbo", "distill"], "steps": 9, "cfg": 1.0, "sampler": "euler", "scheduler": "simple"},
                {"name": "base", "pattern": "(^|[^a-z])base([^a-z]|$)|^z_?image(_(bf16|fp8\\w*))*$",
                 "steps": 30, "cfg": 5.0, "sampler": "euler", "scheduler": "simple"}]}),
            ),
            "flux1" => {
                block(json!({"steps": 20, "cfg": 1.0, "sampler": "euler", "scheduler": "simple"}))
            }
            "flux1.schnell" => {
                block(json!({"steps": 4, "cfg": 1.0, "sampler": "euler", "scheduler": "simple"}))
            }
            // A plugin family whose sampler comes from a plugin that is not installed here.
            "toy" => block(
                json!({"steps": 12, "cfg": 2.0, "sampler": "other.plugin/fast", "scheduler": "simple"}),
            ),
            _ => arch.parent().and_then(|p| self.sampling(&p)),
        }
    }
}

fn specs() -> Arc<Specs> {
    let spec = |v: Value| Arc::new(serde_json::from_value::<NodeSpec>(v).expect("a spec"));
    let loader = |id: &str, bound: Value, variant: bool| {
        let mut inputs = vec![json!({"name": "file", "ty": "ModelFile<diffusion_model>"})];
        if variant {
            inputs.push(
                json!({"name": "variant", "ty": "String", "default": "auto", "const_only": true,
                               "constraints": {"choices": ["auto", "turbo", "base"]}}),
            );
        }
        spec(
            json!({"id": id, "version": "1.0", "title": id, "category": "loaders", "implementations": [],
            "type_params": [{"name": "A", "kind": {"arch": {"bound": bound}}, "bind": {"from_model_file": "file"}}],
            "inputs": inputs, "outputs": [{"name": "model", "ty": "Model<A>"}]}),
        )
    };
    let sampler = |id: &str| {
        spec(
            json!({"id": id, "version": "1.3", "title": id, "category": "sampling", "implementations": [],
            "type_params": [{"name": "A", "kind": {"arch": {"bound": null}}, "bind": null}],
            "inputs": [{"name": "model", "ty": "Model<A>"},
                       {"name": "steps", "ty": "Int", "default": 28, "constraints": {"min": 1, "max": 200}},
                       {"name": "cfg", "ty": "Float", "default": 6.0, "constraints": {"min": 0.0, "max": 30.0}},
                       // The list as the registry gives it with the toy plugin installed (P3, plugin_choices).
                       {"name": "sampler", "ty": "String", "default": "euler", "constraints": {
                           "choices": ["euler", "dpmpp_2m", "uni_pc", "example.toy/midpoint"], "plugin_choices": "samplers"}},
                       {"name": "scheduler", "ty": "String", "default": "normal", "constraints": {"choices": ["normal", "simple", "karras"]}}],
            "outputs": [{"name": "latent", "ty": "Latent<A>"}]}),
        )
    };
    let named = |id: &str, inputs: Value, outputs: Value| {
        spec(
            json!({"id": id, "version": "1.0", "title": id, "category": "utils/flow", "implementations": [],
            "type_params": [{"name": "T", "kind": {"type": {}}}],
            "inputs": inputs, "outputs": outputs}),
        )
    };
    let name = json!({"name": "name", "ty": "String", "default": "", "const_only": true});
    Arc::new(Specs(vec![
        loader("LoadZ", json!("zimage"), true),
        loader("LoadModel", Value::Null, false),
        spec(
            json!({"id": "LoadLoRA", "version": "1.1", "title": "Load LoRA", "category": "loaders", "implementations": [],
            "type_params": [{"name": "A", "kind": {"arch": {"bound": null}}, "bind": null}],
            "inputs": [{"name": "model", "ty": "Model<A>"}, {"name": "strength", "ty": "Float", "default": 1.0}],
            "outputs": [{"name": "model", "ty": "Model<A>"}]}),
        ),
        sampler("Sampler"),
        sampler("SamplerAdvanced"),
        sampler("TiledSampler"),
        named(
            "Set",
            json!([name.clone(), {"name": "value", "ty": "T"}]),
            json!([]),
        ),
        named("Get", json!([name]), json!([{"name": "value", "ty": "T"}])),
    ]))
}

fn file(name: &str, arch: &str) -> Value {
    json!({"value": {"name": name, "kind": "diffusion_model", "arch": arch}})
}

/// A Z-Image loader, an SDXL one, a LoRA and a Sampler; `sampler` holds the Sampler's inputs.
fn session(zimage: &str, sampler: Value) -> Session {
    let mut nodes = json!({
        "n_z": {"type": "graft.core@1.0/LoadZ", "inputs": {"file": file(zimage, "zimage")}},
        "n_xl": {"type": "graft.core@1.0/LoadModel", "inputs": {"file": file("sd_xl_base_1.0.safetensors", "sdxl")}},
        "n_schnell": {"type": "graft.core@1.0/LoadModel", "inputs": {"file": file("flux1-schnell.safetensors", "flux1.schnell")}},
        "n_toy": {"type": "graft.core@1.0/LoadModel", "inputs": {"file": file("toy.safetensors", "toy")}},
        "n_lora": {"type": "graft.core@1.1/LoadLoRA", "inputs": {}},
        "n_s": {"type": "graft.core@1.3/Sampler", "inputs": sampler}
    });
    nodes["n_set"] =
        json!({"type": "graft.std@1.0/Set", "inputs": {"name": {"value": "base model"}}});
    nodes["n_get"] =
        json!({"type": "graft.std@1.0/Get", "inputs": {"name": {"value": "base model"}}});
    let doc = json!({"format": "graft.graph", "version": 1, "id": "d", "nodes": nodes});
    let doc = GraphDoc::load(&doc.to_string()).expect("a document");
    Session::new(doc, specs(), Arc::new(NoModels)).0
}

fn connect(from: &str, to: &str) -> EditOp {
    serde_json::from_value(json!({"op": "connect", "scope": "root", "from": from, "to": to}))
        .expect("an op")
}

/// What the app does for a gesture: the link and the fitting settings, one transaction.
fn gesture(s: &mut Session, ops: Vec<EditOp>) -> Applied {
    let tx = s.with_fitting(Transaction {
        ops,
        label: Some("Connect".into()),
        coalesce: None,
    });
    s.apply(tx, Origin::Ui, None).expect("the edit applies")
}

/// The Sampler's steps, cfg, sampler and scheduler as the document holds them (null: unset).
fn held(s: &Session, node: &str) -> Vec<Value> {
    let doc = s.snapshot();
    let n = doc
        .node(&Scope::Root, &NodeId::new(node))
        .expect("the node");
    fitting::FITTED
        .iter()
        .map(|p| match n.inputs.get(&PortName::new(*p)) {
            Some(Input::Const { value }) => value.clone(),
            Some(Input::Link { .. }) => json!("linked"),
            None => Value::Null,
        })
        .collect()
}

#[test]
fn a_new_sampler_takes_the_settings_of_the_model_wired_into_it_in_one_undo_step() {
    let mut s = session("z_image_turbo_bf16.safetensors", json!({}));
    let applied = gesture(&mut s, vec![connect("n_z:model", "n_s:model")]);
    // euler is the Sampler's default already: only what differs is written.
    assert_eq!(
        held(&s, "n_s"),
        vec![json!(9), json!(1.0), Value::Null, json!("simple")]
    );
    assert_eq!(
        applied.fitting.len(),
        1,
        "the answer says what fits: {:?}",
        applied.fitting
    );
    let fit = &applied.fitting[0];
    assert_eq!(
        (fit.arch.as_str(), fit.variant.as_deref(), fit.values.steps),
        ("zimage", Some("turbo"), 9)
    );
    assert!(fit.ops.is_empty(), "the Sampler has them now");
    assert_eq!(s.history().undo.len(), 1, "link and values are one step");
    s.undo(Origin::Ui).expect("undo");
    assert_eq!(held(&s, "n_s"), vec![Value::Null; 4]);
    let doc = s.snapshot();
    assert!(
        doc.node(&Scope::Root, &NodeId::new("n_s"))
            .expect("node")
            .inputs
            .get(&PortName::new("model"))
            .is_none(),
        "the link went too"
    );
}

#[test]
fn values_typed_by_hand_and_linked_inputs_are_never_touched() {
    let mut s = session(
        "z_image_turbo_bf16.safetensors",
        json!({"steps": {"value": 40}, "scheduler": {"value": "karras"}}),
    );
    gesture(&mut s, vec![connect("n_z:model", "n_s:model")]);
    assert_eq!(
        held(&s, "n_s"),
        vec![json!(40), json!(1.0), Value::Null, json!("karras")]
    );
    // Rewired to another model, the typed values still stay; the one the app wrote follows the new model.
    gesture(&mut s, vec![connect("n_xl:model", "n_s:model")]);
    assert_eq!(
        held(&s, "n_s"),
        vec![json!(40), json!(6.0), Value::Null, json!("karras")]
    );
}

#[test]
fn rewiring_from_sdxl_to_zimage_turbo_and_back_moves_the_settings_the_app_wrote() {
    let mut s = session("z_image_turbo_bf16.safetensors", json!({}));
    let first = gesture(&mut s, vec![connect("n_xl:model", "n_s:model")]);
    // SDXL's are the Sampler's defaults: nothing is written, the workflow stays as small as before.
    assert_eq!(held(&s, "n_s"), vec![Value::Null; 4]);
    assert_eq!(first.fitting[0].values.scheduler, "normal");
    gesture(&mut s, vec![connect("n_z:model", "n_s:model")]);
    assert_eq!(
        held(&s, "n_s"),
        vec![json!(9), json!(1.0), Value::Null, json!("simple")]
    );
    gesture(&mut s, vec![connect("n_xl:model", "n_s:model")]);
    assert_eq!(
        held(&s, "n_s"),
        vec![json!(28), json!(6.0), Value::Null, json!("normal")]
    );
    gesture(&mut s, vec![connect("n_schnell:model", "n_s:model")]);
    assert_eq!(
        held(&s, "n_s"),
        vec![json!(4), json!(1.0), Value::Null, json!("simple")],
        "FLUX.1 schnell has its own"
    );
}

#[test]
fn the_model_is_found_through_lora_nodes_and_named_wires() {
    let mut s = session("z_image_turbo_bf16.safetensors", json!({}));
    gesture(&mut s, vec![connect("n_lora:model", "n_s:model")]);
    assert_eq!(
        held(&s, "n_s")[0],
        Value::Null,
        "no model yet: nothing fits"
    );
    gesture(&mut s, vec![connect("n_z:model", "n_lora:model")]);
    assert_eq!(
        held(&s, "n_s"),
        vec![json!(9), json!(1.0), Value::Null, json!("simple")]
    );
    // A named wire between the loader and the LoRA (Convert to Set/Get): the same model, nothing changes.
    gesture(
        &mut s,
        vec![
            connect("n_z:model", "n_set:value"),
            connect("n_get:value", "n_lora:model"),
        ],
    );
    assert_eq!(
        held(&s, "n_s"),
        vec![json!(9), json!(1.0), Value::Null, json!("simple")]
    );
    // The SDXL file into the Set reaches the Sampler through the Get and the LoRA.
    gesture(&mut s, vec![connect("n_xl:model", "n_set:value")]);
    assert_eq!(
        held(&s, "n_s"),
        vec![json!(28), json!(6.0), Value::Null, json!("normal")]
    );
}

#[test]
fn the_variant_comes_from_the_loader_setting_then_the_file_name() {
    for (name, variant, steps) in [
        ("z_image_turbo_bf16.safetensors", "auto", 9),
        ("Z-Image-Turbo-Q4_K_M.gguf", "auto", 9),
        ("z_image_bf16.safetensors", "auto", 30), // an official Base file has no variant word
        ("zimage/base-finetune.safetensors", "auto", 30),
        ("my_finetune.safetensors", "auto", 9), // no word: the family's main values
        ("z_image_turbo_bf16.safetensors", "base", 30),
        ("z_image_bf16.safetensors", "turbo", 9),
    ] {
        let mut s = session(name, json!({}));
        let set: EditOp = serde_json::from_value(
            json!({"op": "set_input", "scope": "root", "to": "n_z:variant", "value": variant}),
        )
        .expect("an op");
        s.apply(
            Transaction {
                ops: vec![set],
                label: None,
                coalesce: None,
            },
            Origin::Ui,
            None,
        )
        .expect("set");
        gesture(&mut s, vec![connect("n_z:model", "n_s:model")]);
        assert_eq!(
            held(&s, "n_s")[0],
            json!(steps),
            "{name} with variant {variant}"
        );
    }
}

#[test]
fn a_plugin_sampler_chosen_on_the_sampler_stays_and_one_that_is_not_installed_is_not_written() {
    let mut s = session(
        "z_image_turbo_bf16.safetensors",
        json!({"sampler": {"value": "example.toy/midpoint"}}),
    );
    gesture(&mut s, vec![connect("n_z:model", "n_s:model")]);
    assert_eq!(
        held(&s, "n_s"),
        vec![
            json!(9),
            json!(1.0),
            json!("example.toy/midpoint"),
            json!("simple")
        ]
    );
    // A family that asks for the sampler of a plugin that is not installed: the rest is set, the sampler stays.
    let mut s = session("z_image_turbo_bf16.safetensors", json!({}));
    gesture(&mut s, vec![connect("n_toy:model", "n_s:model")]);
    assert_eq!(
        held(&s, "n_s"),
        vec![json!(12), json!(2.0), Value::Null, json!("simple")]
    );
}

#[test]
fn an_agents_edit_sets_nothing_and_its_answer_holds_the_settings_and_the_edits() {
    let mut s = session("z_image_turbo_bf16.safetensors", json!({}));
    let tx = Transaction {
        ops: vec![connect("n_z:model", "n_s:model")],
        label: None,
        coalesce: None,
    };
    let applied = s
        .apply(
            tx,
            Origin::Mcp {
                client: "test".into(),
            },
            None,
        )
        .expect("applies");
    assert_eq!(held(&s, "n_s"), vec![Value::Null; 4]);
    let answer = serde_json::to_value(&applied.fitting).expect("json");
    assert_eq!(
        answer,
        json!([{"scope": "root", "node": "n_s", "arch": "zimage", "variant": "turbo", "steps": 9, "cfg": 1.0, "sampler": "euler",
                "scheduler": "simple", "ops": [
                    {"op": "set_input", "scope": "root", "to": "n_s:steps", "value": 9},
                    {"op": "set_input", "scope": "root", "to": "n_s:cfg", "value": 1.0},
                    {"op": "set_input", "scope": "root", "to": "n_s:scheduler", "value": "simple"}]}])
    );
    // The agent sends them: the Sampler has them.
    let ops = applied.fitting[0].ops.clone();
    s.apply(
        Transaction {
            ops,
            label: None,
            coalesce: None,
        },
        Origin::Mcp {
            client: "test".into(),
        },
        None,
    )
    .expect("applies");
    assert_eq!(
        held(&s, "n_s"),
        vec![json!(9), json!(1.0), Value::Null, json!("simple")]
    );
}

#[test]
fn the_menu_gives_the_model_settings_over_typed_values_too() {
    let mut s = session(
        "z_image_turbo_bf16.safetensors",
        json!({"steps": {"value": 40}, "cfg": {"value": 7.5}}),
    );
    gesture(&mut s, vec![connect("n_z:model", "n_s:model")]);
    assert_eq!(held(&s, "n_s")[..2], [json!(40), json!(7.5)]);
    let fit = s
        .model_settings(&Scope::Root, &NodeId::new("n_s"))
        .expect("a Sampler with a model");
    s.apply(
        Transaction {
            ops: fit.ops,
            label: None,
            coalesce: None,
        },
        Origin::Ui,
        None,
    )
    .expect("applies");
    assert_eq!(
        held(&s, "n_s"),
        vec![json!(9), json!(1.0), Value::Null, json!("simple")]
    );
    let again = s
        .model_settings(&Scope::Root, &NodeId::new("n_s"))
        .expect("still");
    assert!(again.ops.is_empty(), "nothing left to set: {:?}", again.ops);
    assert!(
        s.model_settings(&Scope::Root, &NodeId::new("n_z"))
            .is_none(),
        "only a Sampler has it"
    );
}

#[test]
fn only_sampler_and_sampler_advanced_fit_themselves() {
    let nodes = json!({
        "n_z": {"type": "graft.core@1.0/LoadZ", "inputs": {"file": file("z_image_turbo_bf16.safetensors", "zimage")}},
        "n_a": {"type": "graft.core@1.3/SamplerAdvanced", "inputs": {}},
        "n_t": {"type": "graft.core@1.3/TiledSampler", "inputs": {}}
    });
    let doc = json!({"format": "graft.graph", "version": 1, "id": "d", "nodes": nodes});
    let mut s = Session::new(
        GraphDoc::load(&doc.to_string()).expect("doc"),
        specs(),
        Arc::new(NoModels),
    )
    .0;
    gesture(
        &mut s,
        vec![
            connect("n_z:model", "n_a:model"),
            connect("n_z:model", "n_t:model"),
        ],
    );
    assert_eq!(
        held(&s, "n_a"),
        vec![json!(9), json!(1.0), Value::Null, json!("simple")]
    );
    assert_eq!(held(&s, "n_t"), vec![Value::Null; 4]);
}

#[test]
fn opening_a_workflow_writes_nothing() {
    // A workflow of 0.1.0: a Sampler left at its defaults on a Z-Image model keeps them; only a new link fits.
    let s = session(
        "z_image_turbo_bf16.safetensors",
        json!({"model": {"from": "n_z:model"}}),
    );
    assert_eq!(
        held(&s, "n_s")[1..],
        [Value::Null, Value::Null, Value::Null]
    );
    assert!(!s.is_dirty());
}

/// The app reads a file name with the words and pattern of the core pack's manifest as Z-Image's loader does
/// (`graft_core.families.zimage.checkpoint.variant_of`; the Python side holds the same names to it).
#[test]
fn the_core_packs_zimage_words_read_names_as_its_loader_does() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../python/plugins/graft-core-nodes/graft-plugin.json"
    );
    let manifest: PluginManifest =
        serde_json::from_str(&std::fs::read_to_string(path).expect("the core manifest"))
            .expect("it parses");
    let block = |id: &str| {
        manifest
            .archs
            .iter()
            .find(|a| a.id.as_str() == id)
            .and_then(|a| a.sampling.clone())
            .expect("a block")
    };
    let zimage = block("zimage");
    for (name, variant) in [
        ("z_image_turbo_bf16.safetensors", Some("turbo")),
        ("Z-Image-Turbo-Q8_0.gguf", Some("turbo")),
        ("z_image_bf16.safetensors", Some("base")),
        ("z_image_int8_convrot.safetensors", Some("base")),
        ("z-image-Q4_K_M.gguf", Some("base")),
        ("zimage/base-finetune.safetensors", Some("base")),
        ("baseline_mix.safetensors", None),
        ("my_anime_finetune.safetensors", None),
    ] {
        let found = fitting::variant_by_name(&zimage, name).map(|v| v.name.as_str());
        assert_eq!(found, variant, "{name}");
    }
    assert_eq!((zimage.steps, zimage.sampler.as_str()), (9, "euler"));
    let sdxl = block("sdxl");
    assert_eq!(
        (
            sdxl.steps,
            sdxl.cfg,
            sdxl.sampler.as_str(),
            sdxl.scheduler.as_str()
        ),
        (28, 6.0, "euler", "normal")
    );
}
