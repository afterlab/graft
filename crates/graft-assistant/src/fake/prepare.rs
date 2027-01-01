//! Examples of the two cards of "Install what this workflow needs", for drawing and testing them without a download: the
//! question with every kind of row, and the progress in each of its states. The data: [`graft_core::PreparePlan`] and
//! [`graft_core::Preparation`].

use graft_core::{
    ApprovalKind, ApprovalRequest, Preparation, PrepareDownload, PrepareFile, PrepareFileState,
    PrepareHelp, PrepareInput, PrepareOther, PreparePlan, PrepareProblem, PreparePython,
    PrepareState, PrepareUnknown,
    graph::{Origin, Scope},
    types::{LicenseInfo, ModelRef, NodeId, PortName},
};
use serde_json::json;

const GB: u64 = 1_000_000_000;
const GRAPH: &str = "prepare-example";

fn input(node: &str, port: &str, title: &str) -> PrepareInput {
    PrepareInput {
        scope: Scope::Root,
        node: NodeId::new(node),
        port: PortName::new(port),
        title: title.into(),
    }
}

fn row(
    model: &str,
    title: &str,
    file: &str,
    bytes: u64,
    inputs: Vec<PrepareInput>,
) -> PrepareDownload {
    let source = "huggingface.co/example/video-model";
    PrepareDownload {
        plugin: "graft-example".into(),
        model: model.into(),
        title: title.into(),
        file: file.into(),
        bytes,
        left_bytes: bytes,
        source: source.into(),
        page: Some(format!("https://{source}")),
        license: Some(LicenseInfo {
            name: "Example Community License".into(),
            url: Some(format!("https://{source}/blob/main/LICENSE")),
            note: "No use in the EU, the UK and South Korea; commercial use needs a licence of its own".into(),
            ..Default::default()
        }),
        gated: false,
        needs_token: false,
        why: "the only one".into(),
        inputs,
        optional: false,
        chosen: true,
        others: Vec::new(),
    }
}

/// What a video workflow needs on a PC that has none of its models: a choice of files, an optional row, a gated one, one
/// half here, a model without a source and the Python parts.
pub fn plan() -> PreparePlan {
    let mut model = row(
        "video-q4",
        "Video model, Q4",
        "video_model-Q4_K.gguf",
        11_420_000_000,
        vec![input("model", "model", "Load diffusion model")],
    );
    model.why = "fits your RTX 4090 (24 GB)".into();
    model.others = vec![PrepareOther {
        plugin: "graft-example".into(),
        model: "video-int8".into(),
        title: "Video model, int8".into(),
        bytes: 33 * GB,
        why: "larger than the card: slower".into(),
    }];
    let mut encoder = row(
        "encoder",
        "Text encoder",
        "text_encoder_nvfp4.safetensors",
        15_690_000_000,
        vec![input("clip", "text_encoder", "Load text encoder")],
    );
    encoder.left_bytes = 4 * GB;
    let vae = row(
        "video-vae",
        "Video VAE",
        "video_vae_fp16.safetensors",
        5_210_000_000,
        vec![
            input("vae", "vae", "Load VAE"),
            input("vae2", "vae", "Load VAE (preview)"),
        ],
    );
    let mut lora = row(
        "turbo",
        "Turbo LoRA, 8 steps",
        "turbo_8step.safetensors",
        1_960_000_000,
        vec![input("lora", "loras", "Load LoRA")],
    );
    lora.optional = true;
    let mut gated = row(
        "style",
        "Style LoRA",
        "style.safetensors",
        300_000_000,
        vec![input("style", "loras", "Load LoRA (style)")],
    );
    (gated.gated, gated.needs_token, gated.optional) = (true, true, true);
    gated.license = Some(LicenseInfo {
        name: "Apache-2.0".into(),
        ..Default::default()
    });
    let downloads = vec![model, encoder, vae, lora, gated];
    let python = PreparePython {
        envs: vec!["torch".into()],
        bytes: 3_100_000_000,
        disk_bytes: 8 * GB,
        folder: "/graft/envs".into(),
        free_bytes: Some(412 * GB),
        notices: Vec::new(),
    };
    PreparePlan {
        title: "Text to video".into(),
        download_bytes: downloads.iter().map(|d| d.left_bytes).sum::<u64>() + python.bytes,
        downloads,
        unknown: vec![PrepareUnknown {
            model: ModelRef {
                sha256: None,
                name: "my_character.safetensors".into(),
                kind: "lora".into(),
                arch: None,
                size: None,
                folder: false,
                sources: Vec::new(),
            },
            inputs: vec![input("mine", "loras", "Load LoRA (character)")],
            message:
                "my_character.safetensors is not on this PC, and no plugin knows where to get it"
                    .into(),
            here: vec!["another_character.safetensors".into()],
        }],
        python: Some(python),
        folder: "/graft/models".into(),
        free_bytes: Some(412 * GB),
        ..PreparePlan::default()
    }
}

/// The question with [`plan`] in it, as the engine asks it.
pub fn question(origin: Origin) -> ApprovalRequest {
    let plan = plan();
    ApprovalRequest {
        id: "a-prepare-example".into(),
        kind: ApprovalKind::Download {
            url_or_repo: "huggingface.co/example/video-model".into(),
            bytes: Some(plan.download_bytes),
            license: Some("Example Community License".into()),
            link: None,
            gated: true,
        },
        summary: format!("Download 5 models for {}", plan.title),
        details: json!({"prepare": plan}),
        origin,
    }
}

/// The card after the answer, once per state it can be in.
pub fn progress() -> Vec<Preparation> {
    let plan = plan();
    let file = |at: usize, done: u64, state| {
        let d = &plan.downloads[at];
        PrepareFile {
            plugin: d.plugin.clone(),
            model: d.model.clone(),
            title: d.title.clone(),
            bytes: d.bytes,
            done_bytes: done.min(d.bytes),
            state,
            note: None,
            problem: None,
        }
    };
    use PrepareFileState::{Done, Downloading, Failed, Waiting};
    let files = vec![
        file(0, u64::MAX, Done),
        file(1, 13 * GB, Downloading),
        file(2, 0, Waiting),
        file(3, 0, Waiting),
    ];
    let python = PrepareFile {
        plugin: String::new(),
        model: String::new(),
        title: "Python packages".into(),
        bytes: 3_100_000_000,
        done_bytes: 900_000_000,
        state: Downloading,
        note: None,
        problem: None,
    };
    let card = |state, files: Vec<PrepareFile>, python: PrepareFile| {
        let all = || files.iter().chain([&python]);
        Preparation {
            card: None,
            ended_ms: None,
            stopping: false,
            removed_bytes: 0,
            id: "p-example".into(),
            graph: GRAPH.into(),
            doc: None,
            title: plan.title.clone(),
            state,
            done_bytes: all().map(|f| f.done_bytes).sum(),
            total_bytes: all().map(|f| f.bytes).sum(),
            files,
            python: Some(python),
            bytes_per_sec: 0,
            seconds_left: None,
            ready: false,
            problems: Vec::new(),
            then_run: false,
            jobs: Vec::new(),
            origin: Origin::Ui,
            turn: None,
        }
    };
    let started = card(PrepareState::Downloading, files.clone(), python.clone());
    let mut running = started.clone();
    running.bytes_per_sec = 84_000_000;
    running.seconds_left = Some((running.total_bytes - running.done_bytes) / running.bytes_per_sec);
    let mut lost = running.clone();
    (lost.bytes_per_sec, lost.seconds_left) = (0, None);
    lost.files[1].note = Some("Connection lost, trying again in 4 s".into());
    let paused = card(PrepareState::Paused, files.clone(), python.clone());
    let whole = |f: &PrepareFile| PrepareFile {
        done_bytes: f.bytes,
        state: Done,
        ..f.clone()
    };
    let all: Vec<PrepareFile> = files.iter().map(whole).collect();
    let finishing = card(PrepareState::Finishing, all.clone(), whole(&python));
    let mut ready = card(PrepareState::Done, all.clone(), whole(&python));
    ready.ready = true;
    let mut open = card(PrepareState::Done, all.clone(), whole(&python));
    open.problems = vec!["Load image: choose a picture".into()];
    let mut some = all;
    some[2].state = Failed;
    some[2].done_bytes = GB;
    some[2].problem = Some(PrepareProblem {
        help: PrepareHelp::Retry,
        message: "Video VAE: the server closed the connection five times".into(),
    });
    let failed = card(PrepareState::Failed, some, whole(&python));
    let cancelled = card(PrepareState::Cancelled, files, python);
    vec![
        started, running, lost, paused, finishing, ready, open, failed, cancelled,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The window and the assistant read the cards back from what the engine sends.
    #[test]
    fn the_examples_come_back_as_they_were() {
        let question = question(Origin::Ui);
        let text = serde_json::to_string(&question).unwrap();
        let back: ApprovalRequest = serde_json::from_str(&text).unwrap();
        assert_eq!(PreparePlan::asked(&back), Some(plan()));
        for p in progress() {
            let text = serde_json::to_string(&p).unwrap();
            assert_eq!(serde_json::from_str::<Preparation>(&text).unwrap(), p);
        }
    }
}
