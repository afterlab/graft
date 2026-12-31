//! Rust ↔ Python frame round trip. Writes one frame per host and worker message variant (every
//! value representation and metadata kind included), has the Python generated module decode and
//! re-encode them (`roundtrip.py`), then decodes both files with the Rust types and checks that
//! every message is equal to the original.
//!
//! `cargo run -p graft-protocol --example roundtrip -- <out dir>` (needs `uv`; `GRAFT_UV` overrides).

use graft_protocol::*;
use graft_types::{ArchId, OpaqueKind, PortName, WorkerKind};
use serde::{Serialize, de::DeserializeOwned};
use std::{
    collections::BTreeMap,
    fs,
    io::BufReader,
    path::{Path, PathBuf},
    process::Command,
};

fn ty(s: &str) -> graft_types::Type {
    s.parse().unwrap_or_else(|e| panic!("type {s}: {e}"))
}

fn inline(ty_: &str, value: serde_json::Value) -> ValueDesc {
    ValueDesc {
        ty: ty(ty_),
        repr: ValueRepr::Inline { value },
        meta: ValueMeta::None,
    }
}

fn with_meta(ty_: &str, repr: ValueRepr, meta: ValueMeta) -> ValueDesc {
    ValueDesc {
        ty: ty(ty_),
        repr,
        meta,
    }
}

fn value_zoo() -> BTreeMap<PortName, ValueDesc> {
    let tensor = TensorView {
        name: "image".into(),
        dtype: "F32".into(),
        shape: vec![1, 64, 64, 3],
        offset: 0,
    };
    let descriptor = Descriptor(
        serde_json::json!({"loader": "checkpoint", "sha256": "ab".repeat(32), "patches": [{"lora": "x", "strength": 0.75}]}),
    );
    let arch = || ArchId::new("sdxl");
    let rows: Vec<(&str, ValueDesc)> = vec![
        ("seed", inline("Seed", serde_json::json!(1234567890123u64))),
        (
            "prompt",
            inline(
                "String",
                serde_json::json!("a lighthouse, \u{1F31F} \"quoted\""),
            ),
        ),
        ("scale", inline("Float", serde_json::json!(7.5))),
        ("flag", inline("Bool", serde_json::json!(true))),
        ("nothing", inline("String", serde_json::Value::Null)),
        (
            "model",
            with_meta(
                "Model<sdxl>",
                ValueRepr::Resident {
                    id: 7,
                    worker: "w-1".into(),
                    descriptor: Some(descriptor),
                },
                ValueMeta::Model {
                    arch: arch(),
                    name: "base".into(),
                    sha256: Some("cd".repeat(32)),
                    patches: 1,
                    prediction: Some("eps".into()),
                },
            ),
        ),
        (
            "clip",
            with_meta(
                "Clip<sdxl>",
                ValueRepr::Resident {
                    id: 8,
                    worker: "w-1".into(),
                    descriptor: None,
                },
                ValueMeta::None,
            ),
        ),
        (
            "vae",
            with_meta(
                "Vae<sdxl>",
                ValueRepr::Resident {
                    id: 9,
                    worker: "w-1".into(),
                    descriptor: None,
                },
                ValueMeta::Vae {
                    arch: arch(),
                    can_encode: false,
                },
            ),
        ),
        (
            "image",
            with_meta(
                "Image",
                ValueRepr::Shm(ShmRef {
                    segment: "gr1-w1-3".into(),
                    len: 49152,
                    tensors: vec![tensor],
                    meta: serde_json::json!({"note": "bundle"}),
                }),
                ValueMeta::Image {
                    batch: 1,
                    height: 64,
                    width: 64,
                    channels: 3,
                },
            ),
        ),
        (
            "mask",
            with_meta(
                "Mask",
                ValueRepr::Chunked {
                    stream: 4,
                    bytes: 4096,
                    tensors: vec![TensorView {
                        name: "mask".into(),
                        dtype: "F32".into(),
                        shape: vec![1, 32, 32],
                        offset: 0,
                    }],
                    meta: serde_json::json!({"value": "mask"}),
                },
                ValueMeta::Mask {
                    batch: 1,
                    height: 64,
                    width: 64,
                },
            ),
        ),
        (
            "latent",
            with_meta(
                "Latent<sdxl>",
                ValueRepr::File {
                    path: "<temp>/latent.safetensors".into(),
                    delete_after: true,
                    tensors: Vec::new(),
                    meta: serde_json::Value::Null,
                },
                ValueMeta::Latent {
                    arch: arch(),
                    batch: 2,
                    channels: 4,
                    height: 128,
                    width: 128,
                    noise_mask: false,
                    frames: None,
                    length: None,
                    parts: Default::default(),
                },
            ),
        ),
        (
            "cond",
            with_meta(
                "Conditioning<sdxl>",
                ValueRepr::Bytes {
                    data: (0..=255u8).collect(),
                },
                ValueMeta::Conditioning {
                    arch: arch(),
                    entries: 1,
                    tokens: 77,
                },
            ),
        ),
        (
            "audio",
            with_meta(
                "Audio",
                ValueRepr::Inline {
                    value: serde_json::json!([]),
                },
                ValueMeta::Audio {
                    sample_rate: 44100,
                    channels: 2,
                    samples: 88200,
                    batch: Some(1),
                    duration_ms: Some(2000),
                    labels: Vec::new(),
                    preview: None,
                },
            ),
        ),
        (
            "video",
            with_meta(
                "Video",
                ValueRepr::Inline {
                    value: serde_json::json!({}),
                },
                ValueMeta::Video {
                    fps: 25.0,
                    frames: 50,
                    width: 640,
                    height: 360,
                    audio: true,
                },
            ),
        ),
        (
            "opaque",
            with_meta(
                "Opaque<graft.detect.detections>",
                ValueRepr::Chunked {
                    stream: 5,
                    bytes: 10,
                    tensors: Vec::new(),
                    meta: serde_json::Value::Null,
                },
                ValueMeta::Opaque {
                    kind: OpaqueKind::new("graft.detect.detections"),
                    summary: "3 faces".into(),
                },
            ),
        ),
        (
            "other",
            with_meta(
                "Float",
                ValueRepr::Inline {
                    value: serde_json::json!(1),
                },
                ValueMeta::Other {
                    value: serde_json::json!({"k": [1, 2, {"z": null}]}),
                },
            ),
        ),
        (
            "list",
            ValueDesc {
                ty: ty("List<Int>"),
                repr: ValueRepr::List {
                    items: vec![
                        inline("Int", serde_json::json!(1)),
                        inline("Int", serde_json::json!(-2)),
                    ],
                },
                meta: ValueMeta::None,
            },
        ),
    ];
    rows.into_iter()
        .map(|(k, v)| (PortName::new(k), v))
        .collect()
}

fn host_messages() -> Vec<HostMsg> {
    let init = Init {
        worker_id: "w-1".into(),
        env_id: "e1a2b3c4".into(),
        plugins: vec![PluginLoad {
            name: "graft.core".into(),
            version: "0.1.0".into(),
            root: "<plugins>/graft-core".into(),
            manifest_hash: "0f".repeat(32),
            interface_hash: Some("f0".repeat(32)),
        }],
        settings: WorkerSettings {
            device_index: 0,
            vram_budget_bytes: Some(8 << 30),
            ram_budget_bytes: None,
            ram_keep_free_bytes: Some(4 << 30),
            memory_mode: "auto".into(),
            attention: "sdpa".into(),
            deterministic: true,
            preview_method: "latent_rgb".into(),
        },
        dirs: WorkerDirs {
            temp: "<temp>".into(),
            cache: "<cache>".into(),
            outputs: "<outputs>".into(),
        },
        path_map: vec![("C:\\".into(), "/mnt/c/".into())],
        shm_prefix: "gr1".into(),
        log_level: "info".into(),
    };
    let execute = Execute {
        task: 42,
        job: "job-1".into(),
        node_path: "root/sampler".into(),
        node_type: "graft.core.Sampler".into(),
        entry: "graft_core.sampling.nodes:sampler".into(),
        inputs: value_zoo(),
        want: vec![PortName::new("latent")],
        cache_key: Some("k".repeat(8)),
        preview: PreviewSpec {
            enabled: true,
            max_side: 320,
            min_interval_ms: 250,
            method: String::new(),
        },
        hints: ExecHints {
            memory_mode: Some("model_offload".into()),
            device_index: None,
            dtype: Some("bf16".into()),
            oom_retry: true,
        },
        outputs_dir: Some("<outputs>".into()),
        model_roots: vec!["<models>".into()],
        sink: Some(SinkCtx {
            manifest_json: "{}".into(),
            graph_json: "{\"nodes\":{}}".into(),
            output_dir: "<outputs>".into(),
            filename_prefix: "graft".into(),
            model_roots: vec!["<models>".into()],
        }),
        effect: Some(EffectCtx {
            idempotency_key: "idem-1".into(),
            approved: false,
        }),
    };
    let mut bare = execute.clone();
    bare.inputs.clear();
    bare.cache_key = None;
    bare.model_roots.clear();
    bare.hints = ExecHints::default();
    bare.sink = None;
    bare.effect = None;
    vec![
        HostMsg::Init(init),
        HostMsg::Execute(execute),
        HostMsg::Execute(bare),
        HostMsg::Call(Call {
            task: 9,
            plugin: "graft.core".into(),
            entry: "graft_core.demo:answer".into(),
            params: BTreeMap::from([("prompt".to_owned(), serde_json::json!([{"role": "user"}]))]),
            model_roots: vec!["/models".into()],
        }),
        HostMsg::ModelCmd {
            req: 29,
            cmd: ModelCmd::YieldCard {
                keep_ram: 8_000_000_000,
            },
        },
        HostMsg::Cancel {
            task: 42,
            reason: CancelReason::JobFailed,
        },
        HostMsg::Live(Live {
            task: 42,
            values: BTreeMap::new(),
            playback: Some(Playback {
                position_s: Some(1.5),
                playing: true,
            }),
            finish: false,
        }),
        HostMsg::Live(Live {
            task: 42,
            values: BTreeMap::new(),
            playback: None,
            finish: true,
        }),
        HostMsg::Release {
            values: vec![7, 8, u64::MAX],
        },
        HostMsg::Export {
            req: 1,
            value: 7,
            mode: TransferMode::Shm,
        },
        HostMsg::Import {
            req: 2,
            value: 70,
            desc: value_zoo().remove(&PortName::new("image")).expect("image"),
        },
        HostMsg::Chunk(Chunk {
            stream: 4,
            seq: 0,
            last: false,
            data: vec![1, 2, 3],
        }),
        HostMsg::TransferDone {
            segment: "gr1-w1-3".into(),
        },
        HostMsg::ModelCmd {
            req: 3,
            cmd: ModelCmd::Unload { key: "base".into() },
        },
        HostMsg::ModelCmd {
            req: 4,
            cmd: ModelCmd::UnloadAll,
        },
        HostMsg::ModelCmd {
            req: 5,
            cmd: ModelCmd::Offload {
                key: "base".into(),
                tier: Tier::Cpu,
            },
        },
        HostMsg::ModelCmd {
            req: 6,
            cmd: ModelCmd::TrimVram {
                target_free: 4 << 30,
            },
        },
        HostMsg::ModelCmd {
            req: 8,
            cmd: ModelCmd::FreeVram {
                mode: FreeMode::Trim,
                target_free: Some(8 << 30),
            },
        },
        HostMsg::ModelCmd {
            req: 7,
            cmd: ModelCmd::Prefetch {
                descriptor: Descriptor(serde_json::json!({"loader": "checkpoint"})),
                tier: Tier::Mmap,
            },
        },
        HostMsg::Query {
            req: 8,
            what: QueryKind::ModelState,
        },
        HostMsg::Ping { nonce: 99 },
        HostMsg::Shutdown { grace_ms: 5000 },
    ]
}

fn worker_messages() -> Vec<WorkerMsg> {
    let err = |kind| ErrorInfo {
        kind,
        message: "out of memory while sampling".into(),
        detail: Some("Traceback (most recent call last): ...".into()),
        hint: None,
    };
    vec![
        WorkerMsg::Hello(Hello {
            protocol: PROTOCOL_ID.into(),
            version: PROTOCOL_VERSION,
            worker_kind: WorkerKind::Python,
            sdk_version: "0.1.0".into(),
            pid: 4242,
            runtime: RuntimeInfo {
                python: Some("3.13.1".into()),
                torch: None,
                cuda: None,
                platform: "linux-x86_64".into(),
            },
            devices: vec![
                DeviceInfo {
                    index: 0,
                    kind: "cpu".into(),
                    name: "cpu".into(),
                    total_bytes: 0,
                    capability: None,
                },
                DeviceInfo {
                    index: 1,
                    kind: "cuda".into(),
                    name: "device".into(),
                    total_bytes: 24 << 30,
                    capability: Some("8.9".into()),
                },
            ],
            transfer: vec![
                TransferMode::Inline,
                TransferMode::Chunked,
                TransferMode::Shm,
                TransferMode::File,
            ],
            max_frame: DEFAULT_MAX_FRAME,
            features: vec![FEATURE_LIVE.into()],
        }),
        WorkerMsg::Ready(Ready {
            nodes: vec!["graft.core.Sampler".into()],
            warnings: vec!["slow import".into()],
            failed: vec![PluginFailure {
                plugin: "acme.broken".into(),
                error: err(ErrorKind::Dependency),
            }],
        }),
        WorkerMsg::InitFailed {
            error: err(ErrorKind::Dependency),
        },
        WorkerMsg::Started { task: 42 },
        WorkerMsg::Progress(Progress {
            task: 42,
            step: 3,
            total: 28,
            activity: "sample".into(),
            message: Some("step".into()),
        }),
        WorkerMsg::Preview(Preview {
            task: 42,
            step: 3,
            width: 4,
            height: 2,
            rgb: (0..24u8).map(|i| i * 10).collect(),
        }),
        WorkerMsg::AudioChunk(AudioChunk {
            task: 42,
            port: "audio".into(),
            sample_rate: 48_000,
            channels: 2,
            pcm: (0..32u8).collect(),
        }),
        WorkerMsg::TextChunk(TextChunk {
            task: 42,
            port: "answer".into(),
            text: "Žluť 猫".into(),
        }),
        WorkerMsg::ImageChunk(ImageChunk {
            task: 42,
            port: "pictures".into(),
            index: 3,
            width: 2,
            height: 1,
            rgb: vec![0, 1, 2, 253, 254, 255],
        }),
        WorkerMsg::Done {
            task: 42,
            result: serde_json::json!({"stop": "end", "tokens": [1, 2], "nothing": null}),
            stats: TaskStats::default(),
        },
        WorkerMsg::Log(LogLine {
            level: "warning".into(),
            message: "hello".into(),
            task: Some(42),
            logger: None,
        }),
        WorkerMsg::Result {
            task: 42,
            outputs: value_zoo(),
            stats: TaskStats {
                ms: 1234,
                peak_vram_bytes: Some(5 << 30),
                memory_mode: Some("gpu".into()),
                sizes: vec![ValueSize {
                    id: 41,
                    parts: vec![MemPart {
                        storage: 7,
                        bytes: 64 << 20,
                        vram: false,
                    }],
                }],
            },
        },
        WorkerMsg::Failed {
            task: 42,
            error: err(ErrorKind::OutOfMemory),
        },
        WorkerMsg::Cancelled { task: 42 },
        WorkerMsg::Exported {
            req: 1,
            desc: value_zoo().remove(&PortName::new("image")).expect("image"),
        },
        WorkerMsg::Imported { req: 2, value: 70 },
        WorkerMsg::Chunk(Chunk {
            stream: 4,
            seq: 1,
            last: true,
            data: vec![255; 100],
        }),
        WorkerMsg::TransferDone {
            segment: "gr1-w1-3".into(),
        },
        WorkerMsg::ModelState(ModelState {
            reply_to: Some(5),
            entries: vec![ModelEntryState {
                key: "base".into(),
                label: "base".into(),
                arch: Some("sdxl".into()),
                bytes: 6 << 30,
                tier: Tier::Gpu,
                pinned: true,
                last_used_ms: 1000,
                residency: Residency::KeepLoaded,
                assistant: true,
            }],
            vram: Some(MemInfo {
                total: 24 << 30,
                free: 10 << 30,
                reserved: Some(1 << 30),
            }),
            ram: MemInfo {
                total: 64 << 30,
                free: 32 << 30,
                reserved: None,
            },
            pinned_host_bytes: Some(2 << 30),
        }),
        WorkerMsg::ReqError {
            req: 9,
            error: err(ErrorKind::Protocol),
        },
        WorkerMsg::Pong {
            nonce: 99,
            busy: Some(42),
        },
        WorkerMsg::Pong {
            nonce: 100,
            busy: None,
        },
        WorkerMsg::Bye,
    ]
}

fn write_all<T: Serialize>(path: &Path, msgs: &[T]) -> anyhow::Result<()> {
    let mut out = Vec::new();
    for m in msgs {
        write_frame(&mut out, m)?;
    }
    fs::write(path, out)?;
    Ok(())
}

fn read_all<T: DeserializeOwned>(path: &Path) -> anyhow::Result<Vec<T>> {
    let mut r = BufReader::new(fs::File::open(path)?);
    let mut out = vec![];
    while let Some(m) = read_frame::<_, T>(&mut r, DEFAULT_MAX_FRAME)? {
        out.push(m);
    }
    Ok(out)
}

fn tag(v: &serde_json::Value) -> String {
    v.get("type")
        .and_then(|t| t.as_str())
        .unwrap_or("?")
        .to_string()
}

/// Compare the originals with what came back from Python, message by message, as JSON trees.
fn compare<T: Serialize + DeserializeOwned>(
    label: &str,
    original: &[T],
    back: &Path,
) -> anyhow::Result<bool> {
    let decoded: Vec<T> = read_all(back)?;
    println!(
        "{label}: {} written, {} read back from Python",
        original.len(),
        decoded.len()
    );
    let mut ok = original.len() == decoded.len();
    for (a, b) in original.iter().zip(&decoded) {
        let (a, b) = (serde_json::to_value(a)?, serde_json::to_value(b)?);
        let equal = a == b;
        ok &= equal;
        println!(
            "  {:<14} {}",
            tag(&a),
            if equal { "equal" } else { "DIFFERENT" }
        );
        if !equal {
            println!("    sent: {a}\n    back: {b}");
        }
    }
    Ok(ok)
}

fn main() -> anyhow::Result<()> {
    let out: PathBuf = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("usage: roundtrip <out dir>"))?;
    fs::create_dir_all(&out)?;
    let (host, worker) = (host_messages(), worker_messages());
    write_all(&out.join("host.rust.frames"), &host)?;
    write_all(&out.join("worker.rust.frames"), &worker)?;

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let uv = std::env::var("GRAFT_UV").unwrap_or_else(|_| "uv".into());
    let status = Command::new(uv)
        .args(["run", "--quiet", "--project"])
        .arg(root.join("python/graft-worker"))
        .args(["python", "-I"])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/roundtrip.py"))
        .arg(&out)
        .status()?;
    anyhow::ensure!(status.success(), "the Python side failed");

    let a = compare(
        "host -> worker messages",
        &host,
        &out.join("host.python.frames"),
    )?;
    let b = compare(
        "worker -> host messages",
        &worker,
        &out.join("worker.python.frames"),
    )?;
    let same_bytes = ["host", "worker"].iter().all(|k| {
        fs::read(out.join(format!("{k}.rust.frames"))).ok()
            == fs::read(out.join(format!("{k}.python.frames"))).ok()
    });
    println!(
        "byte-identical frame files: {same_bytes} (expected: Rust writes map keys in declaration order, Python in schema order; the decoded maps are equal)"
    );
    anyhow::ensure!(a && b, "round trip mismatch");
    println!("round trip OK");
    Ok(())
}
