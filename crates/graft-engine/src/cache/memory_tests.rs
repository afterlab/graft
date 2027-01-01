use super::*;
use crate::{
    hold::{Gone, Holder},
    value::{Val, digest},
};
use graft_protocol::{MemPart, ValueDesc, ValueMeta, ValueRepr, ValueSize};
use graft_types::{PortName, Type};
use graft_workers::{EnvId, HostData, HostTensor, HostValue, TensorBundle};
use tokio::sync::mpsc;

const MB: u64 = 1 << 20;

struct Rig {
    cache: Arc<MemoryCache>,
    gone: mpsc::UnboundedReceiver<Gone>,
    sender: mpsc::UnboundedSender<Gone>,
}

fn rig(entries: usize, ram_mb: u64, vram_mb: u64) -> Rig {
    let (sender, gone) = mpsc::unbounded_channel();
    let limits = ResultLimits {
        entries,
        ram: ram_mb * MB,
        vram: Some(vram_mb * MB),
        keep_free: 0,
    };
    Rig {
        cache: Arc::new(MemoryCache::new(limits)),
        gone,
        sender,
    }
}

fn key(n: u8) -> CacheKey {
    CacheKey([n; 32])
}

fn ram(storage: u64, mb: u64) -> MemPart {
    MemPart {
        storage,
        bytes: mb * MB,
        vram: false,
    }
}

fn size(id: u64, parts: &[MemPart]) -> ValueSize {
    ValueSize {
        id,
        parts: parts.to_vec(),
        files: Vec::new(),
    }
}

impl Rig {
    /// A worker's resident value with these storages (none: a model handle).
    fn value(&self, id: u64, parts: &[MemPart]) -> Value {
        let holder = Holder {
            env: EnvId("env".into()),
            worker: "w1".into(),
            sizes: HashMap::from([(id, size(id, parts))]),
            gone: self.sender.clone(),
        };
        let desc = ValueDesc {
            ty: Type::Image,
            repr: ValueRepr::Resident {
                id,
                worker: "w1".into(),
                descriptor: None,
            },
            meta: ValueMeta::None,
        };
        Value::from_worker(&holder, desc, digest(&[&id.to_le_bytes()]))
    }

    fn put(&self, n: u8, values: Vec<Value>) {
        let outs = values
            .into_iter()
            .enumerate()
            .map(|(i, v)| (PortName::new(format!("out{i}")), v))
            .collect();
        self.cache.put(&key(n), Arc::new(outs));
    }

    /// One result of `mb` megabytes whose value, storage and key are all `n`.
    fn result(&self, n: u8, mb: u64) {
        self.put(n, vec![self.value(n.into(), &[ram(n.into(), mb)])]);
    }

    fn present(&self) -> Vec<u8> {
        let g = crate::lock(&self.cache.inner);
        let mut keys: Vec<u8> = g.map.keys().map(|k| k[0]).collect();
        keys.sort_unstable();
        keys
    }

    fn released(&mut self) -> Vec<u64> {
        std::iter::from_fn(|| self.gone.try_recv().ok())
            .map(|(_, _, id)| id)
            .collect()
    }
}

#[test]
fn bytes_bound_the_cache_oldest_first() {
    let mut r = rig(100, 100, 0);
    for n in 1..=5 {
        r.result(n, 30);
    }
    assert_eq!(r.present(), [3, 4, 5]);
    assert_eq!(r.released(), [1, 2]);
    let used = r.cache.usage();
    assert_eq!((used.entries, used.ram, used.vram), (3, 90 * MB, 0));
    // A hit makes an entry the newest.
    assert!(r.cache.get(&key(3)).is_some());
    r.result(6, 30);
    assert_eq!(r.present(), [3, 5, 6]);
    // One result over the whole bound does not stay once nothing uses it.
    r.result(7, 400);
    assert_eq!(r.cache.usage().ram, 0);
}

/// Preferences changes the bounds while Graft runs.
#[test]
fn new_bounds_hold_at_once() {
    let r = rig(100, 100, 0);
    for n in 1..=3 {
        r.result(n, 30);
    }
    r.cache.set_limits(ResultLimits {
        ram: 40 * MB,
        ..r.cache.limits()
    });
    assert_eq!(r.present(), [3]);
}

#[test]
fn entries_bound_the_cache_too() {
    let r = rig(3, 1000, 0);
    for n in 1..=5 {
        r.result(n, 1);
    }
    assert_eq!(r.present(), [3, 4, 5]);
}

#[test]
fn a_shared_tensor_counts_once_and_lives_as_long_as_either_result() {
    let mut r = rig(100, 100, 0);
    r.put(
        1,
        vec![r.value(1, &[ram(9, 60)]), r.value(2, &[ram(9, 60)])],
    );
    r.put(2, vec![r.value(3, &[ram(9, 60), ram(8, 10)])]);
    assert_eq!(r.cache.usage().ram, 70 * MB);
    assert_eq!(r.present(), [1, 2]);
    r.cache.remove(&key(1));
    assert_eq!(r.released(), [1, 2]);
    assert_eq!(r.cache.usage().ram, 70 * MB);
    r.cache.remove(&key(2));
    assert_eq!(r.cache.usage(), Usage::default());

    // The same value in two entries is released when the second one goes.
    let v = r.value(4, &[ram(4, 10)]);
    r.released();
    r.put(3, vec![v.clone()]);
    r.put(4, vec![v]);
    r.cache.remove(&key(3));
    assert_eq!(r.released(), Vec::<u64>::new());
    assert_eq!(r.cache.usage().ram, 10 * MB);
    r.cache.remove(&key(4));
    assert_eq!(r.released(), [4]);
}

#[test]
fn card_memory_has_its_own_bound() {
    let r = rig(100, 100, 50);
    let card = |storage, mb| MemPart {
        vram: true,
        ..ram(storage, mb)
    };
    r.result(1, 90);
    r.put(2, vec![r.value(2, &[card(2, 40)])]);
    assert_eq!(r.present(), [1, 2]);
    r.put(3, vec![r.value(3, &[card(3, 40)])]);
    // The oldest result is in RAM: dropping it would not help the card.
    assert_eq!(r.present(), [1, 3]);
    let used = r.cache.usage();
    assert_eq!((used.ram, used.vram), (90 * MB, 40 * MB));
}

#[test]
fn what_a_running_job_needs_stays() {
    let r = rig(100, 100, 0);
    // Named by a running job's plan, the value not read yet.
    r.result(1, 60);
    let pins = r.cache.pin(vec![key(1), key(7)]);
    r.result(2, 60);
    assert_eq!(r.present(), [1]);
    assert_eq!(r.cache.clear().entries, 0);
    assert_eq!(r.cache.relieve(u64::MAX).entries, 0);
    // Stored by the running job itself, over the bound until it ends.
    r.result(7, 60);
    assert_eq!(r.present(), [1, 7]);
    drop(pins);
    assert_eq!(r.present(), [7]);

    // Held by a node as its input, or handed on inside another value.
    let outs = r.cache.get(&key(7)).unwrap();
    assert_eq!(r.cache.clear().entries, 0);
    let input = outs.values().next().unwrap().clone();
    drop(outs);
    assert_eq!(r.cache.clear().entries, 0);
    drop(input);
    let gone = r.cache.clear();
    assert_eq!((gone.entries, gone.ram), (1, 60 * MB));
}

#[test]
fn low_memory_takes_the_oldest_results_and_no_more_than_needed() {
    let mut r = rig(100, 1000, 0);
    r.put(1, vec![r.value(1, &[])]); // a loaded model's handle: nothing to gain
    for n in 2..=6 {
        r.result(n, 10);
    }
    let gone = r.cache.relieve(15 * MB);
    assert_eq!((gone.entries, gone.ram), (2, 20 * MB));
    assert_eq!(r.released(), [2, 3]);
    assert_eq!(r.present(), [1, 4, 5, 6]);
    r.cache.relieve(u64::MAX);
    assert_eq!(r.present(), [1]);
}

#[test]
fn a_value_that_grew_is_counted_again() {
    let r = rig(100, 100, 0);
    let clip = r.value(1, &[]);
    r.put(1, vec![clip.clone()]);
    r.result(2, 30);
    assert_eq!(r.cache.usage().ram, 30 * MB);
    let Val::Worker { hold: Some(h), .. } = &clip.v else {
        panic!("a resident value has a hold")
    };
    h.measured(&size(1, &[ram(50, 40)]));
    r.cache.resized(h);
    assert_eq!(r.cache.usage().ram, 70 * MB);
    h.measured(&size(1, &[ram(50, 5)]));
    r.cache.resized(h);
    assert_eq!(r.cache.usage().ram, 35 * MB);
}

#[test]
fn bundles_on_the_host_count_as_ram() {
    let r = rig(100, 100, 0);
    let tensor = HostTensor {
        name: "image".into(),
        dtype: "U8".into(),
        shape: vec![3 * MB],
        data: vec![0; 3 * MB as usize],
    };
    let host = Arc::new(HostValue {
        ty: Type::Image,
        meta: ValueMeta::None,
        data: HostData::Bundle(TensorBundle {
            tensors: vec![tensor],
            meta: serde_json::Value::Null,
        }),
    });
    for n in 1..=2 {
        let v = Val::Host(host.clone());
        r.put(n, vec![Value { v, id: [0; 32] }]);
    }
    assert_eq!(r.cache.usage().ram, 3 * MB);
    assert_eq!(r.cache.clear().entries, 0); // `host` is still in use here
    drop(host);
    assert_eq!(r.cache.clear().entries, 2);
    assert_eq!(r.cache.usage(), Usage::default());
}

#[test]
fn results_of_a_stopped_worker_are_forgotten() {
    let r = rig(100, 100, 0);
    r.result(1, 10);
    r.put(2, vec![Value::constant(graft_types::ConstValue::Int(1))]);
    let gone = r.cache.forget(|outs| {
        let mut res = Vec::new();
        outs.values().for_each(|v| v.residents(&mut res));
        !res.is_empty()
    });
    assert_eq!((gone.entries, gone.ram), (1, 10 * MB));
    assert_eq!(r.present(), [2]);
}
