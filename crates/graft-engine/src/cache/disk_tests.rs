//! What an entry costs in memory and in looks at the folder, and which one goes first.

use super::*;
use graft_workers::{HostTensor, TensorBundle};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    time::Duration,
};

/// Counts what each thread holds, for [`peak_of`].
struct Counting;

#[global_allocator]
static COUNTING: Counting = Counting;

thread_local! {
    /// What this thread holds now and the most it held.
    static HELD: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
}

fn count(by: isize) {
    let _ = HELD.try_with(|held| {
        let (now, most) = held.get();
        held.set((now + by, most.max(now + by)));
    });
}

// SAFETY: every call goes to the system's allocator as it came.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        // SAFETY: the caller's promises are those the system's allocator asks for.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        // SAFETY: as above.
        unsafe { System.dealloc(at, layout) }
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // Both are there while it is copied.
        count(size as isize);
        count(-(layout.size() as isize));
        // SAFETY: as above.
        unsafe { System.realloc(at, layout, size) }
    }
}

/// What `f` gives, and the most memory this thread took for it beyond what it had.
fn peak_of<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = HELD.get().0;
    HELD.set((before, before));
    let made = f();
    (made, (HELD.get().1 - before) as usize)
}

type Ports = Vec<(PortName, Item, Ident)>;

fn key(n: u32) -> CacheKey {
    CacheKey(*blake3::hash(&n.to_le_bytes()).as_bytes())
}

fn frames(tensors: Vec<(&str, Vec<u8>)>) -> Ports {
    let tensor = |(name, data): (&str, Vec<u8>)| HostTensor {
        name: name.into(),
        dtype: "U8".into(),
        shape: vec![data.len() as u64],
        data,
    };
    let value = HostValue {
        ty: Type::Image,
        meta: ValueMeta::None,
        data: HostData::Bundle(TensorBundle {
            tensors: tensors.into_iter().map(tensor).collect(),
            meta: serde_json::json!({"fps": 24}),
        }),
    };
    let item = Item::Bundle(Arc::new(value));
    vec![(PortName::new("image"), item, [0; 32])]
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("graft-disk-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn bundle(outs: &BTreeMap<PortName, Value>) -> &TensorBundle {
    match &outs[&PortName::new("image")].v {
        Val::Host(h) => h.bundle().expect("a bundle"),
        other => panic!("{other:?}"),
    }
}

/// A long video is written and read piece by piece: nothing of it is there twice.
#[test]
fn a_large_entry_takes_no_memory_beside_itself() {
    const MB: usize = 1 << 20;
    let dir = folder("large");
    let cache = DiskCache::new(dir.clone(), u64::MAX);
    let video = frames(vec![("a", vec![3; 150 * MB]), ("b", vec![5; 50 * MB])]);
    let (stored, wrote) = peak_of(|| cache.store(&key(1), video, Vec::new()));
    assert!(stored.unwrap() > 200 * MB as u64);
    let (read, held) = peak_of(|| cache.load(&key(1)));
    let read = read.expect("an entry");
    assert_eq!(bundle(&read).data_len(), 200 * MB as u64);
    let read = held - 200 * MB;
    assert!(wrote < 20 * MB, "writing took {} MB more", wrote / MB);
    assert!(read < 20 * MB, "reading took {} MB more", read / MB);
    let _ = std::fs::remove_dir_all(&dir);
}

/// An entry as 0.1.6 wrote it: it is read, and a new one holds the same. The order of the header's keys is no part of it:
/// it follows how `serde_json` is built (a build of the whole workspace keeps the order of insertion).
#[test]
fn an_entry_of_0_1_6_is_read_and_written_the_same() {
    let dir = folder("old-entry");
    let cache = DiskCache::new(dir.clone(), u64::MAX);
    let tensors = || vec![("z", vec![1, 2, 3]), ("a", vec![4, 5])];
    let header = r#"{"__metadata__":{"graft.bundle":"{\"fps\":24}","graft.order":"[\"z\",\"a\"]"},"a":{"data_offsets":[3,5],"dtype":"U8","shape":[2]},"z":{"data_offsets":[0,3],"dtype":"U8","shape":[3]}}"#;
    let mut text = header.as_bytes().to_vec();
    while !text.len().is_multiple_of(8) {
        text.push(b' ');
    }
    let mut old = (text.len() as u64).to_le_bytes().to_vec();
    old.extend(&text);
    old.extend([1, 2, 3, 4, 5]);
    cache.store(&key(1), frames(tensors()), Vec::new()).unwrap();
    let file = cache.entry_dir(&key(1)).join("t1.safetensors");
    let parts = |bytes: &[u8]| {
        let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + len]).unwrap();
        (len, header, bytes[8 + len..].to_vec())
    };
    assert_eq!(parts(&std::fs::read(&file).unwrap()), parts(&old));
    std::fs::write(&file, &old).unwrap();
    let read = cache.load(&key(1)).expect("an entry");
    let names: Vec<&str> = bundle(&read).tensors.iter().map(|t| &*t.name).collect();
    assert_eq!(names, ["z", "a"]);
    assert_eq!(bundle(&read).tensors[0].data, [1, 2, 3]);
    assert_eq!(bundle(&read).tensors[1].data, [4, 5]);
    for (tensor, shape) in bundle(&read).tensors.iter().zip([3, 2]) {
        assert_eq!((&*tensor.dtype, &tensor.shape[..]), ("U8", &[shape][..]));
    }
    assert_eq!(bundle(&read).meta, serde_json::json!({"fps": 24}));
    // One byte of it is another: the entry is dropped.
    *old.last_mut().unwrap() = 9;
    std::fs::write(&file, &old).unwrap();
    assert!(cache.load(&key(1)).is_none());
    assert_eq!(cache.usage().0, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// An entry is added to the total that is known: the folder is looked through once, and again when it is full.
#[test]
fn storing_does_not_look_through_the_folder() {
    let dir = folder("walks");
    let cache = DiskCache::new(dir.clone(), u64::MAX);
    let store = |n: u32| {
        let small = frames(vec![("a", vec![1; 1000])]);
        cache.store(&key(n), small, Vec::new()).unwrap()
    };
    let one = store(0);
    for n in 1..1000 {
        store(n);
    }
    let walks = || cache.walks.swap(0, Ordering::SeqCst);
    assert!(walks() <= 1, "1000 entries");
    store(1000);
    assert_eq!(walks(), 0);
    assert_eq!(cache.known(), cache.usage().1);
    walks();
    cache.set_limit(1001 * one + one / 2);
    store(1001);
    store(1002);
    assert!(walks() >= 1, "over the limit");
    assert!(cache.usage().1 <= 1001 * one + one / 2);
    assert!(cache.load(&key(1002)).is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Two engines on one cache, each storing without the other's word: the limit is that of both together.
#[test]
fn the_limit_holds_with_two_engines_on_one_cache() {
    let dir = folder("two");
    let limit = 20_000;
    let engines = [(); 2].map(|()| DiskCache::new(dir.clone(), limit));
    for n in 0..60u32 {
        // One after the other, and runs of each alone.
        let of = if n < 30 { n % 2 } else { n / 10 % 2 };
        let small = frames(vec![("a", vec![1; 1000])]);
        engines[of as usize]
            .store(&key(n), small, Vec::new())
            .unwrap();
        let there: u64 = engines[0].entries().iter().map(|(_, b, _)| b).sum();
        assert!(there <= limit, "{there} bytes after {n}");
    }
    assert!(engines[0].entries().len() > 5, "and it is used");
    let _ = std::fs::remove_dir_all(&dir);
}

/// An entry is replaced while others read it: they get the one or the other, whole, and the new one stays.
#[test]
fn an_entry_can_be_replaced_while_it_is_read() {
    let dir = folder("replace");
    let cache = DiskCache::new(dir.clone(), u64::MAX);
    let made = |n: u8| frames(vec![("a", vec![n; 200_000])]);
    cache.store(&key(1), made(0), Vec::new()).unwrap();
    assert_eq!(cache.store(&key(1), made(1), Vec::new()).unwrap(), 0);
    std::thread::scope(|s| {
        let read = || {
            for _ in 0..200 {
                if let Some(outs) = cache.load(&key(1)) {
                    let data = &bundle(&outs).tensors[0].data;
                    assert!(data.iter().all(|b| *b == data[0]));
                }
            }
        };
        s.spawn(read);
        s.spawn(read);
        for n in 1..=100 {
            assert!(cache.replace(&key(1), made(n), Vec::new()).unwrap() > 0);
        }
    });
    let last = cache.load(&key(1)).expect("an entry");
    assert_eq!(bundle(&last).tensors[0].data[0], 100);
    assert_eq!(cache.usage().0, 1);
    assert_eq!(std::fs::read_dir(dir.join("tmp")).unwrap().count(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// What was read last goes last. On Windows the time of an entry is set only through a handle that may write.
#[test]
fn what_was_just_read_is_the_last_to_go() {
    let dir = folder("used");
    let cache = DiskCache::new(dir.clone(), u64::MAX);
    let store = |n: u32| cache.store(&key(n), frames(vec![("a", vec![1; 1000])]), Vec::new());
    for n in 1..=3 {
        store(n).unwrap();
        let entry = std::fs::OpenOptions::new()
            .write(true)
            .open(cache.entry_dir(&key(n)).join(ENTRY));
        let then = SystemTime::now() - Duration::from_secs(1000 - u64::from(n));
        entry.unwrap().set_modified(then).unwrap();
    }
    assert!(cache.load(&key(1)).is_some());
    let (_, bytes) = cache.usage();
    cache.set_limit(bytes / 2);
    cache.enforce();
    assert!(cache.load(&key(1)).is_some(), "the oldest, but just read");
    assert!(cache.load(&key(2)).is_none() && cache.load(&key(3)).is_none());
    let _ = std::fs::remove_dir_all(&dir);
}
