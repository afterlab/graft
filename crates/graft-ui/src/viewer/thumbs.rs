//! The thumbnails on disk: a small JPEG per output with the size and length of the file it shows, under Graft's cache
//! folder (`thumbs`), so a start with thousands of outputs decodes none of them again. A name is made of the file's path,
//! size and time, so a file written anew gets a new one. The store stays under [`LIMIT`]: the ones not looked at for
//! the longest go first, and nothing is written while the disk is short of space.

use image::{ExtendedColorType, RgbaImage, codecs::jpeg::JpegEncoder};
use serde::{Deserialize, Serialize};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// What the store may take: about 10,000 thumbnails.
const LIMIT: u64 = 200 << 20;
/// A clean-up goes this far below the limit, so not every new thumbnail needs one.
const ROOM: u64 = LIMIT / 10;
/// Free space the store leaves on the disk, as the disk cache does.
const KEEP_FREE: u64 = 10 << 30;
/// Quality of the JPEGs: about 15 kB each.
const QUALITY: u8 = 88;
/// A thumbnail that is used is marked so once a day, for the clean-up.
const MARK_AFTER: Duration = Duration::from_secs(24 * 3600);
const FOLDER: &str = "thumbs";
const SUFFIX: &str = ".thumb";
/// Part of every name: raised when thumbnails are drawn otherwise.
const VERSION: u8 = 1;

/// What the list shows of a file besides its picture.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Facts {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
}

pub struct Store {
    dir: PathBuf,
    limit: u64,
    keep_free: u64,
    /// Bytes in the store; none until it was measured.
    used: Mutex<Option<u64>>,
}

static STORE: OnceLock<Store> = OnceLock::new();

/// The store of this session, in the cache folder `cache` names. The first one stays.
pub fn open(cache: &Path) -> &'static Store {
    STORE.get_or_init(|| Store::new(cache.join(FOLDER), LIMIT, KEEP_FREE))
}

/// The store, when there is one (not without an engine, and not in the tests).
pub fn store() -> Option<&'static Store> {
    STORE.get()
}

impl Store {
    fn new(dir: PathBuf, limit: u64, keep_free: u64) -> Self {
        Self { dir, limit, keep_free, used: Mutex::new(None) }
    }

    /// Where the thumbnail of `path` lies while the file is as it is now.
    fn place(&self, path: &Path) -> Option<PathBuf> {
        let meta = fs::metadata(path).ok()?;
        let time = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
        let mut name = blake3::Hasher::new();
        name.update(&[VERSION]);
        name.update(&meta.len().to_le_bytes());
        name.update(&time.as_nanos().to_le_bytes());
        name.update(path.as_os_str().as_encoded_bytes());
        let name = name.finalize().to_hex();
        Some(self.dir.join(&name[..2]).join(format!("{}{SUFFIX}", &name[..40])))
    }

    /// The thumbnail kept for `path`, if it is still that of the file.
    pub fn read(&self, path: &Path) -> Option<(RgbaImage, Facts)> {
        let place = self.place(path)?;
        let bytes = fs::read(&place).ok()?;
        let found = decode(&bytes);
        if found.is_none() {
            // Cut short by a full disk or a crash.
            let _ = fs::remove_file(&place);
            return None;
        }
        let old = fs::metadata(&place).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
        if old.is_some_and(|age| age > MARK_AFTER)
            && let Ok(file) = fs::File::options().write(true).open(&place)
        {
            let _ = file.set_modified(SystemTime::now());
        }
        found
    }

    /// Keeps the thumbnail of `path`. Never an error to anybody: without it the file is only decoded again.
    pub fn write(&self, path: &Path, picture: &RgbaImage, facts: &Facts) {
        let Some(place) = self.place(path) else { return };
        if let Err(e) = self.put(&place, picture, facts) {
            tracing::debug!("a thumbnail was not kept: {e}");
        }
    }

    fn put(&self, place: &Path, picture: &RgbaImage, facts: &Facts) -> io::Result<()> {
        let bytes = encode(picture, facts)?;
        let dir = place.parent().unwrap_or(&self.dir);
        fs::create_dir_all(dir)?;
        if self.keep_free > 0 && graft_registry::download::free_bytes(&self.dir).is_some_and(|free| free < self.keep_free) {
            return Ok(());
        }
        // Whole or not at all: another window may read the same store.
        let part = place.with_extension(format!("part{}", std::process::id()));
        let done = fs::write(&part, &bytes).and_then(|()| fs::rename(&part, place));
        if done.is_err() {
            let _ = fs::remove_file(&part);
            return done;
        }
        let mut used = self.used.lock().unwrap_or_else(|e| e.into_inner());
        let now = match *used {
            Some(used) => used + bytes.len() as u64,
            None => self.files().iter().map(|f| f.1).sum(),
        };
        *used = Some(if now > self.limit { self.clean(self.limit.saturating_sub(ROOM.min(self.limit / 10))) } else { now });
        Ok(())
    }

    /// Everything in the store: path, bytes and when it was last used.
    fn files(&self) -> Vec<(PathBuf, u64, SystemTime)> {
        let folders = fs::read_dir(&self.dir).into_iter().flatten().flatten();
        let files = folders.flat_map(|d| fs::read_dir(d.path()).into_iter().flatten().flatten());
        files
            .filter_map(|f| {
                let meta = f.metadata().ok().filter(|m| m.is_file())?;
                Some((f.path(), meta.len(), meta.modified().unwrap_or(UNIX_EPOCH)))
            })
            .collect()
    }

    /// Deletes the ones not used for the longest until `goal` bytes are left; gives what is left.
    fn clean(&self, goal: u64) -> u64 {
        let mut files = self.files();
        files.sort_by_key(|f| f.2);
        let mut left: u64 = files.iter().map(|f| f.1).sum();
        for (path, bytes, _) in files {
            if left <= goal {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                left -= bytes;
            }
        }
        left
    }
}

/// One line of facts, then the JPEG.
fn encode(picture: &RgbaImage, facts: &Facts) -> io::Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec(facts)?;
    bytes.push(b'\n');
    let rgb: Vec<u8> = picture.pixels().flat_map(|p| [p.0[0], p.0[1], p.0[2]]).collect();
    JpegEncoder::new_with_quality(&mut bytes, QUALITY)
        .encode(&rgb, picture.width(), picture.height(), ExtendedColorType::Rgb8)
        .map_err(io::Error::other)?;
    Ok(bytes)
}

fn decode(bytes: &[u8]) -> Option<(RgbaImage, Facts)> {
    let line = bytes.iter().position(|b| *b == b'\n')?;
    let facts = serde_json::from_slice(&bytes[..line]).ok()?;
    let picture = image::load_from_memory_with_format(&bytes[line + 1..], image::ImageFormat::Jpeg).ok()?;
    Some((picture.into_rgba8(), facts))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(name: &str, limit: u64) -> (PathBuf, Store) {
        let dir = std::env::temp_dir().join(format!("graft-thumbs-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let store = Store::new(dir.join("cache"), limit, 0);
        (dir, store)
    }

    fn picture(v: u8) -> RgbaImage {
        RgbaImage::from_fn(256, 144, |x, y| image::Rgba([v, (x * 7 % 256) as u8, (y * 5 % 256) as u8, 255]))
    }

    #[test]
    fn a_thumbnail_is_found_again_until_its_file_changes() {
        let (dir, store) = store("again", LIMIT);
        let file = dir.join("a.png");
        fs::write(&file, b"one").unwrap();
        let facts = Facts { width: Some(5120), height: Some(2880), duration_ms: Some(900) };
        assert!(store.read(&file).is_none());
        store.write(&file, &picture(200), &facts);
        let (back, found) = store.read(&file).unwrap();
        assert_eq!((back.dimensions(), found), ((256, 144), facts));
        assert!(back.get_pixel(100, 70).0[0].abs_diff(200) < 12);
        assert!(store.files()[0].1 < 60_000, "small: {}", store.files()[0].1);
        fs::write(&file, b"another").unwrap();
        assert!(store.read(&file).is_none(), "written anew");
        let place = store.place(&file).unwrap();
        fs::create_dir_all(place.parent().unwrap()).unwrap();
        fs::write(&place, b"{}\ncut").unwrap();
        assert!(store.read(&file).is_none() && !place.exists(), "a broken one goes");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_store_stays_under_its_limit_and_drops_the_unused_first() {
        let one = encode(&picture(0), &Facts::default()).unwrap().len() as u64;
        let (dir, store) = store("limit", one * 10);
        let files: Vec<PathBuf> = (0..14).map(|i| dir.join(format!("{i}.png"))).collect();
        for (i, file) in files.iter().enumerate() {
            fs::write(file, [i as u8]).unwrap();
            store.write(file, &picture(0), &Facts::default());
            let place = store.place(file).unwrap();
            if let Ok(f) = fs::File::options().write(true).open(place) {
                f.set_modified(UNIX_EPOCH + Duration::from_secs(1000 + i as u64)).unwrap();
            }
            assert!(store.files().iter().map(|f| f.1).sum::<u64>() <= one * 10);
        }
        assert!(store.read(&files[0]).is_none() && store.read(&files[13]).is_some());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn nothing_is_written_on_a_disk_short_of_space() {
        let (dir, mut store) = store("full", LIMIT);
        store.keep_free = u64::MAX;
        let file = dir.join("a.png");
        fs::write(&file, b"x").unwrap();
        store.write(&file, &picture(1), &Facts::default());
        assert!(store.files().is_empty());
        fs::remove_dir_all(dir).unwrap();
    }
}
