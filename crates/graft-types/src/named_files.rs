//! The files that a file names itself: the maps of a material (`material.json`), the buffers and pictures of a glTF or GLB
//! file, the material files of an OBJ file and the pictures of those. What reads such a file reads them too.

use serde_json::Value;
use std::{
    collections::HashMap,
    fs::File,
    io::{BufRead, BufReader, Read, Seek},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::SystemTime,
};

/// A larger file is no material and no scene that Graft reads.
const MOST: u64 = 1 << 30;
/// Files whose names are kept.
const KEEP: usize = 4096;

type Known = HashMap<PathBuf, (u64, Option<SystemTime>, Arc<Vec<PathBuf>>)>;
static KNOWN: Mutex<Option<Known>> = Mutex::new(None);

/// The files that the one at `path` names, as it names them: none of them is looked at. A file is read once until it
/// changes.
pub(crate) fn named_in(path: &Path) -> Arc<Vec<PathBuf>> {
    let Ok(about) = std::fs::metadata(path) else {
        return Arc::default();
    };
    if !about.is_file() {
        return Arc::default();
    }
    let (size, written) = (about.len(), about.modified().ok());
    let lock = || KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((s, w, names)) = lock().get_or_insert_default().get(path)
        && (*s, *w) == (size, written)
        && w.is_some()
    {
        return names.clone();
    }
    let dir = path.parent().unwrap_or(Path::new(""));
    let names = names(path, size).unwrap_or_default();
    let names: Vec<PathBuf> = names.iter().map(|n| dir.join(n)).collect();
    let names = Arc::new(names);
    let mut known = lock();
    let known = known.get_or_insert_default();
    if known.len() >= KEEP {
        known.clear();
    }
    known.insert(path.to_path_buf(), (size, written, names.clone()));
    names
}

fn names(path: &Path, size: u64) -> std::io::Result<Vec<String>> {
    let ending = path.extension().unwrap_or_default().to_string_lossy();
    let mut file = File::open(path)?;
    match ending.to_ascii_lowercase().as_str() {
        "obj" => return lines(file, |key| key == "mtllib"),
        "mtl" => {
            return lines(file, |key| {
                key.starts_with("map_") || PICTURES.contains(&key)
            });
        }
        _ => {}
    }
    // The rest is told by its content, as the readers of scenes do.
    let mut head = [0u8; 64];
    let n = file.read(&mut head)?;
    let head = &head[..n];
    let json: Value = if head.starts_with(b"glTF") && n >= 20 {
        // Its first chunk is the JSON.
        let length = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
        file.seek(std::io::SeekFrom::Start(20))?;
        serde_json::from_reader(BufReader::new(file).take(length.into()))?
    } else if head.trim_ascii_start().starts_with(b"{") && size <= MOST {
        file.rewind()?;
        serde_json::from_reader(BufReader::new(file))?
    } else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for part in ["buffers", "images"] {
        let listed = json[part].as_array().into_iter().flatten();
        out.extend(listed.filter_map(|one| one["uri"].as_str()).flat_map(uri));
    }
    if json["format"] == "graft.material" {
        let maps = json["maps"].as_object().into_iter().flatten();
        out.extend(maps.filter_map(|(_, name)| name.as_str().map(str::to_owned)));
    }
    Ok(out)
}

/// The words of a material file that name a picture, but for those that begin with `map_`.
const PICTURES: [&str; 5] = ["bump", "disp", "decal", "refl", "norm"];

/// The names in the lines of an OBJ file or its material file that begin with such a word. Readers do not agree on names
/// with spaces and on options before them: the whole rest of the line counts, and each word of it.
fn lines(file: File, is: impl Fn(&str) -> bool) -> std::io::Result<Vec<String>> {
    let (mut reader, mut line, mut out) = (BufReader::new(file), Vec::new(), Vec::new());
    while reader.read_until(b'\n', &mut line)? > 0 {
        // Most lines are numbers.
        if line
            .trim_ascii_start()
            .first()
            .is_some_and(u8::is_ascii_alphabetic)
        {
            let text = String::from_utf8_lossy(&line);
            let text = text.trim();
            let (key, rest) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
            if is(&key.to_ascii_lowercase()) && !rest.is_empty() {
                let words: Vec<&str> = rest.split_whitespace().collect();
                out.push(words.join(" "));
                if words.len() > 1 {
                    out.extend(words.into_iter().map(str::to_owned));
                }
            }
        }
        line.clear();
    }
    // Windows names in a file that may be read anywhere.
    let both = |name: String| [name.replace('\\', "/"), name];
    let mut out: Vec<String> = out.into_iter().flat_map(both).collect();
    out.sort();
    out.dedup();
    Ok(out)
}

/// The path in a `uri`, as it is and with its `%20` read; none for data in the file itself or an address.
fn uri(uri: &str) -> Vec<String> {
    let path = uri.strip_prefix("file://").or(uri.strip_prefix("file:"));
    if path.is_none() && uri.starts_with("data:") {
        return Vec::new();
    }
    let path = path.unwrap_or(uri);
    let plain = percent_decoded(path);
    match plain == path {
        true => vec![plain],
        false => vec![path.to_owned(), plain],
    }
}

fn percent_decoded(text: &str) -> String {
    let (bytes, mut out, mut at) = (text.as_bytes(), Vec::new(), 0);
    while at < bytes.len() {
        let hex = bytes.get(at + 1..at + 3).filter(|_| bytes[at] == b'%');
        let hex = hex.and_then(|h| std::str::from_utf8(h).ok());
        match hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
            Some(byte) => {
                out.push(byte);
                at += 3;
            }
            None => {
                out.push(bytes[at]);
                at += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}
