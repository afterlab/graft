//! Reading a saved material: the JSON file names its maps (plain file names beside it), its normal
//! convention and how often it repeats across a surface. A map the file does not name gets the value
//! the Make material node gives it.

use std::{
    io::Read,
    path::{Path, PathBuf},
};

use crate::media::mesh::load::Texture;

/// The largest description and the largest map read.
const MAX_JSON_BYTES: u64 = 64 * 1024;
const MAX_MAP_BYTES: u64 = 256 << 20;
/// How much of a `.json` file is read to tell a material from other JSON.
const SNIFF_BYTES: u64 = 256;

/// The maps of a material, in the order of the viewer's menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Map {
    BaseColor,
    Normal,
    Height,
    Roughness,
    Ao,
    Metallic,
}

impl Map {
    pub const ALL: [Map; 6] = [
        Map::BaseColor,
        Map::Normal,
        Map::Height,
        Map::Roughness,
        Map::Ao,
        Map::Metallic,
    ];

    /// The key in `material.json` and the suffix of the map's file.
    pub fn key(self) -> &'static str {
        match self {
            Map::BaseColor => "basecolor",
            Map::Normal => "normal",
            Map::Height => "height",
            Map::Roughness => "roughness",
            Map::Ao => "ao",
            Map::Metallic => "metallic",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Map::BaseColor => "Base colour",
            Map::Normal => "Normal",
            Map::Height => "Height",
            Map::Roughness => "Roughness",
            Map::Ao => "Ambient occlusion",
            Map::Metallic => "Metallic",
        }
    }
}

/// A material ready to draw.
pub struct Material {
    pub name: String,
    /// Whether the normal map's green points down the picture (DirectX) instead of up (OpenGL).
    pub directx: bool,
    /// How often the material repeats across a surface, as saved.
    pub tiling: u32,
    /// The decoded maps, indexed as [`Map::ALL`].
    pub maps: [Option<Texture>; 6],
    /// The files of the maps the material names.
    pub files: Vec<(Map, PathBuf)>,
}

impl Material {
    pub fn map(&self, map: Map) -> Option<&Texture> {
        self.maps[map as usize].as_ref()
    }

    /// Short facts for the viewer's strip.
    pub fn facts(&self) -> String {
        let size = self
            .map(Map::BaseColor)
            .map_or_else(String::new, |t| format!("{} \u{d7} {} \u{b7} ", t.width, t.height));
        let green = if self.directx { "DirectX" } else { "OpenGL" };
        let metal = if self.map(Map::Metallic).is_some() {
            " \u{b7} metallic"
        } else {
            ""
        };
        format!("{size}{green} normals{metal}")
    }
}

/// Whether `path` is a saved material: a `.json` file that says so in its first bytes.
pub fn is_material(path: &Path) -> bool {
    let json = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if !json {
        return false;
    }
    let mut head = Vec::new();
    let read = std::fs::File::open(path).and_then(|f| f.take(SNIFF_BYTES).read_to_end(&mut head));
    read.is_ok()
        && String::from_utf8_lossy(&head)
            .split_whitespace()
            .collect::<String>()
            .contains("\"format\":\"graft.material\"")
}

/// The map files a material names, with the folder they are in. Names that leave the folder are refused.
fn named(path: &Path, doc: &serde_json::Value) -> Result<Vec<(Map, PathBuf)>, String> {
    let maps = doc
        .get("maps")
        .and_then(|m| m.as_object())
        .ok_or("the material names no maps")?;
    let dir = path.parent().unwrap_or(Path::new(""));
    let mut files = Vec::new();
    for map in Map::ALL {
        let Some(name) = maps.get(map.key()) else {
            continue;
        };
        let name = name
            .as_str()
            .filter(|n| !n.is_empty() && !n.contains(['/', '\\', ':']) && *n != "..")
            .ok_or_else(|| format!("the {} map is not a file name", map.key()))?;
        files.push((map, dir.join(name)));
    }
    if files.first().map(|f| f.0) != Some(Map::BaseColor) {
        return Err("the material has no base colour map".into());
    }
    Ok(files)
}

fn document(path: &Path) -> Result<serde_json::Value, String> {
    let mut text = String::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(MAX_JSON_BYTES).read_to_string(&mut text))
        .map_err(|e| e.to_string())?;
    let doc: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("not a material: {e}"))?;
    if doc.get("format").and_then(|f| f.as_str()) != Some("graft.material") {
        return Err("not a Graft material".into());
    }
    if doc.get("version").and_then(serde_json::Value::as_u64) != Some(1) {
        return Err("a newer material than this Graft reads".into());
    }
    Ok(doc)
}

/// The map files of the material at `path` (none when it is not one).
pub fn map_files(path: &Path) -> Vec<PathBuf> {
    document(path)
        .and_then(|doc| named(path, &doc))
        .map(|files| files.into_iter().map(|f| f.1).collect())
        .unwrap_or_default()
}

fn decode(path: &Path) -> Result<Texture, String> {
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let fail = |e: String| format!("{name}: {e}");
    let length = std::fs::metadata(path)
        .map_err(|e| fail(e.to_string()))?
        .len();
    if length > MAX_MAP_BYTES {
        return Err(fail("the map is too large".into()));
    }
    let mut reader = image::ImageReader::open(path)
        .and_then(image::ImageReader::with_guessed_format)
        .map_err(|e| fail(e.to_string()))?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(1 << 30);
    reader.limits(limits);
    let image = reader.decode().map_err(|e| fail(e.to_string()))?;
    Ok(Texture::from_image(image))
}

/// Read the material at `path` and its maps.
pub fn load(path: &Path) -> Result<Material, String> {
    let doc = document(path)?;
    let files = named(path, &doc)?;
    let mut maps: [Option<Texture>; 6] = Default::default();
    for (map, file) in &files {
        maps[*map as usize] = Some(decode(file)?);
    }
    let directx = match doc.get("normal_convention").and_then(|c| c.as_str()) {
        Some("directx") => true,
        Some("opengl") | None => false,
        Some(other) => return Err(format!("unknown normal convention {other:?}")),
    };
    let tiling = doc
        .get("tiling")
        .and_then(serde_json::Value::as_u64)
        .map_or(1, |t| t.clamp(1, 16) as u32);
    let name = doc
        .get("name")
        .and_then(|n| n.as_str())
        .unwrap_or("material")
        .to_owned();
    Ok(Material {
        name,
        directx,
        tiling,
        maps,
        files,
    })
}

/// Save the material at `from` again as `to` (a `.json` file): the maps are copied byte for byte beside
/// it, named after it.
pub fn save_copy(from: &Path, to: &Path) -> Result<(), String> {
    let mut doc = document(from)?;
    let files = named(from, &doc)?;
    let stem = to
        .file_stem()
        .map_or_else(|| "material".to_owned(), |s| s.to_string_lossy().into_owned());
    let dir = to.parent().unwrap_or(Path::new(""));
    let mut maps = serde_json::Map::new();
    for (map, file) in files {
        let name = format!("{stem}_{}.png", map.key());
        let target = dir.join(&name);
        // Saving over itself must not empty the map.
        if std::fs::canonicalize(&target).ok() != std::fs::canonicalize(&file).ok() || !target.exists() {
            std::fs::copy(&file, &target).map_err(|e| format!("{name}: {e}"))?;
        }
        maps.insert(map.key().to_owned(), name.into());
    }
    doc["maps"] = maps.into();
    doc["name"] = stem.into();
    // "format" stays first: it is what tells a material from other JSON.
    let body = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
    std::fs::write(to, with_format_first(&body)).map_err(|e| e.to_string())
}

/// serde_json keeps object keys sorted unless told otherwise, so the format line is moved to the front.
fn with_format_first(pretty: &str) -> String {
    const LINE: &str = "\"format\": \"graft.material\"";
    let rest = pretty
        .replace(&format!("  {LINE},\n"), "")
        .replace(&format!(",\n  {LINE}"), "");
    rest.replacen("{\n", &format!("{{\n  {LINE},\n"), 1) + "\n"
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{Map, is_material, load, map_files, save_copy};
    use std::path::{Path, PathBuf};

    /// A 4 x 4 material: the four quarters of the base colour differ, a flat normal map, the given rest.
    pub(crate) fn material(dir: &Path, convention: &str, extra: &[(&str, [u8; 3])]) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let base = image::RgbImage::from_fn(4, 4, |x, y| {
            image::Rgb(match (x < 2, y < 2) {
                (true, true) => [220, 40, 40],
                (false, true) => [40, 220, 40],
                (true, false) => [40, 40, 220],
                (false, false) => [230, 230, 230],
            })
        });
        base.save(dir.join("m_basecolor.png")).unwrap();
        let mut maps = vec!["\"basecolor\": \"m_basecolor.png\"".to_owned()];
        for (key, value) in extra {
            image::RgbImage::from_pixel(4, 4, image::Rgb(*value))
                .save(dir.join(format!("m_{key}.png")))
                .unwrap();
            maps.push(format!("\"{key}\": \"m_{key}.png\""));
        }
        let json = dir.join("material.json");
        std::fs::write(
            &json,
            format!(
                "{{\n  \"format\": \"graft.material\", \"version\": 1, \"name\": \"m\", \"tiling\": 2,\n  \"normal_convention\": \"{convention}\", \"maps\": {{{}}}\n}}",
                maps.join(", ")
            ),
        )
        .unwrap();
        json
    }

    fn temp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("graft-material-{name}-{}", std::process::id()))
    }

    #[test]
    fn a_material_is_read_saved_again_and_told_from_other_json() {
        let dir = temp("load");
        let json = material(&dir, "directx", &[("normal", [128, 128, 255]), ("metallic", [255; 3])]);
        assert!(is_material(&json));
        let m = load(&json).unwrap();
        assert!(m.directx && m.tiling == 2 && m.name == "m");
        assert!(m.map(Map::Metallic).is_some() && m.map(Map::Ao).is_none());
        assert_eq!(map_files(&json).len(), 3);

        let copy = dir.join("out");
        std::fs::create_dir_all(&copy).unwrap();
        let saved = copy.join("brick.json");
        save_copy(&json, &saved).unwrap();
        assert!(is_material(&saved));
        let again = load(&saved).unwrap();
        assert_eq!(again.name, "brick");
        for (map, file) in &again.files {
            let from = dir.join(format!("m_{}.png", map.key()));
            assert_eq!(std::fs::read(file).unwrap(), std::fs::read(from).unwrap());
        }
        // Over itself: nothing is lost.
        save_copy(&saved, &saved).unwrap();
        save_copy(&saved, &saved).unwrap();
        assert_eq!(load(&saved).unwrap().files.len(), 3);

        let other = dir.join("other.json");
        std::fs::write(&other, "{\"format\": \"something\"}").unwrap();
        assert!(!is_material(&other) && load(&other).is_err());
        std::fs::write(&other, "{\"format\":\"graft.material\",\"version\":1,\"maps\":{\"basecolor\":\"../x.png\"}}").unwrap();
        assert!(load(&other).is_err_and(|e| e.contains("not a file name")));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
