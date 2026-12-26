//! The groups of the shipped workflows in the Templates panel: one for each model family, one for what needs no
//! image or video model, and one for the technical tests. A workflow's group comes from the tags it carries:
//! [`TECHNICAL`] first, then the first tag that names a group in [`FAMILIES`].

/// The technical tests: round trips, caches and backends, useful for checking an installation.
pub const TECHNICAL_TESTS: &str = "Technical Tests";

/// Where a workflow goes whose tags name no group (a file somebody added to the examples folder).
pub const OTHER: &str = "Other";

/// Tags of the technical tests.
const TECHNICAL: &[&str] = &["vae", "step cache", "compile", "attention", "memory"];

const TOOLS: &str = "Image and Video Tools";

/// Tag and group, in the order the groups are listed.
const FAMILIES: &[(&str, &str)] = &[
    ("ace_flash", "ACE Music V1 Flash"),
    ("ace_step", "ACE-Step 1.5"),
    ("anima", "Anima"),
    ("flito", "Apple FLiTo"),
    ("sharp", "Apple Sharp"),
    ("chatterbox", "Chatterbox"),
    ("cohere", "Cohere Transcribe"),
    ("tatami", "Comfy Tatami"),
    ("direct3d-v3", "Direct3D-V3"),
    ("dust", "Dust"),
    ("face_restore", "Face restoration"),
    ("flux", "FLUX.1"),
    ("flux2", "FLUX.2"),
    ("flux3", "FLUX 3"),
    ("h3_image_to_splat", "H3 Image to Splat"),
    ("hunyuan3d", "Hunyuan3D 2.1"),
    ("hunyuan", "HunyuanVideo 1.5"),
    ("ideogram-4.6", "Ideogram 4.6"),
    ("kandinsky", "Kandinsky ImageSR"),
    ("kandinsky-vsr", "Kandinsky VSR"),
    ("kokoro", "Kokoro"),
    ("krea-2", "Krea 2"),
    ("loxi-edit", "Loxi-Edit"),
    ("ltx", "LTX-2.5"),
    ("h3", "MiniMax H3"),
    ("h3_image", "MiniMax H3-Image"),
    ("minimax_music3", "MiniMax Music 3"),
    ("mmaudio", "MMAudio"),
    ("moss", "MOSS-Image"),
    ("moss_sfx", "MOSS-SoundEffect"),
    ("omnivoice", "OmniVoice"),
    ("obssplat", "ObsSplat"),
    ("overtone", "Overtone"),
    ("pixal3d", "Pixal3D"),
    ("qwen-image", "Qwen-Image"),
    ("qwen-image-2.1", "Qwen-Image 2.1"),
    ("qwen3_tts", "Qwen3-TTS"),
    ("relayvsr", "RelayVSR"),
    ("sana", "SANA-Video 2.5"),
    ("sand3d", "Sand3D"),
    ("sd15", "SD 1.5"),
    ("sdxl", "SDXL"),
    ("seedvr2", "SeedVR2"),
    ("sensenova", "SenseNova U1.6"),
    ("splat_training", "Splat training"),
    ("stable_audio", "Stable Audio 3"),
    ("stems", "Stem separation"),
    ("taomate-refvsr", "TaoMate-RefVSR"),
    ("trellis2", "TRELLIS.2"),
    ("unlimited-svg", "Unlimited-SVG"),
    ("voxcpm2", "VoxCPM2"),
    ("wan", "Wan"),
    ("whisper", "Whisper"),
    ("yue2", "YuE2"),
    ("zimage", "Z-Image"),
    ("publish", "Publishing"),
    ("image", TOOLS),
    ("video", TOOLS),
    ("media", TOOLS),
    ("matting", TOOLS),
    ("caption", TOOLS),
    ("merge", TOOLS),
    ("segmentation", TOOLS),
    ("preprocessor", TOOLS),
    ("recipe", TOOLS),
];

/// The group the tags name, if any.
pub fn named(tags: &[String]) -> Option<&'static str> {
    if tags.iter().any(|t| TECHNICAL.contains(&t.as_str())) {
        return Some(TECHNICAL_TESTS);
    }
    // A family before the tools: a Wan workflow is tagged `video` too.
    let groups = || {
        tags.iter()
            .filter_map(|t| FAMILIES.iter().find(|(tag, _)| tag == t))
            .map(|(_, group)| *group)
    };
    groups().find(|g| *g != TOOLS).or_else(|| groups().next())
}

/// Every group in the order the panel lists them; the technical tests are last.
pub fn all() -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    for group in FAMILIES
        .iter()
        .map(|(_, g)| *g)
        .chain([OTHER, TECHNICAL_TESTS])
    {
        if !out.contains(&group) {
            out.push(group);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    fn graphs(dir: &Path) -> Vec<PathBuf> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .filter_map(|e| Some(e.ok()?.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "graft"))
            .collect();
        files.sort();
        files
    }

    fn meta(file: &Path) -> serde_json::Value {
        let text = std::fs::read_to_string(file).unwrap();
        let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
        doc["meta"].clone()
    }

    fn tags(file: &Path) -> Vec<String> {
        meta(file)["tags"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|t| t.as_str().map(str::to_owned))
            .collect()
    }

    /// Every template and example of the repository.
    fn shipped() -> Vec<PathBuf> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut files = graphs(&root.join("examples"));
        files.extend(graphs(&root.join("assets/templates")));
        for pack in std::fs::read_dir(root.join("python/plugins"))
            .unwrap()
            .flatten()
        {
            files.extend(graphs(&pack.path().join("examples")));
        }
        assert!(files.len() > 200, "only {} workflows found", files.len());
        files
    }

    /// How the titles of a group name their model: one spelling each.
    fn models(group: &str) -> &'static [&'static str] {
        match group {
            "FLUX.1" => &[
                "FLUX.1 dev",
                "FLUX.1 schnell",
                "FLUX.1 Krea dev",
                "FLUX.1 Kontext dev",
            ],
            "FLUX.2" => &["FLUX.2 dev", "FLUX.2 klein"],
            "FLUX 3" => &["FLUX 3 Image Klein"],
            "Krea 2" => &["Krea 2 Turbo", "Krea 2 Raw"],
            "Qwen-Image" => &["Qwen-Image", "Qwen-Image-Edit", "Qwen-Image-Layered"],
            "Wan" => &["Wan 2.1", "Wan 2.2"],
            "Z-Image" => &["Z-Image Turbo", "Z-Image Base"],
            _ => &[],
        }
    }

    #[test]
    fn titles_name_the_model_one_way_and_tell_workflows_apart() {
        let mut seen = std::collections::HashMap::new();
        let mut wrong = Vec::new();
        for file in shipped() {
            let title = meta(&file)["title"].as_str().unwrap_or_default().to_owned();
            let group = named(&tags(&file)).unwrap_or(OTHER);
            let names = match models(group) {
                [] => vec![group],
                names => names.to_vec(),
            };
            let starts = |name: &&str| {
                title
                    .strip_prefix(*name)
                    .is_some_and(|r| r.starts_with(' '))
            };
            if ![TOOLS, TECHNICAL_TESTS, OTHER, "Publishing"].contains(&group)
                && !names.iter().any(starts)
            {
                wrong.push(format!("{title:?} does not start with one of {names:?}"));
            }
            if ["img2img", "fp8", "safetensors", "Q4_"]
                .iter()
                .any(|w| title.contains(w))
            {
                wrong.push(format!(
                    "{title:?} names a file format or is not in plain words"
                ));
            }
            if let Some(other) = seen.insert(title.to_lowercase(), file.clone()) {
                wrong.push(format!("{title:?} is the title of {other:?} and {file:?}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn every_shipped_workflow_has_a_group() {
        let files = shipped();
        let listed = all();
        let lost: Vec<_> = files
            .iter()
            .filter(|f| !named(&tags(f)).is_some_and(|g| g != OTHER && listed.contains(&g)))
            .collect();
        assert!(lost.is_empty(), "no tag names a group in {lost:?}");
    }

    /// The relative file paths anywhere in `value` (`{"path": "input/fox.jpg"}`).
    fn paths(value: &serde_json::Value, found: &mut Vec<String>) {
        match value {
            serde_json::Value::Object(map) => {
                for (key, value) in map {
                    match value.as_str() {
                        Some(path) if key == "path" => found.push(path.to_owned()),
                        _ => paths(value, found),
                    }
                }
            }
            serde_json::Value::Array(list) => list.iter().for_each(|v| paths(v, found)),
            _ => {}
        }
    }

    /// Opening an example and pressing Run must not stop at a picture, clip or sound that was never shipped. An
    /// example reads its files from its own folder, a template from the folder of the examples.
    #[test]
    fn every_file_a_shipped_workflow_names_is_shipped() {
        let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        let (mut seen, mut lost) = (0, Vec::new());
        for file in shipped() {
            let doc: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
            let dir = if file.components().any(|c| c.as_os_str() == "templates") {
                &*examples
            } else {
                file.parent().unwrap()
            };
            let mut named = Vec::new();
            paths(&doc["nodes"], &mut named);
            seen += named.len();
            lost.extend(
                named
                    .iter()
                    .filter(|p| !dir.join(p).is_file())
                    .map(|p| format!("{}: {p}", file.display())),
            );
        }
        assert!(lost.is_empty(), "not shipped:\n{}", lost.join("\n"));
        assert!(
            seen > 60,
            "only {seen} files found in the shipped workflows"
        );
    }

    #[test]
    fn a_family_wins_over_the_tools_and_a_test_over_both() {
        let of = |tags: &[&str]| named(&tags.iter().map(|t| (*t).to_owned()).collect::<Vec<_>>());
        assert_eq!(of(&["video", "wan", "example"]), Some("Wan"));
        assert_eq!(of(&["flux", "sdxl", "mixed"]), Some("FLUX.1"));
        assert_eq!(of(&["h3_image", "edit"]), Some("MiniMax H3-Image"));
        assert_eq!(of(&["image", "scale"]), Some(TOOLS));
        assert_eq!(of(&["vae", "wan", "video"]), Some(TECHNICAL_TESTS));
        assert_eq!(of(&["sdxl", "step cache"]), Some(TECHNICAL_TESTS));
        assert_eq!(of(&["mine"]), None);
        assert_eq!(all().last(), Some(&TECHNICAL_TESTS));
    }
}
