//! Display labels: ids are lowercase (`strength_model`, `loaders/flux`) in files, the API and MCP;
//! the UI shows them as words (`Strength Model`, `Loaders / FLUX`). An explicit label from the
//! manifest wins; otherwise the id is title-cased with a table of terms that have a fixed spelling.

/// Terms written the same way everywhere: lowercase id word, display form.
const TERMS: &[(&str, &str)] = &[
    ("vae", "VAE"),
    ("cfg", "CFG"),
    ("lora", "LoRA"),
    ("loras", "LoRAs"),
    ("lycoris", "LyCORIS"),
    ("loha", "LoHa"),
    ("controlnet", "ControlNet"),
    ("ip-adapter", "IP-Adapter"),
    ("ipadapter", "IP-Adapter"),
    ("flux", "FLUX"),
    ("sdxl", "SDXL"),
    ("sd", "SD"),
    ("sd3", "SD3"),
    ("clip", "CLIP"),
    ("t5", "T5"),
    ("unet", "UNet"),
    ("dit", "DiT"),
    ("io", "I/O"),
    ("i/o", "I/O"),
    ("id", "ID"),
    ("ids", "IDs"),
    ("png", "PNG"),
    ("jpeg", "JPEG"),
    ("jpg", "JPG"),
    ("gguf", "GGUF"),
    ("onnx", "ONNX"),
    ("sam", "SAM"),
    ("rgb", "RGB"),
    ("rgba", "RGBA"),
    ("hdr", "HDR"),
    ("lut", "LUT"),
    ("luts", "LUTs"),
    ("fps", "FPS"),
    ("url", "URL"),
    ("gpu", "GPU"),
    ("cpu", "CPU"),
    ("vram", "VRAM"),
    ("llm", "LLM"),
    ("ai", "AI"),
    ("mcp", "MCP"),
    ("json", "JSON"),
    ("ffmpeg", "FFmpeg"),
    ("3d", "3D"),
    ("abc", "ABC"),
    ("api", "API"),
    ("bpm", "BPM"),
    ("crf", "CRF"),
    ("db", "dB"),
    ("dcw", "DCW"),
    ("dpi", "DPI"),
    ("fov", "FOV"),
    ("g2p", "G2P"),
    ("icc", "ICC"),
    ("instantid", "InstantID"),
    ("kv", "KV"),
    ("lm", "LM"),
    ("lufs", "LUFS"),
    ("mmaudio", "MMAudio"),
    ("prores", "ProRes"),
    ("pulid", "PuLID"),
    ("s3", "S3"),
    ("stg", "STG"),
    ("stt", "STT"),
    ("tts", "TTS"),
];

fn term(word: &str) -> Option<&'static str> {
    let lower = word.to_ascii_lowercase();
    TERMS
        .iter()
        .find(|(id, _)| *id == lower)
        .map(|(_, shown)| *shown)
}

fn capitalise(word: &str) -> String {
    let mut chars = word.chars();
    chars
        .next()
        .map_or_else(String::new, |c| c.to_uppercase().chain(chars).collect())
}

/// One word of an id: a known term, else capitalised.
fn word(w: &str) -> String {
    term(w).map_or_else(|| capitalise(w), str::to_owned)
}

/// The same inside a sentence: "text encoder", "LoRA".
pub fn sentence(id: &str) -> String {
    let small = |w: &str| match term(w) {
        Some(shown) => shown.to_owned(),
        None => w.to_lowercase(),
    };
    words(id)
        .split(' ')
        .map(small)
        .collect::<Vec<_>>()
        .join(" ")
}

/// A name made of words: `_`, spaces and `.` separate (`image.2` is "Image 2"); a hyphenated name that is a
/// known term (`ip-adapter`) stays one word, any other hyphen separates words too.
pub fn words(id: &str) -> String {
    if let Some(shown) = term(id) {
        return shown.to_owned();
    }
    id.split(['_', ' ', '.'])
        .filter(|w| !w.is_empty())
        .map(|w| {
            term(w).map_or_else(
                || w.split('-').map(word).collect::<Vec<_>>().join("-"),
                str::to_owned,
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Tags with a fixed spelling (model families and terms that title-casing gets wrong).
const TAGS: &[(&str, &str)] = &[
    ("qwen-image-2.1", "Qwen-Image 2.1"),
    ("qwen-image", "Qwen-Image"),
    ("sd15", "SD 1.5"),
    ("sd-1.5", "SD 1.5"),
    ("zimage", "Z-Image"),
    ("z-image", "Z-Image"),
    ("krea-2", "Krea 2"),
    ("krea2", "Krea 2"),
    ("flito", "Apple FLiTo"),
    ("flux1", "FLUX.1"),
    ("xy-grid", "XY Grid"),
    ("xy grid", "XY Grid"),
    ("flux2", "FLUX.2"),
    ("flux3", "FLUX 3"),
    ("img2img", "img2img"),
    ("text-to-image", "Text to Image"),
    ("hires-fix", "Hires Fix"),
    ("apg", "APG"),
    ("nag", "NAG"),
    ("2k", "2K"),
    ("ace_flash", "ACE Music V1 Flash"),
    ("ace_step", "ACE-Step"),
    ("birefnet", "BiRefNet"),
    ("dype", "DyPE"),
    ("h3_image", "H3 Image"),
    ("humo", "HuMo"),
    ("hunyuan3d", "Hunyuan3D"),
    ("ic-lora", "IC-LoRA"),
    ("ltx", "LTX"),
    ("magref", "MAGREF"),
    ("minimax_music3", "MiniMax Music 3"),
    ("moss", "MOSS"),
    ("moss_sfx", "MOSS-SoundEffect"),
    ("obssplat", "ObsSplat"),
    ("loxi-edit", "Loxi-Edit"),
    ("overtone", "Overtone"),
    ("pixal3d", "Pixal3D"),
    ("direct3d-v3", "Direct3D-V3"),
    ("dust", "Dust"),
    ("qwen3_tts", "Qwen3-TTS"),
    ("relayvsr", "RelayVSR"),
    ("sam3", "SAM 3"),
    ("sand3d", "Sand3D"),
    ("tatami", "Comfy Tatami"),
    ("pbr", "PBR"),
    ("sharp", "Apple Sharp"),
    ("seedvr2", "SeedVR2"),
    ("trellis2", "TRELLIS.2"),
    ("vace", "VACE"),
    ("yue2", "YuE2"),
];

/// A template or graph tag as a chip shows it: a family or term from the table (`qwen-image-2.1` reads
/// "Qwen-Image 2.1"), else the tag's words. A `.` inside a tag is part of a version and never splits it.
pub fn tag(tag: &str) -> String {
    let lower = tag.trim().to_ascii_lowercase();
    if let Some((_, shown)) = TAGS.iter().find(|(id, _)| *id == lower) {
        return (*shown).to_owned();
    }
    if let Some(shown) = term(&lower) {
        return shown.to_owned();
    }
    lower
        .split(['_', ' '])
        .filter(|w| !w.is_empty())
        .enumerate()
        .map(|(i, w)| {
            let part = |(k, p): (usize, &str)| {
                if i + k > 0 && SMALL.contains(&p) {
                    p.to_owned()
                } else {
                    word(p)
                }
            };
            term(w).map_or_else(
                || {
                    w.split('-')
                        .enumerate()
                        .map(part)
                        .collect::<Vec<_>>()
                        .join("-")
                },
                str::to_owned,
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// A port as the UI names it: the manifest's own label when it gives one, else the title-cased id. A label
/// written all in lowercase ("blur type") is cased like an id, so plugin ports read like core ports.
pub fn port(id: &str, explicit: Option<&str>) -> String {
    match explicit.map(str::trim).filter(|l| !l.is_empty()) {
        Some(l) if l.chars().any(char::is_uppercase) => l.to_owned(),
        Some(l) => words(l),
        // The `clip` port is the text encoder; "CLIP" stays in names of models (CLIP vision, CLIP-L).
        None if id == "clip" => "Text encoder".to_owned(),
        None => words(id),
    }
}

/// Words a title keeps in lowercase unless they come first.
const SMALL: &[&str] = &[
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "per",
    "the", "to", "vs", "with",
];

/// A node title in Title Case ("Text encode (SDXL)" reads "Text Encode (SDXL)"), with the terms table;
/// a word that already has a capital ("LoRA", "KSampler") is kept as written.
pub fn title(text: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    for (i, token) in text.split(' ').enumerate() {
        let start = token
            .find(|c: char| c.is_alphanumeric())
            .unwrap_or(token.len());
        let end = token
            .rfind(|c: char| c.is_alphanumeric())
            .map_or(start, |e| {
                e + token[e..].chars().next().map_or(1, char::len_utf8)
            });
        let (head, core, tail) = (
            &token[..start],
            &token[start..end.max(start)],
            &token[end.max(start)..],
        );
        let shown = if core.chars().any(char::is_uppercase) {
            core.to_owned()
        } else if core == "clip" || core == "clips" {
            // A node title writes the CLIP text encoder in capitals; lowercase "clip" is a video or audio clip.
            capitalise(core)
        } else if let Some(t) = term(core) {
            t.to_owned()
        } else if i > 0 && SMALL.contains(&core) {
            core.to_owned()
        } else {
            core.split('-')
                .map(|w| term(w).map_or_else(|| capitalise(w), str::to_owned))
                .collect::<Vec<_>>()
                .join("-")
        };
        out.push(format!("{head}{shown}{tail}"));
    }
    out.join(" ")
}

/// A port type in plain words: "Model", "Number", "Choice" (text picked from a list), "List of Image";
/// never type parameters or internal ids.
pub fn type_name(ty: &graft_types::TypeExpr, choices: bool) -> String {
    use graft_types::TypeExpr;
    match ty {
        TypeExpr::Concrete(t) => concrete_type(t, choices),
        TypeExpr::ArchVar { ctor, .. } => {
            concrete_type(&ctor.apply(graft_types::ArchId::new("any")), false)
        }
        TypeExpr::Var(_) => "Any".to_owned(),
        TypeExpr::List(e) => format!("List of {}", type_name(e, false)),
    }
}

fn concrete_type(t: &graft_types::Type, choices: bool) -> String {
    use graft_types::Type;
    match t {
        Type::String if choices => "Choice".to_owned(),
        Type::String => "Text".to_owned(),
        Type::Int => "Integer".to_owned(),
        Type::Float => "Number".to_owned(),
        Type::Bool => "On/Off".to_owned(),
        Type::Clip(_) => "Text encoder".to_owned(),
        Type::Vae(_) => "VAE".to_owned(),
        Type::List(t) => format!("List of {}", concrete_type(t, false)),
        Type::Opaque(k) => words(k.as_str().rsplit('.').next().unwrap_or(k.as_str())),
        Type::File(m) => match m.as_str().split('/').next() {
            Some(top @ ("image" | "video" | "audio" | "text")) => {
                format!("{} File", capitalise(top))
            }
            _ => "File".to_owned(),
        },
        Type::ModelFile(k) => words(k.as_str()),
        Type::ModelDir(k) => format!("{} Folder", words(k.as_str())),
        Type::Model(_) => "Model".to_owned(),
        Type::Conditioning(_) => "Conditioning".to_owned(),
        Type::Latent(_) => "Latent".to_owned(),
        other => other.to_string(),
    }
}

/// A description with the snake_case port ids it names (`every_nth`, `has_audio`) written as their labels;
/// plain words that happen to be port names ("audio", "image") stay as written.
pub fn prose(text: &str, ports: &[(String, Option<String>)]) -> String {
    // The backticks are for the help page, which sets the ids in code type.
    replace_words(&text.replace('`', ""), |w| {
        w.contains('_')
            .then(|| {
                ports
                    .iter()
                    .find(|(id, _)| id == w)
                    .map(|(id, label)| port(id, label.as_deref()))
            })
            .flatten()
    })
}

/// One segment of a category path.
pub fn category_segment(segment: &str) -> String {
    words(segment.trim())
}

/// A category path as display labels, preferring the labels the node's own spec gives for the path prefixes and
/// segments (`NodeSpec::category_labels`) over the title-cased id. A segment whose label only repeats the end
/// of its parent's ("Preview and Compare" then "Compare") is left out, so the path never says a word twice.
pub fn category_of(spec: &graft_types::NodeSpec) -> String {
    let mut prefix = String::new();
    let mut shown: Vec<String> = Vec::new();
    for seg in spec
        .category
        .split(['>', '/'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if !prefix.is_empty() {
            prefix.push('/');
        }
        prefix.push_str(seg);
        let label = spec
            .category_label(&prefix)
            .map(str::to_owned)
            .unwrap_or_else(|| category_segment(seg));
        if !shown
            .last()
            .is_some_and(|parent| repeats_end(parent, &label))
        {
            shown.push(label);
        }
    }
    shown.join(" / ")
}

/// Whether `label` is the last whole word or words of `parent` (case aside).
fn repeats_end(parent: &str, label: &str) -> bool {
    let (parent, label) = (parent.to_lowercase(), label.to_lowercase());
    parent
        .strip_suffix(&label)
        .is_some_and(|head| head.is_empty() || head.ends_with(' '))
}

/// A diagnostic message with the port ids it names written as display labels (`source needs a value or a
/// link` reads "Source needs a value or a link") and the node ids as node titles (`n_ckpt` reads "Load
/// Checkpoint"). Only whole words that are a port of the node or a node of the scope change.
pub fn message(
    text: &str,
    ports: &[(String, Option<String>)],
    nodes: &dyn Fn(&str) -> Option<String>,
) -> String {
    replace_words(text, |w| {
        ports
            .iter()
            .find(|(id, _)| id == w)
            .map(|(id, label)| port(id, label.as_deref()))
            .or_else(|| nodes(w))
    })
}

/// A `model.missing` message with the kind and the architecture in words: "no installed diffusion_model file fits
/// flux1.dev" reads "needs the FLUX.1 dev diffusion model: no installed diffusion model file fits". The names of
/// models and files in it stay as they are.
pub fn missing_model(text: &str) -> String {
    let in_words = |kind: &str| {
        let shown = kind.split('_').map(|w| term(w).unwrap_or(w));
        shown.collect::<Vec<_>>().join(" ")
    };
    if let Some((before, rest)) = text.split_once("no installed ")
        && let Some((kind, after)) = rest.split_once(" file ")
    {
        let kind = in_words(kind);
        if before.is_empty()
            && let Some(fits) = after.strip_prefix("fits ")
        {
            let (arch, named) = fits.split_at(fits.find(' ').unwrap_or(fits.len()));
            let arch = crate::models::arch_label(arch);
            return format!("needs the {arch} {kind}: no installed {kind} file fits{named}");
        }
        return format!("{before}no installed {kind} file {after}");
    }
    if let Some((kind, after)) = text
        .strip_prefix("choose a ")
        .and_then(|rest| rest.split_once(" file"))
    {
        return format!("choose a {} file{after}", in_words(kind));
    }
    text.to_owned()
}

/// `text` with every whole word (a run of letters, digits, `_` and `-`) that `shown` names replaced by
/// what it returns: one lookup per word, however many ports and nodes there are.
fn replace_words(text: &str, shown: impl Fn(&str) -> Option<String>) -> String {
    let word = |c: char| c.is_alphanumeric() || c == '_' || c == '-';
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let len = if word(c) {
            rest.find(|c: char| !word(c)).unwrap_or(rest.len())
        } else {
            c.len_utf8()
        };
        let (token, tail) = rest.split_at(len);
        match shown(token).filter(|_| word(c)) {
            Some(label) => out.push_str(&label),
            None => out.push_str(token),
        }
        rest = tail;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{concrete_type, missing_model, port, prose, tag, title, words};

    #[test]
    fn a_missing_model_is_named_in_words_and_its_file_as_it_is() {
        for (text, shown) in [
            (
                "no installed diffusion_model file fits flux1.dev",
                "needs the FLUX.1 dev diffusion model: no installed diffusion model file fits",
            ),
            (
                "no installed diffusion_model file fits wan21.a14b_i2v whose name matches *high_noise*",
                "needs the Wan 2.2 I2V A14B diffusion model: no installed diffusion model file fits whose name matches *high_noise*",
            ),
            (
                "needs the Qwen-Image VAE (qwen_image_vae.safetensors): no installed vae file fits",
                "needs the Qwen-Image VAE (qwen_image_vae.safetensors): no installed VAE file fits",
            ),
            (
                "choose a text_encoder file: this slot does not say which model family it is for",
                "choose a text encoder file: this slot does not say which model family it is for",
            ),
            (
                "clip_l.safetensors is not installed",
                "clip_l.safetensors is not installed",
            ),
        ] {
            assert_eq!(missing_model(text), shown);
        }
    }

    #[test]
    fn terms_tags_and_descriptions_are_written_as_people_write_them() {
        assert_eq!(words("bpm"), "BPM");
        assert_eq!(words("prores_profile"), "ProRes Profile");
        for (id, shown) in [
            ("image to 3d", "Image to 3D"),
            ("audio-to-video", "Audio-to-Video"),
            ("seedvr2", "SeedVR2"),
            ("api", "API"),
            ("text-to-image", "Text to Image"),
        ] {
            assert_eq!(tag(id), shown);
        }
        let ports = [("every_nth".to_owned(), None)];
        assert_eq!(
            prose("Takes `every_nth` frame of `file`.", &ports),
            "Takes Every Nth frame of file."
        );
    }

    #[test]
    fn a_lowercase_clip_in_a_title_is_a_media_clip_and_a_capital_one_is_the_encoder() {
        assert_eq!(title("Save video clip"), "Save Video Clip");
        assert_eq!(title("Save audio clip"), "Save Audio Clip");
        assert_eq!(title("Preview video clip"), "Preview Video Clip");
        assert_eq!(title("Set CLIP last layer"), "Set CLIP Last Layer");
        assert_eq!(title("Load CLIP vision"), "Load CLIP Vision");
    }

    #[test]
    fn the_clip_port_and_type_are_the_text_encoder_and_clip_vision_keeps_its_name() {
        use graft_types::Type;
        assert_eq!(port("clip", None), "Text encoder");
        assert_eq!(port("clip", Some("Text encoder")), "Text encoder");
        assert_eq!(port("clip_vision", None), "CLIP Vision");
        assert_eq!(port("clip_vision", Some("CLIP vision")), "CLIP vision");
        assert_eq!(
            concrete_type(&Type::Clip(graft_types::ArchId::new("sdxl")), false),
            "Text encoder"
        );
    }
}
