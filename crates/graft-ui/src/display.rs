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
];

fn term(word: &str) -> Option<&'static str> {
    let lower = word.to_ascii_lowercase();
    TERMS.iter().find(|(id, _)| *id == lower).map(|(_, shown)| *shown)
}

fn capitalise(word: &str) -> String {
    let mut chars = word.chars();
    chars.next().map_or_else(String::new, |c| c.to_uppercase().chain(chars).collect())
}

/// One word of an id: a known term, else capitalised.
fn word(w: &str) -> String {
    term(w).map_or_else(|| capitalise(w), str::to_owned)
}

/// A name made of words: `_`, spaces and `.` separate (`image.2` is "Image 2"); a hyphenated name that is a
/// known term (`ip-adapter`) stays one word, any other hyphen separates words too.
pub fn words(id: &str) -> String {
    if let Some(shown) = term(id) {
        return shown.to_owned();
    }
    id.split(['_', ' ', '.']).filter(|w| !w.is_empty()).map(|w| term(w).map_or_else(|| w.split('-').map(word).collect::<Vec<_>>().join("-"), str::to_owned)).collect::<Vec<_>>().join(" ")
}

/// A port as the UI names it: the manifest's own label when it gives one, else the title-cased id.
pub fn port(id: &str, explicit: Option<&str>) -> String {
    explicit.filter(|l| !l.trim().is_empty()).map_or_else(|| words(id), str::to_owned)
}

/// One segment of a category path.
pub fn category_segment(segment: &str) -> String {
    words(segment.trim())
}

/// A category path (`loaders/flux`, `sampling > advanced`) as "Loaders / FLUX".
pub fn category(path: &str) -> String {
    path.split(['>', '/']).map(str::trim).filter(|s| !s.is_empty()).map(category_segment).collect::<Vec<_>>().join(" / ")
}

/// A category path as display labels, preferring the labels the node's own spec gives for the path prefixes and
/// segments (`NodeSpec::category_labels`) over the title-cased id. A segment whose label only repeats the end
/// of its parent's ("Preview and Compare" then "Compare") is left out, so the path never says a word twice.
pub fn category_of(spec: &graft_types::NodeSpec) -> String {
    let mut prefix = String::new();
    let mut shown: Vec<String> = Vec::new();
    for seg in spec.category.split(['>', '/']).map(str::trim).filter(|s| !s.is_empty()) {
        if !prefix.is_empty() {
            prefix.push('/');
        }
        prefix.push_str(seg);
        let label = spec.category_label(&prefix).map(str::to_owned).unwrap_or_else(|| category_segment(seg));
        if !shown.last().is_some_and(|parent| repeats_end(parent, &label)) {
            shown.push(label);
        }
    }
    shown.join(" / ")
}

/// Whether `label` is the last whole word or words of `parent` (case aside).
fn repeats_end(parent: &str, label: &str) -> bool {
    let (parent, label) = (parent.to_lowercase(), label.to_lowercase());
    parent.strip_suffix(&label).is_some_and(|head| head.is_empty() || head.ends_with(' '))
}

/// A diagnostic message with the port ids it names written as display labels (`source needs a value or a
/// link` reads "Source needs a value or a link"). Only whole words that are a port of the node change.
pub fn message(text: &str, ports: &[(String, Option<String>)]) -> String {
    let mut shown: Vec<(&str, String)> = ports.iter().map(|(id, label)| (id.as_str(), port(id, label.as_deref()))).filter(|(id, s)| id != s).collect();
    shown.sort_by_key(|(id, _)| std::cmp::Reverse(id.len()));
    let word = |c: char| c.is_alphanumeric() || c == '_' || c == '-';
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    'scan: while let Some(c) = rest.chars().next() {
        let before = out.chars().next_back();
        if word(c) && !before.is_some_and(word) {
            for (id, label) in &shown {
                if let Some(tail) = rest.strip_prefix(id) {
                    if !tail.chars().next().is_some_and(word) {
                        out.push_str(label);
                        rest = tail;
                        continue 'scan;
                    }
                }
            }
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}
