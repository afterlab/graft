//! What a log says, for eyes that are not the user's: the home folder is `~`, and what looks like a key is blanked.

const BLANK: &str = "[key]";

/// How the keys of well-known services begin.
const BEGIN: [&str; 15] = [
    "sk-",
    "sk_",
    "rk_",
    "pk_",
    "hf_",
    "r8_",
    "ghp_",
    "gho_",
    "ghs_",
    "github_pat_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "AKIA",
    "AIza",
];

/// What a name ends in whose value is nobody's business.
const NAMES: [&str; 12] = [
    "api_key",
    "api-key",
    "apikey",
    "access_key",
    "secret_key",
    "secret",
    "token",
    "password",
    "passwd",
    "signature",
    "credential",
    "authorization",
];

pub(crate) fn scrubbed(text: &str) -> String {
    let home = directories::BaseDirs::new().map(|d| d.home_dir().display().to_string());
    without_keys(&without_home(text, home.as_deref()))
}

/// Also as a Python text writes it on Windows, with each backslash doubled.
fn without_home(text: &str, home: Option<&str>) -> String {
    let Some(home) = home.filter(|h| h.len() > 1) else {
        return text.to_owned();
    };
    let forms = [
        home.replace('\\', "\\\\"),
        home.to_owned(),
        home.replace('\\', "/"),
    ];
    let clean = |text: String, form: &String| text.replace(form.as_str(), "~");
    forms.iter().fold(text.to_owned(), clean)
}

fn without_keys(text: &str) -> String {
    let word = |c: char| {
        c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '+' | '/' | '=' | '%' | '~')
    };
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(word) {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = rest.find(|c| !word(c)).unwrap_or(rest.len());
        // "name=value" is two words, and so are the parts of an address.
        let end = rest[..end].find(['=', '/']).map_or(end, |at| at.max(1));
        let (one, after) = rest.split_at(end);
        match is_key(one) || (one.len() >= 8 && named(&out)) {
            true => out.push_str(BLANK),
            false => out.push_str(one),
        }
        rest = after;
    }
    out.push_str(rest);
    without_sign_in(&out)
}

fn is_key(word: &str) -> bool {
    let known = word.len() >= 16 && BEGIN.iter().any(|b| word.starts_with(b));
    let signed = word.len() >= 40 && word.starts_with("eyJ") && word.matches('.').count() == 2;
    let has = |what: fn(&char) -> bool| word.chars().any(|c| what(&c));
    // A hash has small letters only, a file name has other signs in it.
    let drawn = word.len() >= 32
        && word.chars().all(|c| c.is_ascii_alphanumeric())
        && has(char::is_ascii_uppercase)
        && has(char::is_ascii_lowercase)
        && has(char::is_ascii_digit);
    known || signed || drawn
}

/// Whether what stands before a word says that it is a key: `token=`, `"password": "`, `Authorization: Bearer `.
fn named(before: &str) -> bool {
    let line = before.rsplit('\n').next().unwrap_or(before);
    let words = line.trim_end_matches([' ', '"', '\'']);
    let small = words.to_ascii_lowercase();
    if words.len() < line.len() && (small.ends_with("bearer") || small.ends_with("basic")) {
        return true;
    }
    let Some(name) = small.strip_suffix(['=', ':']) else {
        return false;
    };
    let name = name.trim_end_matches([' ', '"', '\'']);
    NAMES.iter().any(|n| name.ends_with(n))
}

/// `https://name:word@host`.
fn without_sign_in(text: &str) -> String {
    let mut parts = text.split("://");
    let mut out = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        out.push_str("://");
        let host = part.find(|c: char| c == '/' || c.is_whitespace());
        let host = &part[..host.unwrap_or(part.len())];
        match host.rfind('@') {
            Some(at) => {
                out.push_str(BLANK);
                out.push_str(&part[at..]);
            }
            None => out.push_str(part),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_blanked_and_the_rest_stays() {
        let drawn = "aB3".repeat(12);
        for (text, clean) in [
            (
                "token=hf_abcdefghijklmnop end".to_owned(),
                "token=[key] end",
            ),
            ("use sk-proj-1234567890abcdef.".into(), "use [key]"),
            (
                "{\"api_key\": \"hunter2hunter2\"}".into(),
                "{\"api_key\": \"[key]\"}",
            ),
            (
                "Authorization: Bearer abcdefgh.123".into(),
                "Authorization: Bearer [key]",
            ),
            (
                "GET https://a.b/c?x=1&X-Amz-Signature=0123456789abcdef&y=2".into(),
                "GET https://a.b/c?x=1&X-Amz-Signature=[key]&y=2",
            ),
            (
                "clone https://me:word@host/x".into(),
                "clone https://[key]@host/x",
            ),
            (format!("got {drawn}!"), "got [key]!"),
        ] {
            assert_eq!(without_keys(&text), clean);
        }
        for same in [
            "max_tokens=77, token: 12",
            "sha256 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "loading Qwen3-VL-8B-Instruct-Q8_0-Scaled-Fp8-V2.safetensors",
            "j0193c6a8000070008000000000000ab: KeyError: 'conditioning'",
            "Zeit: 3 s, größer als 2 ä",
            "https://example.com/a@b",
        ] {
            assert_eq!(without_keys(same), same);
        }
    }

    #[test]
    fn the_home_folder_goes_in_every_way_it_is_written() {
        let home = Some("C:\\People\\me");
        let text = "C:\\People\\me\\a 'C:\\\\People\\\\me\\\\b' C:/People/me/c";
        assert_eq!(without_home(text, home), "~\\a '~\\\\b' ~/c");
        assert_eq!(without_home("/people/me/x", Some("/people/me")), "~/x");
        assert_eq!(without_home("/x", Some("/")), "/x");
    }
}
