//! The titles of nodes in an answer become links that show the node on the canvas.

/// Links with this before an id point at a node.
pub const SCHEME: &str = "graft-node:";

/// A title shorter than this is left alone: it is more likely a word.
const SHORTEST: usize = 3;

/// `text` (Markdown) with the titles of `nodes` (id, title) as links. Code, links and addresses stay as they are, but a
/// title or an id that is all of a piece of code counts as the title.
pub fn with_nodes(text: &str, nodes: &[(String, String)]) -> String {
    let mut names: Vec<&(String, String)> =
        nodes.iter().filter(|(_, t)| t.len() >= SHORTEST).collect();
    // "VAE Decode" before "VAE".
    names.sort_by_key(|(_, title)| std::cmp::Reverse(title.len()));
    let mut out = String::with_capacity(text.len() + 64);
    let mut fenced = false;
    for line in text.split_inclusive('\n') {
        let fence = line.trim_start().starts_with("```");
        if fence || fenced {
            out.push_str(line);
        } else {
            one_line(line, &names, &mut out);
        }
        fenced ^= fence;
    }
    out
}

fn one_line(line: &str, names: &[&(String, String)], out: &mut String) {
    let mut rest = line;
    // The character before `rest`: a title starts and ends with a word.
    let mut before = ' ';
    while let Some(first) = rest.chars().next() {
        let (done, piece) = piece(rest, first, before, names);
        out.push_str(&piece);
        before = rest[..done].chars().next_back().unwrap_or(' ');
        rest = &rest[done..];
    }
}

/// The next piece of a line: how long it is, and what stands there instead.
fn piece(rest: &str, first: char, before: char, names: &[&(String, String)]) -> (usize, String) {
    let as_is = |len: usize| (len, rest[..len].to_owned());
    let link = |id: &str, title: &str| format!("[{title}]({SCHEME}{id})");
    match first {
        '`' => {
            let Some(end) = rest[1..].find('`') else {
                return as_is(1);
            };
            let code = &rest[1..1 + end];
            match names.iter().find(|(id, title)| code == id || code == title) {
                Some((id, title)) => (end + 2, link(id, title)),
                None => as_is(end + 2),
            }
        }
        '[' => match rest
            .find("](")
            .and_then(|a| Some(a + rest[a..].find(')')? + 1))
        {
            Some(end) => as_is(end),
            None => as_is(1),
        },
        'h' if rest.starts_with("http") => {
            as_is(rest.find(char::is_whitespace).unwrap_or(rest.len()))
        }
        _ if before.is_alphanumeric() => as_is(first.len_utf8()),
        _ => {
            let whole = |title: &str| {
                let after = rest.strip_prefix(title).map(|r| r.chars().next());
                after.is_some_and(|next| !next.is_some_and(char::is_alphanumeric))
            };
            match names.iter().find(|(_, title)| whole(title)) {
                Some((id, title)) => (title.len(), link(id, title)),
                None => as_is(first.len_utf8()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::with_nodes;

    fn linked(text: &str) -> String {
        let nodes = [
            ("n_base", "Sampler"),
            ("n_vae", "VAE"),
            ("n_decode", "VAE Decode"),
        ];
        with_nodes(text, &nodes.map(|(a, b)| (a.into(), b.into())))
    }

    #[test]
    fn titles_are_links_and_the_longest_wins() {
        assert_eq!(
            linked("The Sampler feeds VAE Decode."),
            "The [Sampler](graft-node:n_base) feeds [VAE Decode](graft-node:n_decode)."
        );
        assert_eq!(
            linked("**Sampler**: 28 steps"),
            "**[Sampler](graft-node:n_base)**: 28 steps"
        );
        assert_eq!(linked("`n_base` runs"), "[Sampler](graft-node:n_base) runs");
        assert_eq!(
            linked("Zwei Sampler für VAE ß"),
            "Zwei [Sampler](graft-node:n_base) für [VAE](graft-node:n_vae) ß"
        );
    }

    #[test]
    fn parts_of_words_code_links_and_addresses_stay() {
        for text in [
            "Samplers and a sampler",
            "run `Sampler --fast`",
            "```\nSampler\n```\n",
            "[the Sampler](https://example.com/Sampler)",
            "https://example.com/Sampler is there",
            "an open ` and [ stay",
        ] {
            assert_eq!(linked(text), text);
        }
    }
}
