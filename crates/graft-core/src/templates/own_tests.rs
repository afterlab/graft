use super::*;
use crate::templates::{Hit, search_all, templates};
use serde_json::json;
use std::time::Duration;

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-own-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(docfile::canonical(dir))
    }

    /// The folder of templates; nobody made it yet.
    fn own(&self) -> PathBuf {
        folder(&self.0)
    }

    fn bin(&self) -> Bin {
        Bin::Folder(self.0.join("trash"))
    }

    fn save(&self, name: &str, graph: &GraphDoc) -> PathBuf {
        save(&self.own(), name, graph, None, false, &self.bin()).unwrap()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn graph(title: &str, inputs: serde_json::Value) -> GraphDoc {
    serde_json::from_value(json!({
        "format": "graft.graph", "version": 1, "id": "a", "meta": {"title": title},
        "nodes": {"n": {"type": "graft.std@1.0/String", "inputs": inputs}},
        "layout": {"root": {"nodes": {"n": {"pos": [0, 0]}}, "viewport": {"center": [7, 7], "zoom": 2}}}
    }))
    .unwrap()
}

fn titles(dir: &Path) -> Vec<String> {
    list(dir).templates.into_iter().map(|t| t.title).collect()
}

#[test]
fn a_template_is_a_plain_file_and_opens_as_a_new_workflow() {
    let dir = Dir::new("plain");
    assert_eq!(
        list(&dir.own()),
        OwnList::default(),
        "the folder is not there"
    );
    let doc = graph("Harbour", json!({"value": {"value": "a red kettle"}}));
    let path = save(
        &dir.own(),
        "Kettle",
        &doc,
        Some(b"picture"),
        false,
        &dir.bin(),
    )
    .unwrap();
    assert_eq!(path, dir.own().join("Kettle.graft"));
    let all = list(&dir.own());
    let t = &all.templates[0];
    assert_eq!(
        (t.title.as_str(), t.name().as_str()),
        ("Kettle", "yours/Kettle")
    );
    assert_eq!(t.picture.as_deref(), Some(&*dir.own().join("Kettle.png")));
    let new = t.new_document().unwrap();
    assert_eq!(
        (new.meta.title.as_str(), &new.nodes),
        ("Kettle", &doc.nodes)
    );
    assert!(new.id != doc.id && new.id != t.new_document().unwrap().id);
    let viewport = new.layout.0["root"].viewport.as_ref();
    assert!(viewport.is_none(), "where the tab looked is not kept");
    let left: Vec<_> = std::fs::read_dir(dir.own()).unwrap().flatten().collect();
    assert_eq!(left.len(), 2, "no half files: {left:?}");
}

#[test]
fn a_taken_name_asks_and_the_old_one_goes_to_the_trash() {
    let dir = Dir::new("taken");
    let (old, new) = (
        graph("a", json!({})),
        graph("b", json!({"value": {"value": "new"}})),
    );
    save(&dir.own(), "Poster", &old, Some(b"old"), false, &dir.bin()).unwrap();
    let again = |replace| save(&dir.own(), "poster", &new, None, replace, &dir.bin());
    assert_eq!(again(false), Err(NotSaved::Taken("Poster".into())));
    assert_eq!(
        list(&dir.own()).templates[0].title,
        "Poster",
        "nothing happened"
    );
    again(true).unwrap();
    let all = list(&dir.own()).templates;
    assert_eq!(all.len(), 1);
    assert_eq!((all[0].title.as_str(), &all[0].picture), ("poster", &None));
    assert_eq!(all[0].new_document().unwrap().nodes, new.nodes);
    assert_eq!(std::fs::read_dir(dir.0.join("trash")).unwrap().count(), 2);
}

#[test]
fn what_cannot_be_replaced_stays() {
    let dir = Dir::new("stays");
    dir.save("Poster", &graph("a", json!({})));
    // A file where the trash would be: nothing can go there.
    std::fs::write(dir.0.join("trash"), "x").unwrap();
    let done = save(
        &dir.own(),
        "Poster",
        &graph("b", json!({})),
        None,
        true,
        &dir.bin(),
    );
    assert!(matches!(done, Err(NotSaved::Failed(_))), "{done:?}");
    assert_eq!(titles(&dir.own()), ["Poster"]);
    assert_eq!(
        std::fs::read_dir(dir.own()).unwrap().count(),
        1,
        "no half files"
    );
}

#[test]
fn names_every_system_takes() {
    for bad in [
        "", "a/b", "a:b", "what?", "CON", "con", "nul.old", "Com1", "LPT9", ".a", "a.",
    ] {
        assert!(name_problem(bad).is_some(), "{bad:?}");
    }
    assert!(name_problem(&"a".repeat(101)).is_some());
    assert!(name_problem(&"画".repeat(70)).is_some(), "bytes count too");
    for good in ["Console", "COM", "COM10", "Über uns", "Poster 2.5", "画"] {
        assert!(name_problem(good).is_none(), "{good:?}");
    }
    let long = "x".repeat(500);
    let wide = "画".repeat(500);
    for title in [
        "", "  ", "...", "a/b: c?", "NUL", "con.fig", ".hidden.", &long, &wide, "Poster",
    ] {
        let name = usable_name(title);
        assert_eq!(name_problem(&name), None, "{title:?} gives {name:?}");
        assert_eq!(name.trim(), name);
    }
    assert_eq!(usable_name("Poster"), "Poster");
    assert_eq!(usable_name("Flux: portrait"), "Flux- portrait");
}

#[test]
fn a_file_put_there_by_hand_shows_up_and_a_broken_one_says_why() {
    let dir = Dir::new("hand");
    let own = dir.own();
    dir.save("Mine", &graph("a", json!({})));
    std::fs::write(
        own.join("Hand.graft"),
        graph("another title", json!({})).to_json_pretty(),
    )
    .unwrap();
    std::fs::write(own.join("Hand.jpg"), "x").unwrap();
    std::fs::write(
        own.join("Old.graft.json"),
        graph("", json!({})).to_json_pretty(),
    )
    .unwrap();
    std::fs::write(own.join("Broken.graft"), "{ not a workflow").unwrap();
    std::fs::write(own.join("notes.txt"), "x").unwrap();
    std::fs::create_dir(own.join("folder.graft")).unwrap();
    let all = list(&own);
    let mut names: Vec<_> = all.templates.iter().map(|t| t.title.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names, ["Hand", "Mine", "Old"]);
    let hand = all.templates.iter().find(|t| t.title == "Hand").unwrap();
    assert_eq!(hand.picture.as_deref(), Some(&*own.join("Hand.jpg")));
    assert_eq!(all.broken.len(), 1);
    assert!(all.broken[0].title == "Broken" && !all.broken[0].why.is_empty());
    // Mended, it is a template.
    std::fs::write(
        own.join("Broken.graft"),
        graph("", json!({})).to_json_pretty(),
    )
    .unwrap();
    assert!(list(&own).broken.is_empty() && titles(&own).len() == 4);
}

#[test]
fn the_newest_is_first() {
    let dir = Dir::new("newest");
    let now = SystemTime::now();
    for (name, age) in [("old", 30), ("new", 10), ("middle", 20)] {
        let path = dir.save(name, &graph("", json!({})));
        let file = std::fs::File::options().write(true).open(path).unwrap();
        file.set_modified(now - Duration::from_secs(age)).unwrap();
    }
    assert_eq!(titles(&dir.own()), ["new", "middle", "old"]);
}

#[test]
fn files_beside_it_are_found_by_what_it_opens_as() {
    let dir = Dir::new("relative");
    std::fs::create_dir_all(dir.own().join("in")).unwrap();
    std::fs::write(dir.own().join("in/a.png"), "x").unwrap();
    let doc = graph(
        "",
        json!({"value": {"value": [{"path": "in/a.png"}, {"path": "in/gone.png"}]}}),
    );
    dir.save("Files", &doc);
    let new = list(&dir.own()).templates[0].new_document().unwrap();
    let text = new.to_json_pretty();
    let full =
        serde_json::to_string(&dir.own().join("in").join("a.png").to_string_lossy()).unwrap();
    // Either separator on Windows.
    assert!(
        text.replace("\\\\", "/")
            .contains(&full.replace("\\\\", "/")),
        "{text}"
    );
    assert!(text.contains("\"in/gone.png\""));
}

#[test]
fn rename_describe_picture_and_trash_take_everything_along() {
    let dir = Dir::new("acts");
    let path = save(
        &dir.own(),
        "A",
        &graph("", json!({})),
        Some(b"1"),
        false,
        &dir.bin(),
    )
    .unwrap();
    let to = dir.own().join("B.graft");
    std::fs::rename(&path, &to).unwrap();
    renamed(&path, &to);
    describe(&to, "for posters").unwrap();
    let only = || list(&dir.own()).templates.remove(0);
    assert_eq!(
        (only().title.as_str(), only().description.as_str()),
        ("B", "for posters")
    );
    assert_eq!(std::fs::read(only().picture.unwrap()).unwrap(), b"1");
    set_picture(&to, Some(b"2"), &dir.bin()).unwrap();
    assert_eq!(std::fs::read(only().picture.unwrap()).unwrap(), b"2");
    let gone = trash(&to, &dir.bin()).unwrap();
    assert_eq!(list(&dir.own()), OwnList::default());
    restore(&gone, &dir.bin()).unwrap();
    assert_eq!(std::fs::read(only().picture.unwrap()).unwrap(), b"2");
    set_picture(&to, None, &dir.bin()).unwrap();
    assert_eq!(only().picture, None);
}

#[test]
fn a_search_finds_them_by_name_description_and_model() {
    let dir = Dir::new("search");
    let model = json!({"value": {"value": {"name": "secret-file.safetensors", "kind": "checkpoint", "arch": "sdxl"}}});
    let mut doc = graph("", model);
    doc.meta.description = "for the winter fair".into();
    dir.save("Kiosk", &doc);
    let (own, shipped) = (list(&dir.own()).templates, templates());
    let first = |query: &str| match search_all(&own, &shipped, query).first() {
        Some(Hit::Own(t)) => t.title.clone(),
        _ => String::new(),
    };
    for query in ["kiosk", "winter fair", ""] {
        assert_eq!(first(query), "Kiosk", "{query:?}");
    }
    let has = |query| {
        search_all(&own, &shipped, query)
            .iter()
            .any(|h| matches!(h, Hit::Own(_)))
    };
    assert!(
        has("sdxl") && !has("secret"),
        "the name of a model file is not for an agent"
    );
    assert_eq!(own[0].files, ["secret-file.safetensors"]);
}

/// Reading them again costs a look at each file, not its text.
#[test]
fn hundreds_are_read_once() {
    let dir = Dir::new("many");
    std::fs::create_dir_all(dir.own()).unwrap();
    let text = templates()[0].graph.to_json_pretty();
    for i in 0..500 {
        std::fs::write(dir.own().join(format!("t{i}.graft")), &text).unwrap();
    }
    let started = std::time::Instant::now();
    assert_eq!(list(&dir.own()).templates.len(), 500);
    let first = started.elapsed();
    let started = std::time::Instant::now();
    assert_eq!(list(&dir.own()).templates.len(), 500);
    let again = started.elapsed();
    eprintln!("500 templates: {first:?}, again {again:?}");
    assert!(again < first, "{first:?}, then {again:?}");
}
