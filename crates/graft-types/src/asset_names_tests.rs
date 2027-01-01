use super::*;

fn known() -> KnownNames {
    KnownNames::new([
        ("mira", vec!["face", "voice", "side_view"]),
        ("mira_2", vec![]),
        ("Tom", vec!["Hat"]),
        ("美咲", vec!["顔"]),
        ("美咲子", vec![]),
        ("小雨", vec![]),
        ("미라", vec!["얼굴"]),
        ("มะลิ", vec![]),
        ("ນາງ", vec![]),
        ("សុខា", vec![]),
        ("မေ", vec![]),
        ("Straße", vec![]),
        ("İpek", vec![]),
        ("Анна", vec!["лицо"]),
        ("Ελένης", vec![]),
        ("ليلى", vec![]),
        ("मीरा", vec![]),
        ("Zoë", vec![]),
    ])
}

/// What is found, as "name", "name.file", with ' for quoted and \ for escaped and ?word for a stray one.
fn found(text: &str) -> String {
    let show = |u: NameUse| {
        assert!(text.is_char_boundary(u.range.start) && text.is_char_boundary(u.range.end));
        let mut s = u.name;
        if let Some(f) = u.file {
            s += &format!(".{f}");
        }
        if let Some(w) = u.stray {
            s += &format!("?{w}");
        }
        if u.quoted {
            s.insert(0, '\'');
        }
        if u.escaped {
            s.insert(0, '\\');
        }
        s
    };
    let all: Vec<String> = find_names(text, &known()).into_iter().map(show).collect();
    all.join(" ")
}

#[test]
fn names_are_found_where_the_rules_say() {
    let cases = [
        // Plain mentions, signs around them, case.
        ("@mira walks", "mira"),
        ("a photo of @mira", "mira"),
        ("@MIRA and @tom", "mira Tom"),
        ("@mira, @tom.", "mira Tom"),
        ("@mira-like hair", "mira"),
        ("@mira's coat", "mira"),
        ("(@mira:1.2) and [@mira:@tom:0.5]", "mira mira Tom"),
        ("{@mira|@tom}", "mira Tom"),
        ("two\n@mira\there", "mira"),
        ("-@mira", "mira"),
        ("@@mira", "mira"),
        // Another word, not a part of one.
        ("@mirador", ""),
        ("@mira_", ""),
        ("@mira2", ""),
        ("@mira_2 waits", "mira_2"),
        ("@someone @ 35mm", ""),
        ("@", ""),
        // Addresses.
        ("ann@mira", ""),
        ("ann@mira.com", ""),
        ("ann.b+x@mira.com", ""),
        ("a.@mira +@mira _@mira 7@mira", ""),
        ("zoë@mira", ""),
        ("zoe\u{308}@mira", ""),
        // Files and the end of a sentence.
        ("@mira.face looks up", "mira.face"),
        ("@mira.Side_View.", "mira.side_view"),
        ("@TOM.hat", "Tom.Hat"),
        ("Here is @mira. Then", "mira"),
        ("Here is @mira.Then", "mira?Then"),
        ("@mira.voce", "mira?voce"),
        ("@mira.face.voice", "mira.face"),
        ("@mira...", "mira"),
        // Quotes: spoken text.
        ("she says \"I am @mira\" to @tom", "'mira Tom"),
        ("“@mira” @mira", "'mira mira"),
        ("„@mira“ @tom", "'mira Tom"),
        ("a lone \" and @mira", "mira"),
        ("a 6\" tall @mira and a 5\" @tom", "mira Tom"),
        ("\"one\n@mira\"", "mira"),
        // Plain on purpose.
        (r"\@mira and @mira", r"\mira mira"),
        (r"\@mira.face", r"\mira.face"),
        (r"\\@mira", "mira"),
        (r"\@nobody", ""),
        // Writing without spaces: the longest known name.
        ("@美咲が走る", "美咲"),
        ("@美咲子が走る", "美咲子"),
        ("雨の中で@美咲が@小雨と走る", "美咲 小雨"),
        ("@小雨走在街上", "小雨"),
        ("@美咲.顔が見える", "美咲.顔"),
        ("@美咲。", "美咲"),
        ("@miraが走る", "mira"),
        ("@美咲2", ""),
        ("@มะลิเดินในสายฝน", "มะลิ"),
        ("@ນາງຍ່າງ", "ນາງ"),
        ("@សុខាដើរ", "សុខា"),
        ("@မေလမ်းလျှောက်", "မေ"),
        // Korean particles, but not another name.
        ("@미라가 걷는다", "미라"),
        ("@미라에게서 온 편지", "미라"),
        ("@미라와는 다르다", "미라"),
        ("@mira는 웃는다", "mira"),
        ("@미라.얼굴을 본다", "미라.얼굴"),
        ("@미라클", ""),
        // Other scripts, composed or not, without case.
        ("@STRASSE @ipek", "Straße"),
        ("@анна.ЛИЦО идёт", "Анна.лицо"),
        ("@ΕΛΈΝΗΣ", "Ελένης"),
        ("@ليلى، تمشي", "ليلى"),
        ("@मीरा चलती है", "मीरा"),
        ("@Zoe\u{308} @ZOË", "Zoë Zoë"),
        ("@mira\u{301}", ""),
    ];
    for (text, want) in cases {
        assert_eq!(found(text), want, "{text:?}");
    }
}

#[test]
fn a_mention_covers_what_it_replaces() {
    let text = "雨 (@Mira.face) \\@tom.";
    let uses = find_names(text, &known());
    let parts: Vec<&str> = uses.iter().map(|u| &text[u.range.clone()]).collect();
    assert_eq!(parts, ["@Mira.face", "\\@tom"]);
}

#[test]
fn names_are_checked_once_for_all() {
    let ok = |n: &str| check_name(n).unwrap();
    assert_eq!(ok(" @mira old "), "mira_old");
    assert_eq!(ok("Zoe\u{308}"), "Zoë");
    assert_eq!(ok("मीरा"), "मीरा");
    assert_eq!(ok("ไม้"), "ไม้");
    assert_eq!(ok("7"), "7");
    assert_eq!(ok(&"é".repeat(40)).chars().count(), 40);
    for bad in [
        "",
        "  ",
        "@",
        "a-b",
        "a.b",
        "a/b",
        "a\\b",
        "..",
        "a\u{0}",
        "a\u{202e}b",
        "\u{301}a",
        "😀",
    ] {
        assert!(check_name(bad).is_err(), "{bad:?}");
    }
    assert!(check_name(&"é".repeat(41)).is_err());
}

#[test]
fn every_stored_name_is_found_again() {
    for name in [
        "mira",
        "7",
        "_x",
        "Straße",
        "İpek",
        "ไม้",
        "मीरा",
        "ﬁn",
        "ǅ",
        "ΑΣ",
        "가",
        "ㅎ",
        "한글",
        "Ⅷ",
    ] {
        let name = check_name(name).unwrap();
        let known = KnownNames::new([(&name, [&name])]);
        let text = format!("x @{name}.{name} y");
        let uses = find_names(&text, &known);
        assert_eq!(uses.len(), 1, "{name}");
        assert_eq!(uses[0].file.as_deref(), Some(name.as_str()), "{name}");
    }
}

#[test]
fn a_name_is_made_from_any_text() {
    assert_eq!(
        clean_name("My Photo (3).final", "asset"),
        "My_Photo_3_final"
    );
    assert_eq!(clean_name("***", "asset"), "asset");
    assert_eq!(clean_name("../../etc", "asset"), "etc");
    assert_eq!(clean_name(&"ab ".repeat(40), "x").chars().count(), 39 + 1);
    assert!(check_name(&clean_name("\u{301}é—x", "x")).is_ok());
    let taken = |k: &str| ["mira", "mira_2"].contains(&k);
    assert_eq!(free_name("Mira", taken), "Mira_3");
    assert_eq!(free_name("tom", taken), "tom");
    let long = "x".repeat(40);
    let next = free_name(&long, |k| k == long);
    assert_eq!((next.chars().count(), next.ends_with("_2")), (40, true));
}

#[test]
fn a_typing_mistake_is_seen() {
    let k = known();
    assert_eq!(close_name("mria", &k), Some("mira"));
    assert_eq!(close_name("mirra", &k), Some("mira"));
    assert_eq!(close_name("nobody", &k), None);
    assert_eq!(close_name("to", &k), None);
    let words = unknown_names("ask @mria or a@b, @mira, \\@no", &k);
    assert_eq!(words, [(4..9, "mria")]);
}

#[test]
fn a_long_text_with_many_names_is_quick() {
    let names: Vec<(String, [&str; 1])> =
        (0..5000).map(|i| (format!("asset_{i}"), ["a"])).collect();
    let known = KnownNames::new(names);
    let text = "ข้อความยาวมาก@asset_7ก ".repeat(400) + &format!("@{}", "ก".repeat(200_000));
    let start = std::time::Instant::now();
    assert_eq!(find_names(&text, &known).len(), 400);
    assert!(start.elapsed().as_secs() < 2, "{:?}", start.elapsed());
}

/// Where the "@" list opens, with `|` for the cursor.
#[test]
fn the_name_being_written() {
    let at = |marked: &str| {
        let cursor = marked.find('|').expect("a cursor");
        name_typed(&marked.replace('|', ""), cursor)
    };
    for (text, want) in [
        ("@|", Some(0)),
        ("a cat, @mi|", Some(7)),
        ("a cat, @mi| runs", Some(7)),
        ("(@mira|:1.2)", Some(1)),
        ("{@mira|@tom|", None),
        ("@mira.|", Some(0)),
        ("@mira.fa|", Some(0)),
        ("@mira.face.|", None),
        ("@.|", None),
        ("@mira |", None),
        ("@mi|ra", None),
        ("ann@|", None),
        ("ann@example.com|", None),
        ("a.b+c@ex|", None),
        ("\\@mi|", None),
        ("\\\\@mi|", Some(2)),
        ("雨の中を@美|が走る", Some(12)),
        ("미라@미|", Some(6)),
        ("no name|", None),
    ] {
        assert_eq!(at(text), want, "{text}");
    }
}

#[test]
fn a_log_has_no_names_in_it() {
    for (text, hidden) in [
        ("Deleted @mira.", "Deleted @…."),
        ("@mira.face, @tom and \\@harbour", "@…, @… and \\@…"),
        (
            "ann@example.com uses graft.core@1.0/Sampler",
            "ann@example.com uses graft.core@1.0/Sampler",
        ),
        ("雨の中で@美咲が走る", "雨の中で@…"),
        ("no name, @ alone", "no name, @ alone"),
    ] {
        assert_eq!(hide_names(text), hidden);
    }
}
