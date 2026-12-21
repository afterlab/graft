use super::*;

fn pc(cards: &[u64], ram_gib: u64) -> Pc {
    let card = |mib: &u64| Card {
        name: format!("NVIDIA {mib}"),
        total: mib << 20,
    };
    Pc::with(cards.iter().map(card).collect(), ram_gib << 30)
}

#[test]
fn the_recommended_model_follows_the_card() {
    // What nvidia-smi says of real cards, in MiB.
    for (cards, id) in [
        (&[24564][..], Some("qwen3.8-27b")), // RTX 4090
        (&[23028], Some("qwen3.8-27b")),     // A10
        (&[16376], Some("gemma-4-12b")),     // RTX 4080
        (&[15360], Some("gemma-4-12b")),     // T4
        (&[12282], Some("qwen3.5-9b-q8")),   // RTX 4070
        (&[11264], Some("qwen3.5-9b-q8")),   // GTX 1080 Ti
        (&[10240], Some("qwen3.5-9b")),      // RTX 3080
        (&[8188], Some("qwen3.5-9b")),       // RTX 4060
        (&[7680], Some("qwen3.5-4b")),
        (&[6141], Some("qwen3.5-4b")),
        (&[4096], None),
        (&[], None),
        // Two cards: the one the worker computes on, which is the first, whichever is larger.
        (&[8188, 24564], Some("qwen3.5-9b")),
        (&[24564, 8188], Some("qwen3.8-27b")),
        (&[16376, 6141], Some("gemma-4-12b")),
        (&[6141, 16376], Some("qwen3.5-4b")),
    ] {
        let pc = pc(cards, 32);
        let found = pc.recommended();
        assert_eq!(found.map(|m| m.id.as_str()), id, "{cards:?}");
        assert_eq!(pc.can_run(), id.is_some(), "{cards:?}");
        // What is recommended fits, with room for the rest of the PC.
        if let Some(m) = found {
            assert!(matches!(m.fit(&pc), Fit::Card { .. }), "{cards:?}");
        }
    }
    // Qwen4 35B-A3B solved as many of the 20 tasks as Qwen3.8 27B, more slowly: it is never the default, also on a PC whose
    // RAM can read its file and on larger cards.
    for cards in [&[24564][..], &[49140], &[81559]] {
        let pc = pc(cards, 128);
        let found = pc.recommended().map(|m| m.id.as_str());
        assert_eq!(found, Some("qwen3.8-27b"), "{cards:?}");
        let qwen4 = model("qwen4-35b-a3b").unwrap();
        assert!(matches!(qwen4.fit(&pc), Fit::Card { .. }), "{cards:?}");
    }
}

#[test]
fn a_model_that_cannot_be_read_into_ram_is_not_recommended() {
    // A model is read into RAM whole before it goes to the card; models may take 60 % of it: 10.3 GB of 16 GiB.
    let pc16 = |card: u64| pc(&[card], 16);
    assert_eq!(
        pc16(24564).recommended().map(|m| m.id.as_str()),
        Some("gemma-4-12b")
    );
    assert_eq!(
        pc16(12282).recommended().map(|m| m.id.as_str()),
        Some("qwen3.5-9b")
    );
    assert_eq!(
        pc16(8188).recommended().map(|m| m.id.as_str()),
        Some("qwen3.5-9b")
    );
    let fits: Vec<Fit> = MODELS.iter().map(|m| m.fit(&pc16(24564))).collect();
    assert_eq!(fits[..3], [Fit::No; 3], "Too large for this PC");
    assert!(matches!(fits[3], Fit::Card { .. }));
    // 24 GiB of RAM take 14.4 GB of models, 32 GiB 20.6: the largest model from there.
    assert_eq!(
        pc(&[24564], 24).recommended().map(|m| m.id.as_str()),
        Some("gemma-4-12b")
    );
    assert_eq!(
        pc(&[24564], 32).recommended().map(|m| m.id.as_str()),
        Some("qwen3.8-27b")
    );
    // A PC whose RAM is not known is not held back.
    assert_eq!(
        pc(&[24564], 0).recommended().map(|m| m.id.as_str()),
        Some("qwen3.8-27b")
    );
}

#[test]
fn each_model_says_how_it_runs_here() {
    let fits = |cards: &[u64], ram: u64| -> Vec<Fit> {
        let pc = pc(cards, ram);
        MODELS.iter().map(|m| m.fit(&pc)).collect()
    };
    let (long, short) = (
        Fit::Card {
            context: LONG_CONTEXT,
        },
        Fit::Card {
            context: SHORT_CONTEXT,
        },
    );
    assert_eq!(fits(&[24564], 64), [long; 6]);
    // Qwen4's file (32 GB) is more than what models may take of 32 GiB of RAM.
    let no = Fit::No;
    assert_eq!(fits(&[16376], 32), [no, Fit::Slow, long, long, long, long]);
    assert_eq!(fits(&[12282], 32), [no, Fit::Slow, long, long, long, long]);
    // In RAM a model needs its own size and 8 GB for the rest: 17.5 GB for the third one, of 17.2 and 34.4.
    assert_eq!(fits(&[8188], 16), [no, no, no, Fit::Slow, short, short]);
    assert_eq!(
        fits(&[8188], 32),
        [no, Fit::Slow, Fit::Slow, Fit::Slow, short, short]
    );
    assert_eq!(fits(&[], 64), [Fit::No; 6]);
}

#[test]
fn the_list_is_whole_and_its_folders_are_kept_from_workflows() {
    let ids: Vec<&str> = MODELS.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(
        ids,
        graft_core::ASSISTANT_FOLDERS,
        "put a new id into ASSISTANT_FOLDERS (graft-registry, models/hint.rs) too"
    );
    for m in MODELS.iter() {
        for f in [&m.file, &m.pictures] {
            let hex = |s: &str, n: usize| s.len() == n && s.bytes().all(|b| b.is_ascii_hexdigit());
            assert!(hex(&f.sha256, 64) && hex(&m.revision, 40), "{}", m.id);
            assert!(
                f.size > 100_000_000 && f.path.ends_with(".gguf"),
                "{}",
                m.id
            );
        }
        let on_card = m.file.size as f64 / 1e9 - m.off_card_gb;
        assert!(m.vram_16k < m.vram_32k && m.vram_16k > on_card, "{}", m.id);
        assert!(!m.good_at.is_empty() && !m.license.name.is_empty());
        let files = m.resolved(&NetworkSettings::default()).files;
        let first = &files[0];
        assert_eq!(first.relative(), format!("llm/{}/{}", m.id, m.file.path));
        let url = format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            m.repo, m.revision, m.file.path
        );
        assert_eq!(first.url, url);
    }
}

#[test]
fn a_model_is_picked_only_when_it_is_here_whole() {
    let dir = std::env::temp_dir().join(format!("graft-pick-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let roots = [dir.join("download"), dir.join("more")];
    let here = pc(&[8188], 32);
    let why = |choice: &Choice, pc: &Pc| pick(choice, pc, &roots).unwrap_err();
    assert_eq!(
        why(&Choice::Recommended, &here),
        "Qwen3.5 9B is not on this PC yet"
    );
    assert_eq!(why(&Choice::Recommended, &pc(&[], 32)), NO_CARD);
    let m = model("qwen3.5-9b").unwrap();
    let folder = roots[1].join(m.folder());
    std::fs::create_dir_all(&folder).unwrap();
    let put = |f: &ModelFile, size: u64| {
        // Sparse: takes no room.
        std::fs::File::create(folder.join(&f.path))
            .and_then(|file| file.set_len(size))
            .unwrap();
    };
    put(&m.file, m.file.size);
    put(&m.pictures, m.pictures.size - 1);
    assert!(why(&Choice::Recommended, &here).contains("not on this PC"));
    put(&m.pictures, m.pictures.size);
    let picked = pick(&Choice::Recommended, &here, &roots).unwrap();
    assert_eq!(
        (picked.id.as_str(), picked.context),
        ("qwen3.5-9b", SHORT_CONTEXT)
    );
    assert_eq!(picked.file, folder.join(&m.file.path));
    // On a larger card the same files are chosen by name, with a longer memory.
    let large = pick(
        &Choice::Listed("qwen3.5-9b".into()),
        &pc(&[12282], 32),
        &roots,
    );
    assert_eq!(large.unwrap().context, LONG_CONTEXT);
    // Chosen once on a PC with a card: where there is none, there is no built-in assistant, also with the files here.
    let gone = Choice::Listed("qwen3.5-9b".into());
    assert_eq!(why(&gone, &pc(&[], 64)), NO_CARD);
    assert_eq!(why(&gone, &pc(&[4096], 64)), NO_CARD);
    let wrong = Choice::File(dir.join("photo.png"));
    assert!(why(&wrong, &here).contains("no language model"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_program_of_the_users_own_is_kept_in_the_config_and_needs_no_card() {
    use crate::outside::Agent;
    for agent in Agent::ALL {
        let choice = Choice::Outside(agent);
        let section = choice.to_section(true);
        let text = toml::to_string(&section).unwrap();
        assert!(
            text.contains(&format!("agent = \"{}\"", agent.id())),
            "{text}"
        );
        assert_eq!(Choice::from(&toml::from_str(&text).unwrap()), choice);
        let picked = pick(&choice, &pc(&[], 8), &[]).unwrap();
        assert_eq!((picked.vram_bytes, picked.agent), (0, Some(agent)));
        assert_eq!(picked.title, agent.title());
    }
    // One a newer Graft wrote: the model stays.
    let newer = "agent = \"another\"\nmodel = \"qwen3.5-4b\"\n";
    let choice = Choice::from(&toml::from_str(newer).unwrap());
    assert_eq!(choice, Choice::Listed("qwen3.5-4b".into()));
    assert!(
        !toml::to_string(&Choice::Recommended.to_section(true))
            .unwrap()
            .contains("agent")
    );
}

#[test]
fn a_pc_without_a_card_is_offered_the_program_first() {
    use crate::outside::{Agent, Row};
    let row = |agent: Agent| Row {
        agent,
        title: agent.title(),
        about: agent.about(),
        notice: agent.notice(),
        download: None,
    };
    let here = [row(Agent::Codex)];
    assert!(matches!(
        pc(&[], 32).offer(&here),
        Offer::Outside(Agent::Codex)
    ));
    assert!(matches!(pc(&[], 32).offer(&[]), Offer::Nothing));
    // Nothing is sent anywhere by default where a local model works.
    assert!(matches!(pc(&[12_282], 32).offer(&here), Offer::Model(_)));
}
