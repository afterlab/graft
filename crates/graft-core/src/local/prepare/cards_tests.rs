//! The model library: the shipped cards against their templates, and what a card says of this PC.

use super::*;
use crate::{Fit, ModelCardInfo};
use graft_types::LicenseTerms;

fn room(gib: u64) -> Room {
    Room {
        card: (gib > 0).then(|| (format!("NVIDIA GeForce RTX {gib}"), gib * GIB)),
        ram: Some(64 * GIB),
        token: true,
    }
}

fn card<'a>(cards: &'a [ModelCardInfo], id: &str) -> &'a ModelCardInfo {
    let found = cards.iter().find(|c| c.id == id);
    found.unwrap_or_else(|| panic!("no card {id}"))
}

fn ids(models: &[crate::CardModel]) -> Vec<&str> {
    models.iter().map(|m| m.model.as_str()).collect()
}

/// Every shipped card on a PC without models: its template exists and takes each of its versions, everything it needs has a
/// source and a licence, and no declared model is left without a card.
#[tokio::test(flavor = "multi_thread")]
async fn every_shipped_card_is_whole() {
    let home = Home::new("shipped-cards");
    let mut config = home.config();
    config.plugin_dirs = crate::builtin_pack_roots();
    let engine = LocalEngine::start(config, true).expect("an engine");
    engine.know_room().await;
    let registry = engine.nodes.get();
    let templates = crate::templates::templates();
    let art = crate::library_art::library_art();
    let mut wrong = Vec::new();
    for gib in [0, 8, 16, 24] {
        engine.models().set_room(room(gib));
        let cards = engine.model_cards();
        // No plain card: every declared model is a version, an extra or a part of a shipped one.
        assert_eq!(cards.len(), registry.model_cards().len());
        for (plugin, declared) in registry.model_cards() {
            let info = card(&cards, &declared.id);
            assert_eq!(info.plugin, plugin.as_str());
            let at = format!("{} on {gib} GB", info.id);
            assert_eq!(info.versions.len(), declared.versions.len(), "{at}");
            assert_eq!(info.extras.len(), declared.extras.len(), "{at}");
            assert!(info.terms.is_some(), "{at}: a licence without plain words");
            assert_ne!(info.section, crate::OTHER_SECTION, "{at}");
            assert!(!info.installed && !info.ready && !info.needs_token, "{at}");
            let best = &info.versions[info.recommended];
            assert!(!best.by_hand, "{at}");
            for v in &info.versions {
                let version = format!("{at}: {}", v.label);
                if !v.missing.is_empty() {
                    wrong.push(format!("{version}: no source for {:?}", v.missing));
                }
                let sum = v.models.iter().chain(&v.parts).map(|m| m.bytes);
                assert_eq!(v.download_bytes, sum.sum::<u64>(), "{version}");
                let Some(t) = templates
                    .iter()
                    .find(|t| Some(&t.name) == v.template.as_ref())
                else {
                    // Downloaded for a workflow of one's own.
                    if !v.by_hand {
                        wrong.push(format!("{version}: no template"));
                    }
                    continue;
                };
                let instead = v.models.iter();
                let changes = Changes {
                    instead: instead
                        .map(|m| (m.plugin.clone(), m.model.clone()))
                        .collect(),
                    ..Changes::default()
                };
                // "Try it" opens the workflow of the card's own picture where there is one.
                let shot = art.get(&info.id).filter(|_| !v.by_hand);
                let shot = shot.and_then(|a| a.new_document());
                for (name, graph) in [(&*t.name, Some(&t.graph)), ("the shot", shot.as_ref())] {
                    let Some(graph) = graph else { continue };
                    let (draft, _) = engine.models_of(graph, &changes);
                    let rows = draft.plan.downloads.into_iter().map(|d| d.model);
                    let rows: Vec<String> = rows.collect();
                    for m in v.models.iter().filter(|m| !rows.contains(&m.model)) {
                        wrong.push(format!("{version}: {name} does not take {}", m.model));
                    }
                }
            }
        }
    }
    assert!(registry.model_cards().len() >= 84);
    wrong.sort();
    wrong.dedup();
    assert!(wrong.is_empty(), "{wrong:#?}");
    engine.shutdown().await;
}

/// A plugin of before 0.1.5 has no cards, and an author may forget a model: each is listed by its own title.
#[tokio::test]
async fn a_pack_without_cards_still_lists_its_models() {
    let mut home = Home::new("no-cards");
    home.model(
        "net",
        "diffusion_model",
        "net",
        300,
        json!({"needs": ["codec"], "license": {"name": "house"}}),
    )
    .model("codec", "vae", "net", 100, json!({}));
    let engine = home.engine().await;
    let cards = engine.list_model_cards().await.expect("the library");
    assert_eq!(
        cards.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(),
        ["net"]
    );
    let net = &cards[0];
    assert_eq!(
        (net.title.as_str(), net.maker.as_str()),
        ("The net", "Test")
    );
    assert_eq!(net.section, crate::OTHER_SECTION);
    // Without a card the small ones run on the processor, films do not.
    engine.models().set_room(Room {
        card: None,
        ..small_card(0)
    });
    let without = engine.list_model_cards().await.expect("the library");
    let fits: Vec<Fit> = without.iter().map(|c| c.versions[0].fit).collect();
    assert_eq!(fits, [Fit::Processor, Fit::NoCard]);
    assert_eq!(ids(&net.versions[0].parts), ["codec"]);
    assert_eq!(net.versions[0].template, None);
    let license = net.license.as_ref().expect("a licence");
    assert_eq!(license.sentence(), "Read the licence before commercial use");
    assert_eq!(net.terms, None);
    engine.shutdown().await;
}

/// The version for this PC, what it would download, what is here, the token and the strictest licence.
#[tokio::test]
async fn a_card_says_what_fits_what_is_here_and_what_is_left() {
    let mut home = Home::new("card-state");
    let free = json!({"license": {"name": "mit", "plain": "Free to use", "terms": "free"}});
    let paid = json!({"license": {"name": "house", "plain": "Ask first", "terms": "limits"}, "needs": ["codec"]});
    let mut gated = paid.clone();
    gated["gated"] = json!(true);
    home.model("net-big", "diffusion_model", "net", 900, paid.clone())
        .model("net-small", "diffusion_model", "net", 300, paid)
        .model("net-old", "diffusion_model", "net", 800, free.clone())
        .model("net-shut", "diffusion_model", "net", 700, gated)
        .model("codec", "vae", "net", 100, free.clone())
        .model("style", "lora", "net", 50, free);
    home.pack(|m| {
        m["cards"] = json!([
            {"id": "net", "title": "Net", "maker": "Example Lab", "section": "holograms", "summary": "Test pictures",
             "versions": [
                {"label": "big", "models": ["net-big"]}, {"label": "small", "models": ["net-small"]},
                {"label": "old", "models": ["net-old"], "by_hand": true}, {"label": "gone", "models": ["nowhere"]}],
             "extras": ["test.pack/style"], "template": "not-shipped", "pick": true},
            {"id": "shut", "title": "Shut", "maker": "Example Lab", "section": "video", "summary": "Behind a gate",
             "versions": [{"label": "one", "models": ["net-shut"]}]},
            {"id": "broken", "title": "No summary"},
            {"id": "empty", "title": "Empty", "maker": "x", "section": "video", "summary": "x",
             "versions": [{"label": "gone", "models": ["nowhere"]}]}
        ]);
    });
    let engine = home.engine().await;
    let size = |id: &str| {
        let models = engine.declared_models();
        let found = models.iter().find(|d| d.model.id == id);
        found.expect("declared").model.total_bytes()
    };
    let small_card = |bytes: u64| Room {
        card: Some(("NVIDIA GeForce RTX 1".into(), bytes)),
        ram: Some(64 * GIB),
        token: false,
    };
    engine.models().set_room(small_card(size("net-big")));
    let cards = engine.list_model_cards().await.expect("the library");
    let names: Vec<&str> = cards.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(names, ["net", "shut"]);

    // Three quarters of the card do not hold the big one, and the older one is never the answer.
    let net = &cards[0];
    let labels: Vec<&str> = net.versions.iter().map(|v| v.label.as_str()).collect();
    assert_eq!((labels, net.recommended), (vec!["big", "small", "old"], 1));
    let fits: Vec<Fit> = net.versions.iter().map(|v| v.fit).collect();
    assert_eq!(fits, [Fit::Slower, Fit::Fits, Fit::Slower]);
    assert_eq!(net.section, crate::OTHER_SECTION);
    // Without a card the small ones run on the processor, films do not.
    engine.models().set_room(Room {
        card: None,
        ..small_card(0)
    });
    let without = engine.list_model_cards().await.expect("the library");
    let fits: Vec<Fit> = without.iter().map(|c| c.versions[0].fit).collect();
    assert_eq!(fits, [Fit::Processor, Fit::NoCard]);
    assert_eq!(
        (net.pick, net.installed, net.needs_token),
        (true, false, false)
    );
    let small = &net.versions[1];
    assert_eq!(ids(&small.parts), ["codec"]);
    assert_eq!(small.download_bytes, size("net-small") + size("codec"));
    assert_eq!(small.template, None);
    assert_eq!(ids(&net.extras), ["style"]);
    assert_eq!(net.terms, Some(LicenseTerms::Limits));
    assert!(cards[1].needs_token);
    let of = |id: &str| {
        engine
            .declared_models()
            .into_iter()
            .find(|d| d.model.id == id)
            .expect("declared")
            .card
    };
    assert_eq!(
        (
            of("net-old").as_deref(),
            of("style").as_deref(),
            of("codec")
        ),
        (Some("net"), Some("net"), None)
    );

    let req = crate::ModelDownloadRequest {
        plugin: "test.pack".into(),
        model: Some("net-small".into()),
        origin: Origin::Ui,
        approvals: Vec::new(),
        asked: true,
    };
    engine.download_models(req).await.expect("downloaded");
    let cards = engine.list_model_cards().await.expect("the library");
    let net = &cards[0];
    assert!(net.installed && net.versions[1].installed && !net.versions[0].installed);
    assert_eq!(net.versions[1].download_bytes, size("codec"));
    engine.shutdown().await;
}

/// The starter models of 0.1.0 to 0.1.4 went into ComfyUI-style folders. One of them is the declared model although
/// nobody hashed it since; a file of another size is not.
#[tokio::test]
async fn a_model_from_the_old_starters_is_installed() {
    let mut home = Home::new("old-starter");
    home.model("net", "diffusion_model", "net", 300, json!({}))
        .model("codec", "vae", "net", 100, json!({}));
    home.pack(|_| {});
    let folder = home.dir.join("data/models");
    std::fs::create_dir_all(folder.join("diffusion_models")).expect("a folder");
    std::fs::create_dir_all(folder.join("vae")).expect("a folder");
    std::fs::write(
        folder.join("diffusion_models/net.safetensors"),
        weights("net", 300),
    )
    .expect("a file");
    std::fs::write(folder.join("vae/codec.safetensors"), weights("codec", 99)).expect("a file");
    let engine = home.engine().await;
    engine.models().scan().expect("a scan");
    let here = |id: &str| {
        engine
            .declared_models()
            .into_iter()
            .find(|d| d.model.id == id)
            .expect("declared")
            .installed
    };
    assert_eq!(
        here("net").as_deref(),
        Some("diffusion_models/net.safetensors")
    );
    assert_eq!(here("codec"), None);
    let cards = engine.list_model_cards().await.expect("the library");
    assert!(card(&cards, "net").installed && !card(&cards, "codec").installed);
    engine.shutdown().await;
}
