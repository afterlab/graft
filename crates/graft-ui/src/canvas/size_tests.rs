//! The size presets a latent node offers: the sizes its family is made for, and the one it is set to.

use super::model::WidgetKind;
use super::parts_tests::{catalog, one};
use crate::editor::Editor;
use std::collections::{HashMap, HashSet};

#[test]
fn a_size_preset_offers_what_the_family_samples() {
    let catalog = catalog();
    let offered = |arch: &str, preset: &str| {
        let inputs = serde_json::json!({"arch": {"value": arch}, "preset": {"value": preset}});
        let editor = Editor::new(one(&"graft.core@1.0/EmptyLatent".parse().unwrap(), inputs), catalog.clone());
        let graph = super::project::project(&editor, &HashSet::new(), &HashMap::new(), &[]);
        let node = &graph.nodes[graph.find("n_node").unwrap() as usize];
        let row = node.inputs.iter().find(|r| r.port.name.as_ref() == "preset").unwrap();
        let Some(WidgetKind::Select { options }) = &row.widget else { panic!("{arch}: no select") };
        options.iter().map(|o| o.to_string()).collect::<Vec<_>>()
    };
    let has = |arch: &str, size: &str| offered(arch, "1024x1024").iter().any(|o| o == size);
    for (arch, sizes) in [("sdxl", [false, false, false]), ("flux1", [true, false, false]), ("zimage", [true, true, false]), ("h3_image", [true, true, true])] {
        assert_eq!([has(arch, "1920x1080"), has(arch, "2560x1440"), has(arch, "3840x2160")], sizes, "{arch}");
        assert_eq!([has(arch, "1080x1920"), has(arch, "1440x2560"), has(arch, "2160x3840")], sizes, "{arch} portrait");
        assert!(has(arch, "1024x1024") && has(arch, "custom"), "{arch}");
    }
    // A graph that already has another size keeps it, and shows it.
    assert!(offered("sdxl", "3840x2160").iter().any(|o| o == "3840x2160"));
}
