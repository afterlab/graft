//! A workflow that uses assets goes to somebody else and comes back: the question of Export, and "Add to Assets".

use gpui_kit::TestAppContext;

use super::asset_tests::Lib;
use super::layout_tests::Dir;
use super::name_tests::{chips, people, template, write};
use crate::assets_tab::share;
use crate::canvas::names::{Sign, Way};

#[gpui_kit::test]
fn a_shared_workflow_brings_what_was_ticked(cx: &mut TestAppContext) {
    let dir = Dir::new("name-share");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    lib.cx.simulate_accessibility_activation();
    people(&mut lib);
    let canvas = template(&mut lib, "h3-reference-to-video.graft", "");
    write(&mut lib, "@mira at the @harbour ");
    chips(&canvas, &mut lib, |n| n.gets.is_some());
    // Templates name files of examples that are not here.
    canvas.update_in(lib.cx, |c, _, cx| c.drop_loaders_for_test(cx));
    let zip = lib.dir.join("film.zip");
    crate::docops::preset_export_target(zip.clone());
    lib.cx.dispatch_action(crate::actions::ExportWorkflow);
    lib.wait("the question", |s| {
        s.cx.update(|window, cx| share::top(window, cx).is_some())
    });
    lib.cx.run_until_parked();
    let told = super::asset_tests::spoken(lib.cx);
    let has = |line: &str| told.iter().any(|t| t.contains(line));
    assert!(
        has("This workflow uses 2 assets. Include them?"),
        "{told:?}"
    );
    assert!(
        has("CheckBox Include @harbour, Place · 1 picture · "),
        "{told:?}"
    );
    assert!(
        has("CheckBox Include @mira, Character · 3 pictures, voice · "),
        "{told:?}"
    );
    // The harbour stays here, by a click on its row.
    let row = lib
        .cx
        .debug_bounds("share-asset-0")
        .expect("the row")
        .center();
    lib.cx.simulate_click(row, Default::default());
    let view = lib
        .cx
        .update(|window, cx| share::top(window, cx))
        .expect("open");
    view.update_in(lib.cx, |v, window, cx| v.go(window, cx));
    lib.wait("the file", |s| {
        s.said().is_none() && zip.is_file() && std::fs::metadata(&zip).is_ok_and(|m| m.len() > 1000)
    });

    // On a PC without them.
    std::fs::remove_dir_all(lib.dir.join("assets")).expect("the library");
    lib.engine.asset_library().refresh().expect("read again");
    lib.shell
        .update(lib.cx, |s, cx| s.open_any(zip.clone(), cx));
    let names = chips(&canvas, &mut lib, |n| {
        n.chips.len() == 2
            && n.chips.iter().any(|c| c.sign == Sign::Brought)
            && n.chips.iter().any(|c| c.sign == Sign::Stops)
    });
    assert_eq!(names.chips[0].ways, [Way::Keep], "{names:?}");
    canvas.update_in(lib.cx, |c, _, cx| {
        c.show_text("n_pos", "text", 1.0);
        cx.notify();
    });
    lib.cx.run_until_parked();
    let keep = lib
        .cx
        .debug_bounds("name-Way(0, 0)")
        .expect("the button")
        .center();
    lib.cx.simulate_click(keep, Default::default());
    lib.wait("mira in the library", |s| {
        s.engine.asset_library().find("mira").is_some()
    });
    let mira = lib.named("mira");
    let now = mira.now().expect("a version");
    assert_eq!(now.description, "a woman with short grey hair");
    let labels: Vec<&str> = now.files.iter().map(|f| f.label.as_str()).collect();
    assert_eq!(labels, ["face", "full", "pet", "voice"]);
    chips(&canvas, &mut lib, |n| {
        n.chips[0].sign == Sign::None || n.chips[0].sign == Sign::Fewer
    });
}

/// A workflow without assets asks nothing.
#[gpui_kit::test]
fn one_without_assets_asks_nothing(cx: &mut TestAppContext) {
    let dir = Dir::new("name-share-none");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    template(&mut lib, "zimage-turbo.graft", "a pier");
    crate::docops::preset_export_target(lib.dir.join("none.zip"));
    lib.cx.dispatch_action(crate::actions::ExportWorkflow);
    lib.cx.run_until_parked();
    assert!(lib.cx.update(|window, cx| share::top(window, cx).is_none()));
}
