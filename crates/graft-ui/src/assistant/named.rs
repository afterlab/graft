//! The assets a message names, over the box: what goes to whom with it, before it is sent. Only when an outside program
//! answers; the model on this PC sends nothing anywhere.

use gpui_kit::*;
use graft_tokens as tk;
use graft_types::Asset;
use graft_types::asset_names::{KnownNames, find_names};

use super::panel::AssistantPanel;
use super::transcript;
use crate::icons::Icon;
use crate::theme::{self, StyledExt as _};

/// The text without this asset's names.
fn without(text: &str, asset: &Asset) -> String {
    let labels: Option<Vec<String>> = asset
        .now()
        .map(|v| v.files.iter().map(|f| f.label.clone()).collect());
    let known = KnownNames::new([(asset.name.clone(), labels.unwrap_or_default())]);
    let mut out = text.to_owned();
    for found in find_names(text, &known).into_iter().rev() {
        out.replace_range(found.range, "");
    }
    out.split(' ')
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

impl AssistantPanel {
    /// One tile for each asset of the message that an outside program gets told about.
    pub(super) fn named_tiles(&self, window: &mut Window, cx: &mut Context<Self>) -> Option<Div> {
        let text = self.composer.input.as_ref()?.read(cx).value();
        let (company, assets) = self.talk.as_ref()?.sent_with(&text)?;
        let tiles: Vec<_> = assets
            .into_iter()
            .map(|asset| self.named_tile(asset, company, window, cx))
            .collect();
        Some(
            div()
                .w_full()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xs))
                .children(tiles),
        )
    }

    fn named_tile(
        &self,
        asset: Asset,
        company: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let name = format!("@{}", asset.name);
        let says = format!("Sends name, type, labels and description to {company}");
        let spoken = format!("{name}. {says}.");
        let file = crate::assets_tab::face_file(&asset).cloned();
        let side = theme::px_size(tk::Size::ControlRoomy);
        let picture = crate::assets_tab::small_picture(&asset, file.as_ref(), side, window, cx);
        let remove = asset.clone();
        div()
            .id(SharedString::from(format!("named-{name}")))
            .debug_selector({
                let name = asset.name.clone();
                move || format!("named-{name}")
            })
            .role(Role::Group)
            .aria_label(spoken)
            .w_full()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .p(theme::px_space(tk::Space::Xs))
            .rounded(theme::px_radius(tk::Radius::Medium))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .child(picture)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .type_role(tk::TypeRole::UiSmall)
                    .child(div().truncate().child(name.clone()))
                    .child(
                        div()
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(says),
                    ),
            )
            .child(
                transcript::press(
                    "assistant-named-remove",
                    Icon::Close,
                    "Take it out of the message",
                )
                .tab_index(0)
                .on_click(cx.listener(move |this, _, window, cx| {
                    cx.stop_propagation();
                    let mut draft = this.draft(cx);
                    draft.text = without(&draft.text, &remove);
                    this.fill(draft, window, cx);
                    this.focus_box(window, cx);
                })),
            )
    }

    /// "From Assets…" under "+": the chosen asset's name is written where the caret is.
    pub(super) fn name_from_assets(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let panel = cx.weak_entity();
        crate::assets_tab::picker::choose(
            "From Assets",
            None,
            window,
            cx,
            move |id, window, cx| {
                let Some(engine) = crate::models::downloads::engine(cx) else {
                    return;
                };
                let Some(asset) = engine.asset_library().get(&id) else {
                    return;
                };
                panel
                    .update(cx, |this, cx| this.write_at_caret(&asset.name, window, cx))
                    .ok();
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::without;

    #[test]
    fn a_tile_takes_its_name_out_of_the_message() {
        let asset: graft_types::Asset = serde_json::from_value(serde_json::json!({
            "format": "graft.asset", "version": 1, "id": "as_00000000000000000000000000000001", "rev": 1,
            "name": "tom", "kind": "character", "made": "", "changed": "", "current": 1,
            "versions": [{"n": 1, "made": "", "files": []}], "last": 1
        }))
        .expect("an asset");
        assert_eq!(
            without("what about @tom and @mira", &asset),
            "what about and @mira"
        );
    }
}
