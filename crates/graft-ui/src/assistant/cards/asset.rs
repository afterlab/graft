//! What the Assistant did to the user's assets, and what it asks about them: a card with the picture and Undo under the
//! step that made or changed one, and the picture in the questions before something is deleted or looked at.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::chats::{AssetTouch, ToolUse};
use graft_core::{ApprovalKind, ApprovalRequest};
use graft_tokens as tk;
use graft_types::Asset;

use crate::assets_tab::{face_file, small_picture, summed_up};
use crate::assistant::panel::AssistantPanel;
use crate::assistant::rows::Row;
use crate::assistant::transcript;
use crate::bridge::Severity;
use crate::snack;
use crate::theme::{self, StyledExt as _};

type Cx<'a> = Context<'a, AssistantPanel>;

fn found(name: &str, cx: &App) -> Option<Asset> {
    crate::models::downloads::engine(cx)?
        .asset_library()
        .find(name)
}

/// The line of the step, and under it a card for each asset it made or changed.
pub(in crate::assistant) fn card(
    panel: &mut AssistantPanel,
    row: &Row,
    tool: &ToolUse,
    window: &mut Window,
    cx: &mut Cx,
) -> AnyElement {
    let cards: Vec<_> = tool
        .assets
        .iter()
        .map(|touch| one(panel, &row.key.turn, touch, window, cx))
        .collect();
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xs))
        .child(panel.tool_line(row, tool, cx))
        .children(cards)
        .into_any_element()
}

fn one(
    panel: &AssistantPanel,
    turn: &str,
    touch: &AssetTouch,
    window: &mut Window,
    cx: &mut Cx,
) -> Stateful<Div> {
    let asset = crate::models::downloads::engine(cx).and_then(|e| e.asset_library().get(&touch.id));
    let name = format!("@{}", touch.name);
    let side = theme::px_size(tk::Size::ChatTile);
    let (picture, says) = match &asset {
        Some(asset) => {
            let file = face_file(asset).cloned();
            let from = file
                .as_ref()
                .map_or(String::new(), |f| format!(", from {}", f.name));
            (
                Some(small_picture(asset, file.as_ref(), side, window, cx)),
                format!("{}{from}", summed_up(asset)),
            )
        }
        None => (None, "It is not in the library any more".to_owned()),
    };
    let undoable = panel
        .talk
        .as_ref()
        .is_some_and(|t| t.asset_undo(turn, &touch.id));
    let spoken = format!("{name}, {says}");
    let spoken_name = name.clone();
    let (turn, id) = (turn.to_owned(), touch.id.clone());
    let me = cx.entity();
    let selector = touch.name.clone();
    super::frame()
        .id(SharedString::from(format!(
            "asset-{turn}-{}",
            touch.id.as_str()
        )))
        .debug_selector(move || format!("asset-card-{selector}"))
        .role(Role::Group)
        .aria_label(spoken)
        .child(
            div()
                .w_full()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .children(picture)
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(div().truncate().child(name))
                        .child(
                            div()
                                .type_role(tk::TypeRole::UiSmall)
                                .text_color(theme::color(tk::ColorRole::Muted))
                                .child(says),
                        ),
                )
                .when(undoable, |row| {
                    row.child(
                        transcript::words("asset-undo", "Undo")
                            .aria_label(format!("Undo what was done to {spoken_name}"))
                            .debug_selector(|| "asset-undo".into())
                            .on_click(move |_, _, cx| {
                                me.update(cx, |this, cx| {
                                    let stays =
                                        this.talk.as_ref().and_then(|t| t.undo_asset(&turn, &id));
                                    let said = stays.unwrap_or_else(|| "Taken back.".into());
                                    snack::show(Severity::Info, said, Vec::new(), cx);
                                    cx.notify();
                                })
                            }),
                    )
                }),
        )
}

/// How many assets a yes to the list would name, said behind what it lets a program read.
pub(super) fn counted(req: &ApprovalRequest, cx: &App) -> Option<String> {
    let ApprovalKind::AssetRead { name: None, .. } = &req.kind else {
        return None;
    };
    let names = crate::models::downloads::engine(cx)?
        .asset_library()
        .names()
        .ok()?;
    Some(format!(" of {}", crate::assets_tab::how_many(names.len())))
}

/// The picture and what it is, at the head of a question about one asset; with what would be shown of its pictures.
pub(crate) fn pictures(
    req: &ApprovalRequest,
    window: &mut Window,
    cx: &mut App,
) -> Option<Stateful<Div>> {
    let (name, listed) = match &req.kind {
        ApprovalKind::AssetChange { name, .. } => (name.clone(), None),
        ApprovalKind::AssetRead {
            name: Some(name), ..
        } => (name.clone(), req.details["files"].as_array().cloned()),
        _ => return None,
    };
    let asset = found(&name, cx)?;
    let side = theme::px_size(tk::Size::ChatTile);
    // A yes sends these: each is shown, by the content that would go.
    let shown: Vec<Div> = match &listed {
        Some(listed) => {
            let files = asset.versions.iter().flat_map(|v| &v.files);
            let of = |sha: &str| files.clone().find(|f| f.sha256.as_str() == sha).cloned();
            listed
                .iter()
                .filter_map(|l| of(l["sha256"].as_str()?))
                .map(|f| small_picture(&asset, Some(&f), side, window, cx))
                .collect()
        }
        None => {
            let file = face_file(&asset).cloned();
            vec![small_picture(&asset, file.as_ref(), side, window, cx)]
        }
    };
    let says = summed_up(&asset);
    Some(
        div()
            .id("question-asset")
            .debug_selector(|| "question-asset".into())
            .role(Role::Image)
            .aria_label(format!("@{name}, {says}"))
            .w_full()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .pl(theme::px_space(tk::Space::Gutter))
            .children(shown)
            .child(
                div()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(says),
            ),
    )
}
