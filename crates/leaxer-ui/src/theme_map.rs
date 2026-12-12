//! Every gpui-kit theme colour, derived from the Leaxer tokens. Nothing here picks a colour: roles
//! come from `leaxer-tokens` and the state recipes (hover = one step up the ladder, pressed = one
//! step down, coloured fills use `hover_of` / `pressed_of`).

use gpui_kit::component::theme::ThemeColor;
use gpui_kit::*;
use leaxer_tokens::{self as tk, ColorRole as R, State};

use crate::theme::hsla;

fn c(role: R) -> Hsla {
    hsla(tk::color(role))
}

fn hover(role: R) -> Hsla {
    hsla(tk::hover_of(tk::color(role)))
}

fn pressed(role: R) -> Hsla {
    hsla(tk::pressed_of(tk::color(role)))
}

fn rung(level: usize, state: State) -> Hsla {
    hsla(tk::surface(level, state))
}

fn socket(role: tk::SocketRole) -> Hsla {
    hsla(tk::socket(role))
}

/// The full gpui-kit colour set for the dark Leaxer theme.
pub fn colors() -> ThemeColor {
    let mut t = (*ThemeColor::dark()).clone();
    let clear = hsla(tk::color(R::Background).with_alpha(0.0));
    let wash = hsla(tk::selection_wash());

    // Base surfaces and ink.
    t.background = c(R::Background);
    t.foreground = c(R::Foreground);
    t.border = c(R::Border);
    t.input = c(R::BorderHover);
    t.muted = c(R::SurfaceRaised);
    t.muted_foreground = c(R::Muted);
    t.popover = c(R::SurfaceRaised);
    t.popover_foreground = c(R::Foreground);
    t.overlay = hsla(tk::color(R::CanvasBlack).with_alpha(tk::OVERLAY_OPACITY));
    t.window_border = c(R::Border);
    t.ring = c(R::Accent);
    t.caret = c(R::Foreground);
    t.selection = hsla(tk::color(R::Accent).with_alpha(tk::TEXT_SELECTION_OPACITY));
    t.drag_border = c(R::Accent);
    t.drop_target = wash;
    t.skeleton = c(R::Field);

    // Accent family: gpui-kit's `primary` is the brand fill; `accent` is its subtle hover wash.
    t.primary = c(R::Accent);
    t.primary_hover = c(R::AccentHover);
    t.primary_active = c(R::AccentPressed);
    t.primary_foreground = c(R::OnAccent);
    t.accent = c(R::SurfaceRaised);
    t.accent_foreground = c(R::Foreground);
    t.link = c(R::AccentHover);
    t.link_hover = hover(R::AccentHover);
    t.link_active = pressed(R::AccentHover);
    t.secondary = c(R::SurfaceRaised);
    t.secondary_hover = c(R::Field);
    t.secondary_active = c(R::Surface);
    t.secondary_foreground = c(R::Foreground);

    // Status colours.
    t.success = c(R::Ok);
    t.success_hover = hover(R::Ok);
    t.success_active = pressed(R::Ok);
    t.success_foreground = c(R::OnAccent);
    t.warning = c(R::Warn);
    t.warning_hover = hover(R::Warn);
    t.warning_active = pressed(R::Warn);
    t.warning_foreground = c(R::CanvasBlack);
    t.danger = c(R::Error);
    t.danger_hover = hover(R::Error);
    t.danger_active = pressed(R::Error);
    t.danger_foreground = c(R::OnAccent);
    t.info = c(R::Accent);
    t.info_hover = c(R::AccentHover);
    t.info_active = c(R::AccentPressed);
    t.info_foreground = c(R::OnAccent);
    t.red = c(R::Error);
    t.red_light = hover(R::Error);
    t.green = c(R::Ok);
    t.green_light = hover(R::Ok);

    // Buttons.
    t.button = rung(2, State::Normal);
    t.button_hover = rung(2, State::Hover);
    t.button_active = rung(2, State::Pressed);
    t.button_foreground = c(R::Foreground);
    t.button_primary = c(R::Accent);
    t.button_primary_hover = c(R::AccentHover);
    t.button_primary_active = c(R::AccentPressed);
    t.button_primary_foreground = c(R::OnAccent);
    t.button_secondary = rung(2, State::Normal);
    t.button_secondary_hover = rung(2, State::Hover);
    t.button_secondary_active = rung(2, State::Pressed);
    t.button_secondary_foreground = c(R::Foreground);
    t.button_danger = c(R::Error);
    t.button_danger_hover = hover(R::Error);
    t.button_danger_active = pressed(R::Error);
    t.button_danger_foreground = c(R::OnAccent);
    t.button_info = c(R::Accent);
    t.button_info_hover = c(R::AccentHover);
    t.button_info_active = c(R::AccentPressed);
    t.button_info_foreground = c(R::OnAccent);
    t.button_success = c(R::Ok);
    t.button_success_hover = hover(R::Ok);
    t.button_success_active = pressed(R::Ok);
    t.button_success_foreground = c(R::OnAccent);
    t.button_warning = c(R::Warn);
    t.button_warning_hover = hover(R::Warn);
    t.button_warning_active = pressed(R::Warn);
    t.button_warning_foreground = c(R::CanvasBlack);

    // Lists, tables, groups.
    t.list = c(R::Surface);
    t.list_even = c(R::Surface);
    t.list_head = c(R::SurfaceRaised);
    t.list_hover = rung(1, State::Hover);
    t.list_active = wash;
    t.list_active_border = c(R::Accent);
    t.list_highlight_foreground = c(R::AccentHover);
    // Workflow tabs (folder variant): the active tab joins the canvas below.
    t.tab_bar = c(R::Surface);
    t.tab = clear;
    t.tab_active = c(R::Canvas);
    t.tab_foreground = c(R::Muted);
    t.tab_active_foreground = c(R::Foreground);
    t.table = c(R::Surface);
    t.table_even = c(R::Surface);
    t.table_head = c(R::SurfaceRaised);
    t.table_head_foreground = c(R::Muted);
    t.table_foot = c(R::SurfaceRaised);
    t.table_foot_foreground = c(R::Muted);
    t.table_hover = rung(1, State::Hover);
    t.table_active = wash;
    t.table_active_border = c(R::Accent);
    t.table_row_border = c(R::Border);
    t.group_box = c(R::Surface);
    t.group_box_foreground = c(R::Foreground);
    t.description_list_label = c(R::Surface);
    t.description_list_label_foreground = c(R::Muted);
    t.accordion = c(R::Surface);

    // Tabs, bars, sidebar.
    t.tab_bar = c(R::Surface);
    t.tab_bar_segmented = c(R::SurfaceSunken);
    t.tab = clear;
    t.tab_foreground = c(R::Muted);
    t.tab_active = c(R::Background);
    t.tab_active_foreground = c(R::Foreground);
    t.title_bar = c(R::Surface);
    t.title_bar_border = c(R::Border);
    t.status_bar = c(R::Surface);
    t.status_bar_border = c(R::Border);
    t.sidebar = c(R::Surface);
    t.sidebar_foreground = c(R::Foreground);
    t.sidebar_border = c(R::Border);
    t.sidebar_accent = c(R::SurfaceRaised);
    t.sidebar_accent_foreground = c(R::Foreground);
    t.sidebar_primary = c(R::Accent);
    t.sidebar_primary_foreground = c(R::OnAccent);

    // Controls.
    t.scrollbar = clear;
    t.scrollbar_thumb = hsla(tk::color(R::BorderHover).with_alpha(tk::SCROLLBAR_THUMB_OPACITY));
    t.scrollbar_thumb_hover = c(R::BorderActive);
    t.slider_bar = c(R::Accent);
    t.slider_thumb = c(R::Foreground);
    t.switch = c(R::Field);
    t.switch_thumb = c(R::Foreground);
    t.progress_bar = c(R::Accent);

    // Charts follow the socket hues.
    t.chart_1 = socket(tk::SocketRole::Image);
    t.chart_2 = socket(tk::SocketRole::Latent);
    t.chart_3 = socket(tk::SocketRole::Model);
    t.chart_4 = socket(tk::SocketRole::Float);
    t.chart_5 = socket(tk::SocketRole::Conditioning);
    t.chart_bullish = c(R::Ok);
    t.chart_bearish = c(R::Error);
    t.chart_grid = c(R::Border);
    t
}
