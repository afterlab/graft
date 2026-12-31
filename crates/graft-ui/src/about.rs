//! The About box (Help > About Graft): the brand icon, the product name, the version, a one-line
//! description, the licence and the repository link, and Close.

use gpui_kit::*;
use graft_tokens as tk;

use crate::dialog::{Dialog, Held};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};

/// The product name, as shown in the window title and the About box.
pub const PRODUCT: &str = "Graft";

/// The public repository (About) and its documentation index (Help > Documentation).
pub const REPOSITORY: &str = "https://github.com/afterlab/graft";
pub const DOCUMENTATION: &str = "https://github.com/afterlab/graft/blob/main/docs/README.md";

pub fn about_dialog(held: &Held, close: impl Fn(&(), &mut Window, &mut App) + 'static) -> Dialog {
    let line = |text: String, role: tk::TypeRole, ink: tk::ColorRole| {
        div()
            .type_role(role)
            .text_color(theme::color(ink))
            .child(text)
    };
    let link = div()
        .id("about-repository")
        .role(Role::Link)
        .aria_label("The repository, in the browser")
        .tab_index(0)
        .cursor_pointer()
        .border_1()
        .border_color(transparent_black())
        .rounded(theme::px_radius(tk::Radius::Small))
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::AccentHover)))
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::AccentHover))
        .hover(|s| s.underline())
        .child(REPOSITORY.trim_start_matches("https://"))
        .on_click(|_, _, cx| cx.open_url(REPOSITORY));
    let body = div()
        .flex()
        .flex_col()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .child(icon(
            Icon::Brand,
            tk::Size::IconLarge,
            tk::ColorRole::Foreground,
        ))
        .child(line(
            format!("Version {}", env!("CARGO_PKG_VERSION")),
            tk::TypeRole::Ui,
            tk::ColorRole::Foreground,
        ))
        .child(line(
            "Local generative media node graphs".to_owned(),
            tk::TypeRole::Ui,
            tk::ColorRole::Muted,
        ))
        .child(line(
            "Apache License 2.0".to_owned(),
            tk::TypeRole::UiSmall,
            tk::ColorRole::Muted,
        ))
        .child(link);
    Dialog::new("about", format!("About {PRODUCT}"), held)
        .child(body)
        .cancel("Close", close)
}
