//! The About box (Help > About Graft): the brand icon, the product name, the version, a one-line
//! description, the licence and the repository link, and Close, over a transparent catcher that closes it
//! on an outside click.

use gpui_kit::*;
use graft_tokens as tk;

use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::text_button;

/// The product name, as shown in the window title and the About box.
pub const PRODUCT: &str = "Graft";

/// The public repository (About) and its documentation index (Help > Documentation).
pub const REPOSITORY: &str = "https://github.com/afterlab/graft";
pub const DOCUMENTATION: &str = "https://github.com/afterlab/graft/blob/main/docs/README.md";

pub fn about_dialog(on_close: impl Fn(&mut Window, &mut App) + 'static) -> Stateful<Div> {
    let on_close = std::rc::Rc::new(on_close);
    let (close, close_button) = (on_close.clone(), on_close.clone());
    let line = |text: String, role: tk::TypeRole, ink: tk::ColorRole| {
        div()
            .type_role(role)
            .text_color(theme::color(ink))
            .child(text)
    };
    div()
        .id("about")
        .absolute()
        .inset_0()
        .occlude()
        .flex()
        .items_center()
        .justify_center()
        .on_click(move |_, window, cx| close(window, cx))
        .child(
            div()
                .id("about-box")
                .w(theme::px_size(tk::Size::ModelsDetailWidth))
                .max_w_full()
                .flex()
                .flex_col()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .p(theme::px_space(tk::Space::L))
                .rounded(theme::px_radius(tk::Radius::Large))
                .border_1()
                .border_color(theme::color(tk::ColorRole::BorderHover))
                .bg(theme::color(tk::ColorRole::SurfaceRaised))
                .elevation(tk::Elevation::Dialog)
                .occlude()
                .on_click(|_, _, _| {})
                .child(icon(Icon::Brand, tk::Size::Icon, tk::ColorRole::Foreground))
                .child(line(
                    PRODUCT.to_owned(),
                    tk::TypeRole::Title,
                    tk::ColorRole::Foreground,
                ))
                .child(line(
                    format!("Version {}", env!("CARGO_PKG_VERSION")),
                    tk::TypeRole::Ui,
                    tk::ColorRole::Muted,
                ))
                .child(line(
                    "Local generative media node graphs".to_owned(),
                    tk::TypeRole::Ui,
                    tk::ColorRole::Muted,
                ))
                .child(line(
                    "Apache License 2.0".to_owned(),
                    tk::TypeRole::UiSmall,
                    tk::ColorRole::Faint,
                ))
                .child(
                    div()
                        .id("about-repository")
                        .cursor_pointer()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Accent))
                        .hover(|s| s.text_color(theme::color(tk::ColorRole::AccentHover)))
                        .child(REPOSITORY.trim_start_matches("https://"))
                        .on_click(|_, _, cx| cx.open_url(REPOSITORY)),
                )
                .child(
                    div().pt(theme::px_space(tk::Space::S)).child(
                        text_button("about-close", "Close", true, true)
                            .on_click(move |_, window, cx| close_button(window, cx)),
                    ),
                ),
        )
}
