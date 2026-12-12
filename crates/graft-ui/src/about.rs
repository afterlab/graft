//! The About box (Help > About Afterlab Graft): the brand icon, the product name, the version and a
//! one-line description, over a transparent catcher that closes it on an outside click.

use gpui_kit::*;
use graft_tokens as tk;

use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};

/// The product name, as shown in the window title and the About box.
pub const PRODUCT: &str = "Afterlab Graft";

pub fn about_dialog(on_close: impl Fn(&mut Window, &mut App) + 'static) -> Stateful<Div> {
    let on_close = std::rc::Rc::new(on_close);
    let close = on_close.clone();
    let line = |text: String, role: tk::TypeRole, ink: tk::ColorRole| div().type_role(role).text_color(theme::color(ink)).child(text);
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
                .child(icon(Icon::Brand, tk::Size::Icon, tk::ColorRole::Accent))
                .child(line(PRODUCT.to_owned(), tk::TypeRole::Title, tk::ColorRole::Foreground))
                .child(line(format!("Version {}", env!("CARGO_PKG_VERSION")), tk::TypeRole::Value, tk::ColorRole::Muted))
                .child(line("Local generative media node graphs".to_owned(), tk::TypeRole::Ui, tk::ColorRole::Muted)),
        )
}
