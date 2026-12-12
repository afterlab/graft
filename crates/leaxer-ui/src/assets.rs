//! Embedded assets: the vendored fonts and the icon subset, composed over gpui-kit's own bundle so
//! components that draw their built-in icons keep working.

use anyhow::Result;
use gpui_kit::{App, AssetSource, SharedString};
use std::borrow::Cow;

use crate::icons::Icon;

/// Inter (three static faces) and Geist Mono. The platform fonts never reach the UI.
const FONTS: [&[u8]; 4] = [
    include_bytes!("../../../assets/fonts/Inter-Regular.ttf"),
    include_bytes!("../../../assets/fonts/Inter-Medium.ttf"),
    include_bytes!("../../../assets/fonts/Inter-SemiBold.ttf"),
    include_bytes!("../../../assets/fonts/GeistMono-Variable.ttf"),
];

/// Register the vendored fonts with the text system. Call before the first window opens.
pub fn register_fonts(cx: &App) -> Result<()> {
    cx.text_system().add_fonts(FONTS.iter().map(|f| Cow::Borrowed(*f)).collect())?;
    Ok(())
}

/// The application's asset source: Leaxer icons first, then gpui-kit's bundle.
pub struct AppAssets;

impl AssetSource for AppAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        match Icon::from_path(path) {
            Some(icon) => Ok(Some(Cow::Borrowed(icon.svg_bytes()))),
            None => gpui_kit::assets::Assets.load(path),
        }
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let mut out: Vec<SharedString> =
            Icon::ALL.iter().map(|i| SharedString::from(i.path())).filter(|p| p.starts_with(path)).collect();
        out.extend(gpui_kit::assets::Assets.list(path)?);
        Ok(out)
    }
}
