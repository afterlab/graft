//! Which of the Outputs selection the media viewer shows (a single clip or sound, or an A/B pair).

use gpui_kit::*;

use super::{OutputsPanel, ViewMode};
use crate::media::{CompareMedia, CompareMode, MediaKind, MediaSource};
use crate::viewer::item::OutputItem;
use crate::viewer::route::MediaKind as Shown;

impl OutputsPanel {
    fn media_source(item: &OutputItem) -> MediaSource {
        let mut meta = match &item.meta {
            serde_json::Value::Object(m) => m.clone(),
            _ => serde_json::Map::new(),
        };
        for (key, value) in [("width", item.width.map(u64::from)), ("height", item.height.map(u64::from)), ("duration_ms", item.duration_ms)] {
            if let Some(v) = value {
                meta.entry(key).or_insert_with(|| v.into());
            }
        }
        MediaSource::new(item.path.clone(), item.mime.clone(), serde_json::Value::Object(meta))
    }

    /// Whether A and B go to the media compare view: two clips, two sounds, or two pictures as an onion skin (the pixel
    /// viewer draws the other modes of pictures itself).
    pub(in crate::viewer) fn media_pair(&self) -> Option<(MediaSource, MediaSource, CompareMedia, CompareMode)> {
        let mode = match self.mode {
            ViewMode::Side => CompareMode::SideBySide,
            ViewMode::Wipe => CompareMode::Wipe,
            ViewMode::Difference => CompareMode::Difference,
            ViewMode::Onion => CompareMode::Onion,
            _ => return None,
        };
        let (a, b) = (self.selected(self.a)?, self.selected(self.b)?);
        let (sa, sb) = (Self::media_source(a), Self::media_source(b));
        let media = match (sa.kind().is_picture(), sb.kind().is_picture(), sa.kind(), sb.kind()) {
            (true, true, ..) => CompareMedia::Image,
            (_, _, MediaKind::Video, MediaKind::Video) => CompareMedia::Video,
            (_, _, MediaKind::Audio, MediaKind::Audio) => CompareMedia::Audio,
            _ => return None,
        };
        (media != CompareMedia::Image || mode == CompareMode::Onion).then_some((sa, sb, media, mode))
    }

    /// Feed the media viewer what the selection and mode ask for (only when they changed).
    pub(in crate::viewer) fn sync_media(&mut self, cx: &mut Context<Self>) {
        let key = (self.a, self.b, self.mode);
        if self.media_key == Some(key) {
            return;
        }
        self.media_key = Some(key);
        if let Some((a, b, media, mode)) = self.media_pair() {
            self.media.update(cx, |m, cx| m.set_compare(vec![a], vec![b], media, mode, cx));
            return;
        }
        let single = self.selected(self.a).filter(|i| !matches!(i.media(), Shown::Image | Shown::Other)).map(Self::media_source);
        self.media.update(cx, |m, cx| m.set_sources(single.into_iter().collect(), cx));
    }
}
