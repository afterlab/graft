//! The sections of the Start page: what a template makes, by the tags it carries.

use crate::icons::Icon;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Section {
    Pictures,
    Edit,
    Video,
    Music,
    Speech,
    Upscale,
    Control,
    Models3d,
    More,
}

impl Section {
    /// In the order the page lists them.
    pub const ALL: [Self; 9] = [
        Self::Pictures,
        Self::Edit,
        Self::Video,
        Self::Music,
        Self::Speech,
        Self::Upscale,
        Self::Control,
        Self::Models3d,
        Self::More,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Self::Pictures => "Pictures",
            Self::Edit => "Edit pictures",
            Self::Video => "Video",
            Self::Music => "Music and sound",
            Self::Speech => "Speech",
            Self::Upscale => "Upscale and repair",
            Self::Control => "Control and masks",
            Self::Models3d => "3D",
            Self::More => "More",
        }
    }

    pub fn icon(self) -> Icon {
        match self {
            Self::Pictures => Icon::Image,
            Self::Edit => Icon::Edit,
            Self::Video => Icon::Play,
            Self::Music => Icon::Waveform,
            Self::Speech => Icon::Chat,
            Self::Upscale => Icon::Fit,
            Self::Control => Icon::Sliders,
            Self::Models3d => Icon::Cube,
            Self::More => Icon::More,
        }
    }

    /// The first rule that names one of the tags decides: a clip with sound is a video, an upscaled clip is upscaled.
    /// What no rule names makes a picture from words.
    pub fn of(tags: &[String]) -> Self {
        const RULES: &[(&[&str], Section)] = &[
            (&["3d"], Section::Models3d),
            (&["xy grid", "publish", "describe", "material"], Section::More),
            (
                &["upscale", "restore", "face_restore", "hires", "detailer", "face"],
                Section::Upscale,
            ),
            (&["mmaudio"], Section::Music),
            (&["video"], Section::Video),
            (&["speech"], Section::Speech),
            (&["music", "audio"], Section::Music),
            (
                &["controlnet", "preprocessor", "matting", "segmentation", "layout", "regional"],
                Section::Control,
            ),
            (&["edit", "img2img", "layered", "svg"], Section::Edit),
        ];
        let named = |names: &[&str]| tags.iter().any(|t| names.contains(&t.as_str()));
        let rule = RULES.iter().find(|(names, _)| named(names));
        rule.map_or(Self::Pictures, |(_, section)| *section)
    }
}

#[cfg(test)]
mod tests {
    use super::Section;

    #[test]
    fn every_template_is_where_a_person_looks_for_it() {
        let all = crate::start::templates::templates();
        let of = |name: &str| {
            let t = all.iter().find(|t| t.name == name).expect(name);
            Section::of(&t.tags)
        };
        for (name, section) in [
            ("sdxl-text-to-image", Section::Pictures),
            ("flux-kontext-edit", Section::Edit),
            ("sdxl-hires-fix", Section::Upscale),
            ("ltx-2.5-text-to-video", Section::Video),
            ("wan22-s2v-speech-to-video", Section::Video),
            ("kandinsky-vsr-video-upscale", Section::Upscale),
            ("mmaudio-sound-for-video", Section::Music),
            ("overtone-restore-audio", Section::Upscale),
            ("whisper-subtitles", Section::Speech),
            ("sd15-controlnet", Section::Control),
            ("remove-background", Section::Control),
            ("dust-text-to-3d", Section::Models3d),
            ("xy-seed", Section::More),
        ] {
            assert_eq!(of(name), section, "{name}");
        }
        // Pictures is what no rule names: a new kind of template must not land there unseen.
        for t in all.iter().filter(|t| Section::of(&t.tags) == Section::Pictures) {
            assert!(t.title.contains("text to image"), "{} is no picture from words", t.title);
        }
    }
}
