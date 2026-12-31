//! The four small pictures of a library with nothing in it: a character, a place, an object and a sound. They are drawn
//! for Graft and are no assets.

use gpui_kit::*;
use std::sync::{Arc, OnceLock};

const PICTURES: [&[u8]; 3] = [
    include_bytes!("pictures/character.png"),
    include_bytes!("pictures/place.png"),
    include_bytes!("pictures/object.png"),
];

/// How loud the sound of the fourth is, from its start to its end.
const WAVE: [u8; 24] = [
    38, 142, 80, 172, 94, 146, 83, 208, 170, 128, 66, 224, 255, 83, 45, 170, 253, 45, 76, 102, 220,
    73, 90, 47,
];

pub fn pictures() -> &'static [Arc<Image>; 3] {
    static ALL: OnceLock<[Arc<Image>; 3]> = OnceLock::new();
    ALL.get_or_init(|| {
        PICTURES.map(|bytes| Arc::new(Image::from_bytes(ImageFormat::Png, bytes.to_vec())))
    })
}

pub fn wave() -> Arc<Vec<f32>> {
    Arc::new(WAVE.iter().map(|p| f32::from(*p) / 255.0).collect())
}
