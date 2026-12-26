//! How the dock's mesh viewer draws a model: the display mode (textured, solid, wireframe, solid with
//! wireframe, colours, normals, parts, UV checker) and the toggles (flat shading, back faces, ground grid,
//! axes, bounding box, lights, background). One choice for every dock viewer, kept in
//! `<data dir>/ui/mesh-view.json` so it holds for the next model and after a restart. Node-body stills
//! never use it: they stay textured.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::load::Mesh;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Base colours, textures and vertex colours, lit (the look before display modes).
    #[default]
    Textured,
    /// Neutral clay, lit; textures and colours ignored.
    Solid,
    /// Edges only.
    Wireframe,
    /// Solid with its visible edges on top.
    SolidWire,
    /// Base colours and vertex colours without textures.
    Colours,
    /// Surface normals as colours.
    Normals,
    /// Each part in its own colour.
    Parts,
    /// A checker texture through the model's texture coordinates.
    UvChecker,
}

impl Mode {
    pub const ALL: [Mode; 8] = [
        Mode::Textured,
        Mode::Solid,
        Mode::Wireframe,
        Mode::SolidWire,
        Mode::Colours,
        Mode::Normals,
        Mode::Parts,
        Mode::UvChecker,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Mode::Textured => "Textured",
            Mode::Solid => "Solid",
            Mode::Wireframe => "Wireframe",
            Mode::SolidWire => "Solid + wireframe",
            Mode::Colours => "Colours",
            Mode::Normals => "Normals",
            Mode::Parts => "Parts",
            Mode::UvChecker => "UV checker",
        }
    }

    /// Why the mode cannot draw `mesh`, when it cannot.
    pub fn unavailable(self, mesh: &Mesh) -> Option<&'static str> {
        (self == Mode::UvChecker && !mesh.has_uvs()).then_some("this model has no texture coordinates")
    }

    /// Whether the mode draws edges.
    pub fn wire(self) -> bool {
        matches!(self, Mode::Wireframe | Mode::SolidWire)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackFaces {
    /// Both sides drawn and lit alike.
    #[default]
    Show,
    /// Faces turned away from the camera are not drawn.
    Cull,
    /// Faces turned away are drawn in red.
    Tint,
}

impl BackFaces {
    pub const ALL: [BackFaces; 3] = [BackFaces::Show, BackFaces::Cull, BackFaces::Tint];

    pub fn label(self) -> &'static str {
        match self {
            BackFaces::Show => "Show",
            BackFaces::Cull => "Cull",
            BackFaces::Tint => "Tint",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Lights {
    /// A key light above left and a head light.
    #[default]
    Studio,
    /// Even light: colours as they are, no shading.
    Flat,
}

impl Lights {
    pub const ALL: [Lights; 2] = [Lights::Studio, Lights::Flat];

    pub fn label(self) -> &'static str {
        match self {
            Lights::Studio => "Studio",
            Lights::Flat => "Flat",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Background {
    /// The panel's own dark surface.
    #[default]
    Dark,
    Light,
    Checker,
}

impl Background {
    pub const ALL: [Background; 3] = [Background::Dark, Background::Light, Background::Checker];

    pub fn label(self) -> &'static str {
        match self {
            Background::Dark => "Dark",
            Background::Light => "Light",
            Background::Checker => "Checker",
        }
    }
}

/// The display mode and toggles. The defaults are the look before display modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct Look {
    /// The chosen mode; none: textured when the model has textures or colours, else solid.
    pub mode: Option<Mode>,
    /// Flat shading (one normal per face) instead of smooth.
    pub flat: bool,
    pub back_faces: BackFaces,
    pub grid: bool,
    pub axes: bool,
    pub bounds: bool,
    pub lights: Lights,
    pub background: Background,
}

impl Look {
    /// The mode `mesh` is drawn in: the chosen one when it can draw the model, else the model's own.
    pub fn mode_for(&self, mesh: &Mesh) -> Mode {
        match self.mode {
            Some(mode) if mode.unavailable(mesh).is_none() => mode,
            _ if mesh.has_own_colours() => Mode::Textured,
            _ => Mode::Solid,
        }
    }

    /// The next of `ALL` after `now` (wrapping).
    pub fn next<T: Copy + PartialEq>(all: &[T], now: T) -> T {
        let at = all.iter().position(|&x| x == now).unwrap_or(0);
        all[(at + 1) % all.len()]
    }
}

struct Store {
    look: Look,
    file: Option<PathBuf>,
}

static STORE: Mutex<Store> = Mutex::new(Store {
    look: Look {
        mode: None,
        flat: false,
        back_faces: BackFaces::Show,
        grid: false,
        axes: false,
        bounds: false,
        lights: Lights::Studio,
        background: Background::Dark,
    },
    file: None,
});

/// `<data_dir>/ui/mesh-view.json`.
pub fn path_in(data_dir: &Path) -> PathBuf {
    data_dir.join("ui").join("mesh-view.json")
}

/// Read the saved look from `data_dir` and save every change there from now on (call once at start-up).
pub fn init(data_dir: &Path) {
    let file = path_in(data_dir);
    let look = read(&file);
    let mut store = STORE.lock().unwrap_or_else(|e| e.into_inner());
    *store = Store { look, file: Some(file) };
}

fn read(file: &Path) -> Look {
    let Ok(text) = std::fs::read_to_string(file) else {
        return Look::default();
    };
    serde_json::from_str(&text).unwrap_or_else(|e| {
        tracing::warn!("ignoring unreadable 3D viewer settings: {e}");
        Look::default()
    })
}

/// The look every dock viewer draws with now.
pub fn current() -> Look {
    STORE.lock().unwrap_or_else(|e| e.into_inner()).look
}

/// Make `look` the one every dock viewer draws with, and save it.
pub fn set(look: Look) {
    let mut store = STORE.lock().unwrap_or_else(|e| e.into_inner());
    if store.look == look {
        return;
    }
    store.look = look;
    if let Some(file) = &store.file
        && let Err(e) = save(file, &look)
    {
        tracing::warn!("could not save the 3D viewer settings: {e}");
    }
}

fn save(file: &Path, look: &Look) -> std::io::Result<()> {
    let bytes = serde_json::to_vec_pretty(look).map_err(std::io::Error::other)?;
    graft_types::fs_util::write_atomic(file, &bytes)
}

/// Change the look with `f` (and save it).
pub fn change(f: impl FnOnce(&mut Look)) -> Look {
    let mut look = current();
    f(&mut look);
    set(look);
    look
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{Background, BackFaces, Look, Mode, path_in, read, save};

    /// The saved look is read back as it was saved; a damaged or older file gives the defaults
    /// (and unknown fields are skipped), so Reset and a fresh start look the same.
    #[test]
    fn the_look_is_saved_and_read_back() {
        let dir = std::env::temp_dir().join(format!("graft-mesh-look-{}", std::process::id()));
        let file = path_in(&dir);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        let look = Look {
            mode: Some(Mode::SolidWire),
            flat: true,
            back_faces: BackFaces::Tint,
            grid: true,
            axes: true,
            bounds: true,
            lights: super::Lights::Flat,
            background: Background::Checker,
        };
        save(&file, &look).unwrap();
        assert_eq!(read(&file), look, "as the next start reads it");
        std::fs::write(&file, br#"{"mode":"parts","grid":true,"later":1}"#).unwrap();
        assert_eq!(read(&file), Look { mode: Some(Mode::Parts), grid: true, ..Look::default() });
        std::fs::write(&file, b"{not json").unwrap();
        assert_eq!(read(&file), Look::default());
        assert_eq!(read(&dir.join("missing.json")), Look::default());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
