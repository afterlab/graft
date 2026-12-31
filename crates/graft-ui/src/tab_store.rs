//! The workflow tabs between sessions: which files are open, their order, pins and preview, and the order
//! they were last used in, in `<data dir>/ui/tabs.json`. Only names are kept, never a document: a restored tab
//! reads its file, and unsaved work comes from the engine's recovery folder. An unreadable file gives no tabs,
//! never an error.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Bump when the fields change their meaning.
const VERSION: u32 = 1;
/// A longer file is not ours.
const MAX_BYTES: u64 = 1 << 20;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SavedTab {
    pub path: PathBuf,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub preview: bool,
}

/// A tab without a file: the place of its document, if the recovery folder has it at the next start.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnfiledTab {
    /// The engine's id of the document.
    pub doc: String,
    /// Where it stands in the whole row, and in the order of use (0: on screen).
    pub at: usize,
    pub used: usize,
    #[serde(default)]
    pub pinned: bool,
}

/// A page in the tab row (the Model library), where it was.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SavedPage {
    pub page: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub place: String,
    /// It was on screen.
    #[serde(default)]
    pub shown: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SavedTabs {
    pub version: u32,
    /// In the order of the tab row.
    pub tabs: Vec<SavedTab>,
    /// The same files, the most recently used first: the first one was on screen.
    #[serde(default)]
    pub recent: Vec<PathBuf>,
    /// In the order of the tab row.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unfiled: Vec<UnfiledTab>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pages: Vec<SavedPage>,
}

impl Default for SavedTabs {
    fn default() -> Self {
        Self {
            version: VERSION,
            tabs: Vec::new(),
            recent: Vec::new(),
            unfiled: Vec::new(),
            pages: Vec::new(),
        }
    }
}

/// Where the tabs are kept.
#[derive(Clone, Debug)]
pub struct TabStore {
    path: PathBuf,
}

impl TabStore {
    /// Beside the layout file.
    pub fn beside(layout: &Path) -> Self {
        Self {
            path: layout.with_file_name("tabs.json"),
        }
    }

    pub fn load(&self) -> SavedTabs {
        let small = std::fs::metadata(&self.path).is_ok_and(|m| m.len() <= MAX_BYTES);
        let text = small.then(|| std::fs::read_to_string(&self.path).ok());
        let Some(text) = text.flatten() else {
            return SavedTabs::default();
        };
        match serde_json::from_str::<SavedTabs>(&text) {
            Ok(saved) if saved.version == VERSION => saved,
            Ok(_) => SavedTabs::default(),
            Err(e) => {
                tracing::warn!("ignoring unreadable tabs file {}: {e}", self.path.display());
                SavedTabs::default()
            }
        }
    }

    /// Atomic, so a crash never leaves half a list.
    pub fn save(&self, tabs: &SavedTabs) -> std::io::Result<()> {
        let text = serde_json::to_vec_pretty(tabs).map_err(std::io::Error::other)?;
        graft_types::fs_util::write_atomic(&self.path, &text)
    }
}
