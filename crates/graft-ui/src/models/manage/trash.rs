//! Delete to the operating system's trash (Recycle Bin, freedesktop trash): nothing is removed for good.

use std::path::PathBuf;

pub fn to_trash(paths: Vec<PathBuf>) -> Result<(), String> {
    trash::delete_all(paths).map_err(|e| e.to_string())
}
