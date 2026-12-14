//! The Gallery sidebar (lane UIB, package GS). C0-ui left the entry hidden: set `enabled` and give
//! `build` the real panel (`super::Placeholder::view` is the starting point).

use super::{Side, SidebarEntry};

pub static ENTRY: SidebarEntry = SidebarEntry::stub("graft.sidebar.gallery", "Gallery", Side::Left);
