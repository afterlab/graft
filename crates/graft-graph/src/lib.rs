//! The graph document and the only write path to it (contracts C2 and C3).
//!
//! The UI, MCP and CLI change a graph only by submitting a [`Transaction`] to a [`Session`].
//! Transactions are atomic, validated, invertible and labelled with their [`Origin`].
//! Normative prose: `docs/contracts/graph-format.md` and `docs/contracts/core-api.md`.

mod apply;
pub mod arrange;
pub mod asset_report;
pub mod assets;
mod cfg_scale;
mod changes;
pub mod constant;
pub mod diag;
pub mod doc;
mod elsewhere;
pub mod files;
pub mod fitting;
pub mod flow;
pub mod fragment;
pub mod frames;
mod groups;
pub mod history;
pub mod loaders;
pub mod migrate;
pub mod named;
pub mod ops;
pub mod options;
mod part;
pub mod parts;
mod past;
mod place;
pub mod problems;
pub mod reading;
pub mod selection;
pub mod session;
pub mod size;
pub mod sockets;
pub mod sources;
mod take_back;
mod topology;
mod trace;
mod typer;
mod unknown;
mod validate;
mod words;

pub use asset_report::*;
pub use cfg_scale::{counts_cfg_from_0, raise_given};
pub use constant::*;
pub use diag::*;
pub use doc::*;
pub use elsewhere::{Chosen, last_part, names_for_sharing, value_for_sharing};
pub use files::{FileSite, file_sites, name_inputs_in_full, rewrite_in_place, rewrite_ops};
pub use fitting::{Fitting, SamplingValues, model_settings};
pub use flow::{FlowKind, flow_body, flow_ports};
pub use fragment::*;
pub use groups::*;
pub use history::*;
use migrate::migrate_layout;
pub use migrate::{Migrated, current_input, current_type, migrate_document, migrate_node_document};
pub use ops::*;
pub use part::{describe_subgraph, read_part};
pub use parts::Parts;
pub use place::{node_at, seed_port, value_place};
pub use problems::*;
pub use reading::*;
pub use selection::*;
pub use session::*;
pub use sources::*;
pub use typer::{node_spec, resolve_spec, with_settings};
pub use validate::{model_archs, validate as document_problems};
pub use words::WordsChanged;

#[cfg(test)]
mod arrange_frame_tests;
#[cfg(test)]
mod arrange_tests;
#[cfg(test)]
mod doc_tests;
#[cfg(test)]
mod fitting_tests;
#[cfg(test)]
mod groups_tests;
#[cfg(test)]
mod history_tests;
#[cfg(test)]
mod settings_tests;
