//! Wildcard banks: lists of entries a wildcard or `RandomChoice` draws from. They come from the
//! document's `banks` section, then from `.txt` files in the configured wildcard folders.

mod parse;
mod source;

pub use parse::parse_bank;
pub use source::{BankSource, MAX_BANK_BYTES};
