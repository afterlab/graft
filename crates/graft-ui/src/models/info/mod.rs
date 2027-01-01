//! Model Info, the details of a model in the Models panel: the selected model's preview, trigger words, base
//! model and description from its sidecars and header; notes, trigger words and the per-model defaults
//! (sampler, scheduler, steps, CFG, shift) to edit, saved to `<stem>.json` beside the model; and a
//! Civitai lookup by SHA-256 on request. Reading and writing is `graft_registry::sidecar`.

mod panel;
mod render;
#[cfg(test)]
mod tests;

pub(crate) use panel::InfoPane;
