//! The Pick node of `graft.std` (category `utils/flow`): stop at a batch, choose, continue. Its spec lives here;
//! the engine runs it itself (it reads the image batch from its worker and writes the candidates as previews),
//! so `graft_std::node` has no implementation for its entry.

use super::{input, node, output, with};
use serde_json::{Value, json};

pub const PICK: &str = "std.pick";

pub(super) fn nodes() -> Vec<Value> {
    let mut pick = node(
        "Pick",
        "Pick",
        "utils/flow",
        "Stops the run at a batch so you can choose. The candidates show on the node; with nothing picked, Pick and the \
         nodes after it do not run. Pick one or more (their numbers, 1 = the first) and run again: everything before Pick \
         comes from the cache and the picked images go on as a batch.",
        PICK,
        vec![
            with(
                input("images", "Image"),
                json!({"link_only": true, "description": "The candidates: an image batch."}),
            ),
            with(
                input("pick", "String"),
                json!({
                    "default": "",
                    "widget": {"text": {}},
                    "description": "Candidate numbers to pass on, 1 = the first: 3, or 2, 5, or 1-3. Empty: the run stops here and shows the candidates."
                }),
            ),
        ],
        vec![
            with(
                output("image", "Image"),
                json!({"description": "The picked candidates, in the order given."}),
            ),
            with(
                output("candidates", "List<File<image/png>>"),
                json!({"description": "Every candidate as a preview PNG (session files)."}),
            ),
        ],
    );
    // Always part of the run, so the candidates show also when nothing reads its image yet.
    pick["output_node"] = json!(true);
    pick["writes"] = json!("session");
    vec![pick]
}
