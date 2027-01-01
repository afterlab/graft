//! `change_sockets`: adds, renames, removes and orders single sockets of a subgraph.

use super::*;

/// What one `change_sockets` asks for.
pub(super) struct Asked<'a> {
    pub add_inputs: &'a [NewInput],
    pub add_outputs: &'a [NewOutput],
    pub rename_inputs: &'a BTreeMap<PortName, PortName>,
    pub rename_outputs: &'a BTreeMap<PortName, PortName>,
    pub remove_inputs: &'a [PortName],
    pub remove_outputs: &'a [PortName],
    pub order_inputs: &'a [PortName],
    pub order_outputs: &'a [PortName],
}

pub(super) fn change_sockets(
    w: &mut Work,
    _id: &SubgraphId,
    asked: Asked,
) -> Result<Inverse, EditError> {
    let _ = (asked.add_inputs, asked.add_outputs);
    let _ = (asked.rename_inputs, asked.rename_outputs);
    let _ = (asked.remove_inputs, asked.remove_outputs);
    let _ = (asked.order_inputs, asked.order_outputs);
    Err(w.bad("change_sockets is not built in this version of Graft"))
}
