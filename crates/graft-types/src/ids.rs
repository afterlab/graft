//! Identifiers shared by documents, specs and protocols.

use crate::{string_id, string_serde};
use std::{fmt, str::FromStr};

string_id!(
    /// Node id, unique per scope: `[a-z][a-z0-9_]{1,31}`. Generated ids are `n_` + 6 base32 chars.
    NodeId
);
string_id!(
    /// Port name: `[a-z][a-z0-9_]*`, plus `name.N` for variadic instances.
    PortName
);
string_id!(
    /// Subgraph id: `sg_*`.
    SubgraphId
);
string_id!(
    /// Reroute id: `r_*` (layout only).
    RerouteId
);
string_id!(
    /// Frame id: `f_*` (layout only).
    FrameId
);
string_id!(
    /// Sticky note id: `sn_*` (layout only).
    NoteId
);
string_id!(
    /// Type variable name in a node spec (`A`, `T`).
    VarName
);

/// `[a-z][a-z0-9_]*` with at least `min` and at most `max` characters.
fn is_ident(s: &str, min: usize, max: usize) -> bool {
    (min..=max).contains(&s.len())
        && s.starts_with(|c: char| c.is_ascii_lowercase())
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// Ids of nodes, reroutes, frames and subgraphs share one rule: `[a-z][a-z0-9_]{1,31}`.
pub(crate) const MAX_ID_LEN: usize = 32;

impl NodeId {
    /// The reserved source node of a subgraph's inputs: `$in:<name>`.
    pub const SUBGRAPH_INPUTS: &'static str = "$in";

    /// The reserved destination of a subgraph's outputs: `$out:<name>`.
    pub const SUBGRAPH_OUTPUTS: &'static str = "$out";

    /// `[a-z][a-z0-9_]{1,31}`.
    pub fn is_valid(s: &str) -> bool {
        is_ident(s, 2, MAX_ID_LEN)
    }
    /// True for `$out`, the subgraph output pseudo-node.
    pub fn is_subgraph_outputs(&self) -> bool {
        self.as_str() == Self::SUBGRAPH_OUTPUTS
    }
    /// True for `$in`, the subgraph input pseudo-node.
    pub fn is_subgraph_inputs(&self) -> bool {
        self.as_str() == Self::SUBGRAPH_INPUTS
    }
}

impl PortName {
    /// `[a-z][a-z0-9_]*`, or a variadic instance `name.N`.
    pub fn is_valid(s: &str) -> bool {
        let (base, idx) = match s.split_once('.') {
            Some((b, i)) => (b, Some(i)),
            None => (s, None),
        };
        is_ident(base, 1, usize::MAX)
            && idx.is_none_or(|i| !i.is_empty() && i.bytes().all(|b| b.is_ascii_digit()))
    }
    /// The spec port name: `values` for `values.2`.
    pub fn base(&self) -> &str {
        self.as_str()
            .split_once('.')
            .map_or(self.as_str(), |(b, _)| b)
    }
    /// This name (an input or a part of a list input) on the port `base`: `parts.2` for `values.2` and `parts`.
    pub fn with_base(&self, base: &PortName) -> Self {
        match self.as_str().split_once('.') {
            Some((_, i)) => Self::new(format!("{base}.{i}")),
            None => base.clone(),
        }
    }
    /// `2` for `values.2`.
    pub fn variadic_index(&self) -> Option<u32> {
        self.as_str()
            .split_once('.')
            .and_then(|(_, i)| i.parse().ok())
    }
}

/// A prefixed layout or subgraph id (`r_`, `f_`, `sg_`) that also satisfies the node id rule.
pub fn is_prefixed_id(s: &str, prefix: &str) -> bool {
    s.starts_with(prefix) && s.len() > prefix.len() && is_ident(s, 2, MAX_ID_LEN)
}
string_id!(
    /// Plugin name, the prefix of node type ids: `graft.core`, `graft.std`.
    PluginName
);
string_id!(
    /// A design-token name stored in layout data (frame and node colours): `label3`.
    TokenName
);

/// Node version `major.minor`. Minor bumps only add optional ports or widen types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeVersion {
    pub major: u16,
    pub minor: u16,
}

impl fmt::Display for NodeVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

impl FromStr for NodeVersion {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let (a, b) = s
            .split_once('.')
            .ok_or_else(|| format!("bad version {s:?}"))?;
        Ok(Self {
            major: a.parse().map_err(|_| format!("bad version {s:?}"))?,
            minor: b.parse().map_err(|_| format!("bad version {s:?}"))?,
        })
    }
}
string_serde!(NodeVersion, "NodeVersion");

/// A node type reference as written in documents:
/// `<plugin>@<major>.<minor>/<Name>` or `@sub/<subgraph id>` for a local subgraph call.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NodeTypeRef {
    Plugin {
        plugin: PluginName,
        version: NodeVersion,
        name: String,
    },
    Subgraph(SubgraphId),
}

impl fmt::Display for NodeTypeRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plugin {
                plugin,
                version,
                name,
            } => write!(f, "{plugin}@{version}/{name}"),
            Self::Subgraph(id) => write!(f, "@sub/{id}"),
        }
    }
}

impl FromStr for NodeTypeRef {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        if let Some(id) = s.strip_prefix("@sub/") {
            return Ok(Self::Subgraph(SubgraphId::new(id)));
        }
        let (head, name) = s
            .split_once('/')
            .ok_or_else(|| format!("bad node type {s:?}"))?;
        let (plugin, version) = head
            .split_once('@')
            .ok_or_else(|| format!("bad node type {s:?}"))?;
        Ok(Self::Plugin {
            plugin: PluginName::new(plugin),
            version: version.parse()?,
            name: name.to_owned(),
        })
    }
}
string_serde!(NodeTypeRef, "NodeTypeRef");

/// `node:port` reference to an output port (text form in documents: `"n_ckpt:model"`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OutPortRef {
    pub node: NodeId,
    pub port: PortName,
}

/// `node:port` reference to an input port. A link is identified by its destination.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct InPortRef {
    pub node: NodeId,
    pub port: PortName,
}

macro_rules! port_ref_text {
    ($t:ty, $n:literal) => {
        impl fmt::Display for $t {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}:{}", self.node, self.port)
            }
        }
        impl FromStr for $t {
            type Err = String;
            fn from_str(s: &str) -> Result<Self, String> {
                let (n, p) = s
                    .split_once(':')
                    .ok_or_else(|| format!("expected node:port, got {s:?}"))?;
                Ok(Self {
                    node: NodeId::new(n),
                    port: PortName::new(p),
                })
            }
        }
        string_serde!($t, $n);
    };
}
port_ref_text!(OutPortRef, "OutPortRef");
port_ref_text!(InPortRef, "InPortRef");
