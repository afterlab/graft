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
    /// Type variable name in a node spec (`A`, `T`).
    VarName
);
string_id!(
    /// Plugin name, the prefix of node type ids: `leaxer.core`, `leaxer.std`.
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
        let (a, b) = s.split_once('.').ok_or_else(|| format!("bad version {s:?}"))?;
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
    Plugin { plugin: PluginName, version: NodeVersion, name: String },
    Subgraph(SubgraphId),
}

impl fmt::Display for NodeTypeRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plugin { plugin, version, name } => write!(f, "{plugin}@{version}/{name}"),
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
        let (head, name) = s.split_once('/').ok_or_else(|| format!("bad node type {s:?}"))?;
        let (plugin, version) = head.split_once('@').ok_or_else(|| format!("bad node type {s:?}"))?;
        Ok(Self::Plugin { plugin: PluginName::new(plugin), version: version.parse()?, name: name.to_owned() })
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
                let (n, p) = s.split_once(':').ok_or_else(|| format!("expected node:port, got {s:?}"))?;
                Ok(Self { node: NodeId::new(n), port: PortName::new(p) })
            }
        }
        string_serde!($t, $n);
    };
}
port_ref_text!(OutPortRef, "OutPortRef");
port_ref_text!(InPortRef, "InPortRef");
