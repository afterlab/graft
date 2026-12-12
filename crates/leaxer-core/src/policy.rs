//! The headless half of the approval policy (`approvals.rs` has the normative list): what a
//! headless engine answers once the remembered approvals did not cover a request.

use crate::{ApprovalDecision, ApprovalGrant, ApprovalRequest};
use leaxer_graph::Origin;

/// The consent that came with one run request: its origin and the `--approve` grants.
#[derive(Clone, Debug)]
pub struct RunConsent {
    pub origin: Origin,
    pub grants: Vec<ApprovalGrant>,
}

/// Rules 3 and 4 of the policy: a grant counts only when both the run and the request are from the
/// user's own CLI invocation; everything else is denied with an explanation.
pub fn headless_decision(req: &ApprovalRequest, consent: Option<&RunConsent>) -> ApprovalDecision {
    let tag = req.kind.tag();
    let mut why = format!(
        "{}: not approved. Approve it once in the Leaxer app with \"remember\", or pass --approve {tag} to leaxer run",
        req.summary
    );
    if let Some(c) = consent.filter(|c| c.grants.iter().any(|g| g.covers(&req.kind))) {
        if c.origin == Origin::Cli && req.origin == Origin::Cli {
            return ApprovalDecision::Approved { remember: false };
        }
        why.push_str(&format!(
            ". The --approve grant was ignored: only the user's own command line can grant consent, not a request from {}",
            origin_name(&c.origin)
        ));
    } else if req.origin != Origin::Cli {
        why.push_str(&format!(". A request from {} cannot grant itself consent", origin_name(&req.origin)));
    }
    ApprovalDecision::Denied { reason: Some(why) }
}

fn origin_name(o: &Origin) -> String {
    match o {
        Origin::Mcp { client } => format!("MCP client {client:?}"),
        Origin::Cli => "the CLI".into(),
        Origin::Ui => "the app".into(),
        other => format!("{other:?}").to_lowercase(),
    }
}
