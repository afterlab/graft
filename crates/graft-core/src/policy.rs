//! The headless half of the approval policy (`approvals.rs` has the normative list): what a
//! headless engine answers once the remembered approvals did not cover a request.

use crate::{ApprovalDecision, ApprovalGrant, ApprovalRequest};
use graft_graph::Origin;

/// The consent that came with one run request: its origin and the `--approve` grants.
#[derive(Clone, Debug)]
pub struct RunConsent {
    pub origin: Origin,
    pub grants: Vec<ApprovalGrant>,
}

/// Rules 3 and 4 of the policy: a grant counts only when both the run and the request are from the
/// user's own CLI invocation; everything else is denied with an explanation.
pub(crate) fn headless_decision(
    req: &ApprovalRequest,
    consent: Option<&RunConsent>,
) -> ApprovalDecision {
    let mut why = match (&req.kind, &req.origin) {
        // No setting answers these.
        (kind, _) if kind.tag().only_the_user() => format!(
            "{}: not approved. Only the user can allow it, each time, in the Graft app",
            req.summary
        ),
        // An agent's requests follow one row of the user's settings.
        (_, Origin::Mcp { .. }) => format!(
            "{}: not approved. Agent requests follow \"Agent actions\" in Preferences > Agents and Approvals (Allow approves them; Ask asks in the Graft app)",
            req.summary
        ),
        // Building environments has its own command, and running it is the consent.
        (crate::ApprovalKind::SyncEnvironment { .. }, _) => format!(
            "{}: not approved. Build it with `graft env sync` (one built on demand with `graft env sync <its plugin>`), or set it \
             up in the Graft app",
            req.summary.trim_end_matches('.')
        ),
        _ => format!(
            "{}: not approved. Approve it in the Graft app (\"remember\" keeps the answer)",
            req.summary
        ),
    };
    if let Some(c) = consent.filter(|c| c.grants.iter().any(|g| g.covers(&req.kind))) {
        let own = c.origin == Origin::Cli && req.origin == Origin::Cli;
        if own && !req.kind.tag().only_the_user() {
            return ApprovalDecision::Approved { remember: false };
        }
        why.push_str(&format!(
            ". The --approve grant was ignored: only the user's own command line can grant consent, not a request from {}",
            origin_name(&c.origin)
        ));
    } else if req.origin != Origin::Cli {
        why.push_str(&format!(
            ". A request from {} cannot grant itself consent",
            origin_name(&req.origin)
        ));
    }
    ApprovalDecision::Denied { reason: Some(why) }
}

fn origin_name(o: &Origin) -> String {
    match o {
        Origin::Mcp { client } if client == crate::ASSISTANT => client.clone(),
        Origin::Mcp { client } => format!("MCP client {client:?}"),
        Origin::Cli => "the CLI".into(),
        Origin::Ui => "the app".into(),
        other => format!("{other:?}").to_lowercase(),
    }
}
