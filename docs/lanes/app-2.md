# App lane notes, part 2

Continues [app.md](app.md).

## Needed-only validation and calm missing inputs (item 24), frame menu (25), Subgraph wording (26), rename in place (27, 27a, 27b), active tab colour (28)

Built:

- Item 24: the compiler prunes nodes that feed no output or side-effect node before it reports anything (`prune::report_needed`): a lone or dangling node is not run, not validated and raises nothing. A missing required input shows only a calm ring on the socket (`IssueKind::Missing`, no band, no "Show in log"), explained in the socket and node hover cards. Run on a needed node with a missing input does not start: one clickable status-bar line ("Sampler: Latent is not connected") pans to the node and pulses the socket (`canvas/blocked.rs`), the detail goes to the Log. A runtime failure is compact: slim red title accent, settled outline, the "failed" tag; the message is in the hover card ("Failed: ...") and the Run row says "failed".
- Item 25: frames have the full context menu on the shared kit (Rename, Colour, Fit to Contents, Select Contents, Lock/Unlock, Convert to Subgraph, Remove Frame, Delete Frame and Contents), each one undoable document edit; `Frame.locked` is stored (schemas and graph-format.md updated); a locked frame refuses moves and resizes with a notice. Shortcut column: only real shortcuts, short names ("Del", "Esc"), never the label again.
- Item 26: every user-visible "Group" meaning a subgraph now says "Subgraph" (menus, palette category, history labels, notices, interface node titles, ops docs, edit-transaction schema). "Frame" stays.
- Item 27/27b: the rename field stands in for the title: same type role, size, weight, left edge and line box at the canvas zoom, inside the header and clear of the card border and corners, no fill or border of its own (only caret and selection), title not painted meanwhile (cards, compact cards, frames). Item 27a: double-click on a node, subgraph node or frame title renames; F2 renames the selection; double-click on a subgraph node's body still opens it; on empty canvas it opens the node search.
- Item 28: the theme bridge set the tab colours twice; the second block put the active tab on the window background. One block now: the active workflow tab is exactly the canvas colour (19,19,19 measured on both). The bottom dock's active tab takes the same colour.

Evidence ($GRAFT_EVIDENCE_DIR/RS24/, release dev_app, nested headless sway under the display lock, CPU only; all looked at): `rs24-01..03` lone node, calm ring and hover cards; `rs24-05` unused branch skipped, run done 2/2; `rs24-06a..d`, `rs24-07a..c` (with crops) refused Run, status line, pan and pulse; `rs24-08` Log detail; `rs24-09..11` runtime failure compact, hover card, node menu; `rs24-10-frame-menu-open`, `rs24-11a..c` frame colour and undo; `rs24-14` node menu labels and shortcuts; `rs25-00..11` frame rename in place, fit, lock (drag refused), remove, delete with contents, each with undo, convert to subgraph; `rs27a-01..04` double-click and F2; `rs27-z045-s1`, `rs27-z097-s1`, `rs27-z172-s1`, `rs27-z100-s15`, `rs27-z177-s15` before and during crops (node and frame) at zooms 0.45 to 1.77, scales 1.0 and 1.5; `rs28-active-tab-canvas` and crop.

Deviations and open items:

- The nested compositor has no keyboard, so the window is only active while a synthetic key is held: caret and selection were captured that way (gpui-kit paints them only in an active window).
- Frame title rename at far zoom: the frame title has a minimum size, so the field keeps that minimum too (as the title does).
- `cargo xtask check-tokens` still reports the three token multipliers from the media package; none added here.