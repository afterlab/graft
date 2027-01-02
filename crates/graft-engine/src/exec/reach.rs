//! What a run of a workflow that came from elsewhere may read, judged once more when a node gets its inputs: a path can be
//! a text that only the run makes.

use super::{Fail, JobCtx};
use crate::value::{Val, Value};
use graft_compile::PlanNode;
use graft_protocol::ValueRepr;
use graft_types::{
    ConstValue, FileRef, PortName, Reach, folder,
    reach::{NAMES_OUTSIDE, OUTSIDE, font_path, names_font, reads_path},
};
use std::{collections::BTreeMap, path::Path};

/// Refuses a file or folder the workflow may not read, before anything looks at it. A relative folder is named in full
/// from the workflow's folder on, so that no node looks for it anywhere else.
pub(super) fn judge(
    job: &JobCtx,
    n: &PlanNode,
    path: &str,
    inputs: &mut BTreeMap<PortName, Value>,
) -> Result<(), Fail> {
    let Some(reach) = job.reads.as_deref() else {
        return Ok(());
    };
    for (port, v) in inputs {
        let fail = |what: &str, why: &str| {
            Fail::error(path, "file.missing", format!("{port}: {what} {why}"))
        };
        let refused = |what: &str| fail(what, OUTSIDE);
        // What Graft writes for the run itself: previews, downloads, what a node before it saved.
        let made = |p: &Path| {
            let parts = p.components();
            let plain = !parts
                .into_iter()
                .any(|c| c == std::path::Component::ParentDir);
            plain && (p.starts_with(&job.rt.config.temp_dir) || p.starts_with(job.outputs_root()))
        };
        let whole = |f: &FileRef| f.resolve_in(job.input_dir.as_deref().unwrap_or(Path::new("")));
        let outside = first_file(v, &|f| !made(&whole(f)) && !reach.holds(&whole(f)));
        if let Some(file) = outside {
            return Err(refused(&file));
        }
        // One that was fetched or made in the run names files too.
        let all = [job.rt.config.temp_dir.clone(), job.outputs_root().into()];
        let all = reach.clone().with(all);
        if let Some(file) = first_file(v, &|f| !all.named_outside(&whole(f)).is_empty()) {
            return Err(fail(&file, NAMES_OUTSIDE));
        }
        if reads_path(&n.spec, port) || names_font(&n.spec, port) {
            named(reach, job, n, port, v).map_err(|text| refused(&text))?;
        }
    }
    Ok(())
}

/// The first file constant that `is` is true of.
fn first_file(v: &Value, is: &dyn Fn(&FileRef) -> bool) -> Option<String> {
    fn constant(c: &ConstValue, is: &dyn Fn(&FileRef) -> bool) -> Option<String> {
        match c {
            ConstValue::File(f) => is(f).then(|| f.path.clone()),
            ConstValue::List(items) => items.iter().find_map(|c| constant(c, is)),
            _ => None,
        }
    }
    match &v.v {
        Val::Const(c) => constant(c, is),
        Val::List(items) => items.iter().find_map(|v| first_file(v, is)),
        _ => None,
    }
}

/// Judges the text of an input that names a folder or a font; the error is what it says.
fn named(
    reach: &Reach,
    job: &JobCtx,
    n: &PlanNode,
    port: &PortName,
    v: &mut Value,
) -> Result<(), String> {
    let text = match &v.v {
        Val::List(items) if items.is_empty() => return Ok(()),
        Val::Const(ConstValue::Null) => return Ok(()),
        Val::Const(ConstValue::String(s)) => s.clone(),
        Val::Worker { desc, .. } => match &desc.repr {
            ValueRepr::Inline { value } if value.is_null() => return Ok(()),
            ValueRepr::Inline { value } => value.as_str().ok_or("a value")?.to_owned(),
            _ => return Err("a value".into()),
        },
        _ => return Err("a value".into()),
    };
    let dir = job.input_dir.as_deref();
    if reach.refuses(&n.spec, port, &text, dir) {
        return Err(text.trim().to_owned());
    }
    let whole = reads_path(&n.spec, port) || font_path(&text);
    if let (true, Some(dir), Some(path)) = (whole, dir, folder::typed(&text)) {
        let full = dir.join(path).to_string_lossy().into_owned();
        v.v = Val::Const(ConstValue::String(full));
    }
    Ok(())
}
