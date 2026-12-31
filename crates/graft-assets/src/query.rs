//! Finding assets: search, sort and counts, over what is in memory.

use graft_types::{
    Asset, AssetCounts, AssetList, AssetQuery, AssetSort, AssetSummary, asset_names::name_key,
};

/// An asset with the words a search looks through.
#[derive(Clone, Debug)]
pub(crate) struct Entry {
    pub asset: Asset,
    /// When it was deleted.
    pub deleted: Option<String>,
    name: String,
    /// Tags, labels and what prompts call it.
    words: String,
    description: String,
}

impl Entry {
    pub fn new(asset: Asset, deleted: Option<String>) -> Self {
        let v = asset.now().cloned().unwrap_or_default();
        let labels = v.files.iter().map(|f| f.label.as_str());
        let tags = asset.tags.iter().map(String::as_str);
        let words: Vec<&str> = tags.chain(labels).chain([v.called.as_str()]).collect();
        Self {
            name: name_key(&asset.name),
            words: name_key(&words.join("\n")),
            description: name_key(&v.description),
            asset,
            deleted,
        }
    }

    /// The name as names are compared.
    pub fn key(&self) -> &str {
        &self.name
    }

    /// How well it fits, 0 the best; None: a word is nowhere.
    fn rank(&self, words: &[String]) -> Option<u32> {
        words.iter().try_fold(0, |sum, w| {
            let rank = if self.name == *w {
                0
            } else if self.name.starts_with(w) {
                1
            } else if self.name.contains(w) {
                2
            } else if self.words.contains(w) {
                3
            } else if self.description.contains(w) {
                4
            } else {
                return None;
            };
            Some(sum + rank)
        })
    }
}

/// The matching assets of `all` (those deleted, or those that are not, as the query asks). `bytes` is not counted here.
pub(crate) fn list<'a>(all: impl Iterator<Item = &'a Entry>, q: &AssetQuery) -> AssetList {
    let words: Vec<String> = q
        .text
        .split_whitespace()
        .map(|w| name_key(w.trim_start_matches('@')))
        .filter(|w| !w.is_empty())
        .collect();
    let tag = q.tag.as_deref().map(name_key);
    let mut counts = AssetCounts::default();
    let mut found: Vec<(u32, &Entry)> = Vec::new();
    for e in all {
        let a = &e.asset;
        if e.deleted.is_some() {
            counts.deleted += 1;
        } else {
            counts.all += 1;
            *counts.kinds.entry(a.kind).or_default() += 1;
            for t in &a.tags {
                match counts.tags.get_mut(t) {
                    Some(n) => *n += 1,
                    None => drop(counts.tags.insert(t.clone(), 1)),
                }
            }
        }
        let fits = e.deleted.is_some() == q.deleted
            && q.kind.is_none_or(|k| k == a.kind)
            && tag
                .as_ref()
                .is_none_or(|t| a.tags.iter().any(|x| name_key(x) == *t))
            && q.holds
                .is_none_or(|k| a.now().is_some_and(|v| v.files.iter().any(|f| f.kind == k)));
        if fits && let Some(rank) = e.rank(&words) {
            found.push((rank, e));
        }
    }
    let used = |e: &'a Entry| e.asset.used.as_deref().unwrap_or(&e.asset.made);
    found.sort_by(|(rx, x), (ry, y)| {
        let by_name = || (&x.name, &x.asset.id).cmp(&(&y.name, &y.asset.id));
        let first = match q.sort {
            _ if q.deleted => y.deleted.cmp(&x.deleted),
            AssetSort::Used => rx.cmp(ry).then_with(|| used(y).cmp(used(x))),
            AssetSort::Name => std::cmp::Ordering::Equal,
            AssetSort::Made => y.asset.made.cmp(&x.asset.made),
        };
        first.then_with(by_name)
    });
    let total = found.len();
    let page = found
        .into_iter()
        .skip(q.offset)
        .take(q.limit.unwrap_or(usize::MAX));
    let assets = page.map(|(_, e)| AssetSummary {
        deleted: e.deleted.clone(),
        ..AssetSummary::from(&e.asset)
    });
    AssetList {
        assets: assets.collect(),
        total,
        counts,
        damaged: Vec::new(),
    }
}
