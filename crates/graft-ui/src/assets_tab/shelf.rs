//! Where one is in the Assets tab, what is asked of the library there, and which cards are ticked. Nothing here draws.

use gpui_kit::SharedString;
use graft_types::{AssetId, AssetKind, AssetQuery, AssetSort};
use std::collections::BTreeSet;

/// A place of the tab.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Place {
    All,
    Kind(AssetKind),
    Tag(String),
    Deleted,
    /// The page of an asset, or of one of its earlier versions.
    Asset(AssetId, Option<u32>),
}

impl Place {
    pub fn is_page(&self) -> bool {
        matches!(self, Self::Asset(..))
    }

    /// Its id in the list at the left; none for a page.
    pub fn id(&self) -> Option<SharedString> {
        Some(match self {
            Self::All => "all".into(),
            Self::Kind(k) => k.as_str().into(),
            Self::Tag(tag) => format!("tag:{tag}").into(),
            Self::Deleted => "deleted".into(),
            Self::Asset(..) => return None,
        })
    }

    pub fn of(id: &str) -> Option<Self> {
        Some(match id {
            "all" => Self::All,
            "deleted" => Self::Deleted,
            id => match id.strip_prefix("tag:") {
                Some(tag) => Self::Tag(tag.to_owned()),
                None => Self::Kind(id.parse().ok()?),
            },
        })
    }

    /// What the library is asked for here.
    pub fn query(&self, words: &str, sort: AssetSort) -> AssetQuery {
        AssetQuery {
            text: words.trim().to_owned(),
            kind: match self {
                Self::Kind(k) => Some(*k),
                _ => None,
            },
            tag: match self {
                Self::Tag(tag) => Some(tag.clone()),
                _ => None,
            },
            deleted: *self == Self::Deleted,
            sort,
            ..AssetQuery::default()
        }
    }
}

/// Where the tab was, for the next session: how it is sorted, the list, and the asset whose page is open over it. A search
/// is gone with its session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kept {
    pub sort: AssetSort,
    pub list: Place,
    pub page: Option<(AssetId, Option<u32>)>,
}

impl Kept {
    /// "name as_1@2 tag:rain film": the sorting, the page or "-", the list.
    pub fn saved(&self) -> String {
        let sort = match self.sort {
            AssetSort::Used => "used",
            AssetSort::Name => "name",
            AssetSort::Made => "made",
        };
        let page = match &self.page {
            Some((id, Some(version))) => format!("{id}@{version}"),
            Some((id, None)) => id.to_string(),
            None => "-".to_owned(),
        };
        format!("{sort} {page} {}", self.list.id().unwrap_or("all".into()))
    }

    pub fn parse(text: &str) -> Option<Self> {
        let mut parts = text.splitn(3, ' ');
        let sort = match parts.next()? {
            "used" => AssetSort::Used,
            "name" => AssetSort::Name,
            "made" => AssetSort::Made,
            _ => return None,
        };
        let (id, version) = match parts.next()? {
            page if page.contains('@') => {
                let (id, version) = page.split_once('@')?;
                (id, Some(version.parse().ok()?))
            }
            page => (page, None),
        };
        Some(Self {
            sort,
            page: AssetId::is_valid(id).then(|| (AssetId::new(id), version)),
            list: Place::of(parts.next()?).unwrap_or(Place::All),
        })
    }
}

/// How the grid is sorted, in the order of its list.
pub const SORTS: [(AssetSort, &str); 3] = [
    (AssetSort::Used, "Last used"),
    (AssetSort::Name, "Name"),
    (AssetSort::Made, "Newest"),
];

/// The ticked cards.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ticks {
    on: BTreeSet<AssetId>,
    /// Where a range begins.
    from: Option<AssetId>,
}

impl Ticks {
    pub fn is_empty(&self) -> bool {
        self.on.is_empty()
    }

    pub fn len(&self) -> usize {
        self.on.len()
    }

    pub fn has(&self, id: &AssetId) -> bool {
        self.on.contains(id)
    }

    pub fn flip(&mut self, id: &AssetId) {
        if !self.on.remove(id) {
            self.on.insert(id.clone());
        }
        self.from = Some(id.clone());
    }

    /// Everything between the card ticked last and this one, in the order of the grid.
    pub fn until(&mut self, id: &AssetId, all: &[AssetId]) {
        let at = |id: &AssetId| all.iter().position(|a| a == id);
        let from = self.from.as_ref().and_then(at);
        let (Some(from), Some(to)) = (from, at(id)) else {
            return self.flip(id);
        };
        self.on
            .extend(all[from.min(to)..=from.max(to)].iter().cloned());
    }

    pub fn all(&mut self, all: &[AssetId]) {
        self.on = all.iter().cloned().collect();
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// What is not on the page any more is not ticked: nothing is deleted that nobody sees.
    pub fn keep(&mut self, there: &[AssetId]) {
        self.on.retain(|id| there.contains(id));
        self.from = self.from.take().filter(|id| there.contains(id));
    }

    /// In the order of the grid.
    pub fn ids(&self, all: &[AssetId]) -> Vec<AssetId> {
        all.iter().filter(|id| self.has(id)).cloned().collect()
    }

    /// What a command on the card `id` is about: all ticked ones when it is one of them, else it alone.
    pub fn about(&self, id: &AssetId, all: &[AssetId]) -> Vec<AssetId> {
        match self.has(id) {
            true => self.ids(all),
            false => vec![id.clone()],
        }
    }
}

/// The card a typed letter leads to: the next one after `at` whose name begins so.
pub fn jump(names: &[&str], at: Option<usize>, typed: &str) -> Option<usize> {
    let typed = typed.to_lowercase();
    let starts = |i: &usize| names[*i].to_lowercase().starts_with(&typed);
    let from = at.map_or(0, |at| at + 1);
    (from..names.len())
        .chain(0..from.min(names.len()))
        .find(starts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(names: &str) -> Vec<AssetId> {
        names.split(' ').map(AssetId::new).collect()
    }

    #[test]
    fn a_place_is_found_again_by_its_id() {
        let all = [
            Place::All,
            Place::Deleted,
            Place::Kind(AssetKind::Sound),
            Place::Tag("rain film".into()),
            Place::Tag("deleted".into()),
        ];
        for place in all {
            assert_eq!(Place::of(&place.id().unwrap()), Some(place));
        }
        assert_eq!(Place::Asset("as_1".into(), None).id(), None);
        assert_eq!(Place::of("nothing"), None);
        let q = Place::Tag("voices".into()).query(" tin ", AssetSort::Name);
        assert_eq!(
            (&*q.text, q.tag.as_deref(), q.deleted),
            ("tin", Some("voices"), false)
        );
        assert!(Place::Deleted.query("", AssetSort::Used).deleted);
    }

    #[test]
    fn where_the_tab_was_reads_back_as_itself() {
        let id = AssetId::new(format!("as_{}", "0f".repeat(16)));
        let pages = [None, Some((id.clone(), None)), Some((id, Some(3)))];
        let lists = [
            Place::All,
            Place::Deleted,
            Place::Kind(AssetKind::Sound),
            Place::Tag("rain @ film".into()),
        ];
        for (sort, _) in SORTS {
            for page in &pages {
                for list in &lists {
                    let kept = Kept {
                        sort,
                        list: list.clone(),
                        page: page.clone(),
                    };
                    assert_eq!(Kept::parse(&kept.saved()), Some(kept));
                }
            }
        }
        for other in ["", "used", "color - all", "used as_1"] {
            assert_eq!(Kept::parse(other), None, "{other}");
        }
        let newer = Kept::parse("name ../x a_newer_type").unwrap();
        assert_eq!((newer.page, newer.list), (None, Place::All));
    }

    #[test]
    fn cards_are_ticked_one_by_one_and_in_a_row() {
        let all = ids("a b c d e");
        let mut t = Ticks::default();
        t.flip(&all[1]);
        t.until(&all[3], &all);
        assert_eq!(t.ids(&all), ids("b c d"));
        t.flip(&all[2]);
        assert_eq!(t.ids(&all), ids("b d"));
        assert_eq!(t.about(&all[1], &all), ids("b d"));
        assert_eq!(
            t.about(&all[4], &all),
            ids("e"),
            "one that is not ticked stands alone"
        );
        t.keep(&ids("a b"));
        assert_eq!(t.ids(&all), ids("b"), "a card that is gone is not ticked");
        t.all(&all);
        assert_eq!(t.len(), 5);
        t.clear();
        assert!(t.is_empty());
        t.until(&all[2], &all);
        assert_eq!(t.ids(&all), ids("c"));
    }

    #[test]
    fn a_letter_goes_to_the_next_name() {
        let names = ["mira", "Mole", "tom", "mug"];
        assert_eq!(jump(&names, Some(0), "m"), Some(1));
        assert_eq!(jump(&names, Some(1), "m"), Some(3));
        assert_eq!(jump(&names, Some(3), "m"), Some(0));
        assert_eq!(jump(&names, None, "to"), Some(2));
        assert_eq!(jump(&names, Some(0), "x"), None);
        assert_eq!(jump(&[], None, "x"), None);
    }
}
