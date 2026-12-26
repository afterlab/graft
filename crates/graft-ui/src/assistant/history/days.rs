//! The list of chats: the chats of this workflow first, then the others, each part by day in the user's time zone.
//! Pure.

use graft_assistant::chats::Head;
use jiff::tz::TimeZone;

/// An RFC 3339 instant in this zone, `YYYY-MM-DDTHH:MM`. None: not one.
pub fn local(at: &str, zone: &TimeZone) -> Option<String> {
    let at: jiff::Timestamp = at.parse().ok()?;
    let here = at.to_zoned_datetime(zone.clone());
    Some(here.strftime("%Y-%m-%dT%H:%M").to_string())
}

/// When a chat was last written, as the clock in this zone shows it ("14:05").
pub fn clock(at: &str, zone: &TimeZone) -> String {
    let here = local(at, zone).unwrap_or_default();
    here.get(11..16).unwrap_or_default().to_owned()
}

/// The days since 1970-01-01 of a date written `YYYY-MM-DD` (the start of an RFC 3339 time).
pub fn day_number(date: &str) -> Option<i64> {
    let mut parts = date.get(..10)?.split('-');
    let (y, m, d): (i64, i64, i64) = (
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
    );
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    // Days from civil, after Howard Hinnant.
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

const WEEKDAYS: [&str; 7] = [
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
];
const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

/// "Today", "Yesterday", the weekday for the rest of the week, else "12 Dec" (with the year when it is not this one).
pub fn day_label(date: &str, today: &str) -> String {
    let (Some(then), Some(now)) = (day_number(date), day_number(today)) else {
        return "Earlier".to_owned();
    };
    match now - then {
        i64::MIN..=0 => "Today".to_owned(),
        1 => "Yesterday".to_owned(),
        2..=6 => WEEKDAYS[then.rem_euclid(7) as usize].to_owned(),
        _ => {
            let month = date[5..7].parse::<usize>().unwrap_or(1).clamp(1, 12);
            let day = date[8..10].trim_start_matches('0');
            match date[..4] == today[..4] {
                true => format!("{day} {}", MONTHS[month - 1]),
                false => format!("{day} {} {}", MONTHS[month - 1], &date[..4]),
            }
        }
    }
}

/// Chats of one day.
#[derive(Debug, PartialEq)]
pub struct Day {
    pub label: String,
    pub chats: Vec<Head>,
}

/// A part of the list: the chats of this workflow, or the others.
#[derive(Debug, PartialEq)]
pub struct Part {
    pub title: &'static str,
    pub days: Vec<Day>,
}

/// `heads` come newest first, those of `graph` before the rest ([`graft_assistant::chats::Chats::list`]); `today` is
/// an instant (RFC 3339), and days are those of `zone`. A chat with nothing said in it is not listed, but `keep`:
/// the one on screen.
pub fn parts(
    heads: Vec<Head>,
    graph: &str,
    today: &str,
    keep: Option<&str>,
    zone: &TimeZone,
) -> Vec<Part> {
    let here = |at: &str| local(at, zone).unwrap_or_else(|| at.to_owned());
    let today = here(today);
    let listed = |h: &Head| !h.title.is_empty() || Some(h.id.as_str()) == keep;
    let mut out: Vec<Part> = Vec::new();
    for head in heads.into_iter().filter(listed) {
        let title = match head.graph == graph {
            true => "This workflow",
            false => "Other workflows",
        };
        if out.last().is_none_or(|p| p.title != title) {
            out.push(Part {
                title,
                days: Vec::new(),
            });
        }
        let label = day_label(&here(&head.updated), &today);
        let part = out.last_mut().expect("just added");
        match part.days.last_mut() {
            Some(day) if day.label == label => day.chats.push(head),
            _ => part.days.push(Day {
                label,
                chats: vec![head],
            }),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(id: &str, graph: &str, title: &str, updated: &str) -> Head {
        Head {
            version: 1,
            id: id.into(),
            graph: graph.into(),
            workflow: "Workflow".into(),
            path: None,
            title: title.into(),
            created: updated.into(),
            updated: updated.into(),
        }
    }

    #[test]
    fn days_are_counted_from_the_calendar() {
        assert_eq!(day_number("1970-01-01"), Some(0));
        assert_eq!(day_number("2000-03-01"), Some(11_017));
        assert_eq!(day_number("2026-12-21T10:00:00Z"), Some(20_808));
        assert_eq!(day_number("not a date"), None);
    }

    #[test]
    fn a_day_is_said_the_way_a_person_would() {
        let today = "2026-12-21T09:00:00Z";
        assert_eq!(day_label("2026-12-21T01:00:00Z", today), "Today");
        assert_eq!(day_label("2026-12-20T23:59:00Z", today), "Yesterday");
        // 2026-12-18 was a Friday.
        assert_eq!(day_label("2026-12-18T12:00:00Z", today), "Friday");
        assert_eq!(day_label("2026-12-02T12:00:00Z", today), "2 Dec");
        assert_eq!(day_label("2025-11-30T12:00:00Z", today), "30 Nov 2025");
        assert_eq!(day_label("", today), "Earlier");
    }

    #[test]
    fn this_workflow_comes_first_and_each_part_goes_by_day() {
        let today = "2026-12-21T09:00:00Z";
        let heads = vec![
            head("a", "g1", "Make it wider", "2026-12-21T08:00:00Z"),
            head("b", "g1", "Fix the error", "2026-12-21T07:00:00Z"),
            head("c", "g1", "Older talk", "2026-12-20T07:00:00Z"),
            head("d", "g2", "Upscale", "2026-12-21T06:00:00Z"),
            head("e", "g2", "", "2026-12-21T05:00:00Z"),
        ];
        let parts = parts(heads, "g1", today, None, &TimeZone::UTC);
        let shape: Vec<(&str, Vec<(&str, usize)>)> = parts
            .iter()
            .map(|p| {
                let days = p.days.iter().map(|d| (d.label.as_str(), d.chats.len()));
                (p.title, days.collect())
            })
            .collect();
        assert_eq!(
            shape,
            [
                ("This workflow", vec![("Today", 2), ("Yesterday", 1)]),
                ("Other workflows", vec![("Today", 1)]),
            ],
            "the empty chat is not listed"
        );
    }

    #[test]
    fn days_and_times_are_those_of_the_users_zone() {
        let east = TimeZone::fixed(jiff::tz::offset(7));
        assert_eq!(
            local("2026-12-20T23:30:00Z", &east).as_deref(),
            Some("2026-12-21T06:30")
        );
        assert_eq!(clock("2026-12-20T23:30:00Z", &east), "06:30");
        assert_eq!(clock("not a time", &east), "");
        let today = "2026-12-21T09:00:00Z";
        let heads = vec![head("a", "g1", "Late", "2026-12-20T23:30:00Z")];
        let label = |zone: &TimeZone| {
            parts(heads.clone(), "g1", today, None, zone)[0].days[0]
                .label
                .clone()
        };
        assert_eq!(label(&TimeZone::UTC), "Yesterday");
        assert_eq!(label(&east), "Today");
    }

    #[test]
    fn the_new_chat_on_screen_is_listed_before_anything_is_said_in_it() {
        let today = "2026-12-21T09:00:00Z";
        let heads = vec![
            head("new", "g1", "", "2026-12-21T08:30:00Z"),
            head("a", "g1", "Make it wider", "2026-12-21T08:00:00Z"),
            head("e", "g2", "", "2026-12-21T05:00:00Z"),
        ];
        let parts = parts(heads, "g1", today, Some("new"), &TimeZone::UTC);
        let ids: Vec<Vec<&str>> = parts
            .iter()
            .map(|p| {
                p.days
                    .iter()
                    .flat_map(|d| d.chats.iter().map(|h| h.id.as_str()))
                    .collect()
            })
            .collect();
        assert_eq!(ids, [vec!["new", "a"]]);
    }
}
