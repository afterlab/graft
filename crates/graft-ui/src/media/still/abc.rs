//! ABC scores (`text/vnd.abc`, `.abc` files): a parser for the dialect music models write (two
//! monophonic voices such as `V: Vocal` and `V: Ins`, quoted chord symbols, `% verse` section comments,
//! `L:`, `M:`, `Q:`, `K:`, `Z` multi-bar rests, ties) and the plain ABC around it, a structure check
//! (bar lengths against the meter, equal bar counts across voices, ties), a lead-sheet layout (staff,
//! clef, key, meter, notes, rests, bar lines, chord symbols, section labels) painted natively, a sine
//! audition, and the viewer for ABC files: a click on a note marks its text in the source and a click on
//! the source marks its note. The `abc_score` input widget (`canvas/controls/abc.rs`) draws the same
//! sheet over the editable text.

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    ops::Range,
    path::PathBuf,
    rc::Rc,
    sync::Arc,
};

use gpui_kit::*;
use graft_tokens as tk;

pub use self::score::parse;
use self::score::{Ink, Op, S, Score, Sheet};
use crate::icons::{Icon, icon_rem};
use crate::media::audio::{AudioOutput, Pcm};
use crate::media::kind::MediaSource;
use crate::media::widgets::{button, label};
use crate::theme::{self, StyledExt};

/// The pure part: parse, validate, lay out and synthesise (no UI types, so it reads on its own).
pub mod score {
    use std::ops::Range;

    /// Ticks per whole note: 2^9 · 3 · 5, so 1/128 notes, triplets and quintuplets stay whole.
    pub const WHOLE: i64 = 7680;
    const QUARTER: i64 = WHOLE / 4;
    /// The longest audition (seconds), as long as the audio player decodes.
    const MAX_AUDITION_S: f64 = 600.0;
    pub const AUDITION_RATE: u32 = 22_050;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Clef {
        Treble,
        Bass,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Pitch {
        /// 0 = C … 6 = B.
        pub step: u8,
        /// Scientific octave: 'C' is C4 (middle C), 'c' is C5.
        pub octave: i8,
        /// Sounding alteration in semitones (key, bar accidentals and the written one).
        pub alter: i8,
        /// The accidental written on this note, if any.
        pub shown: Option<i8>,
    }

    impl Pitch {
        pub fn midi(&self) -> i32 {
            const SEMI: [i32; 7] = [0, 2, 4, 5, 7, 9, 11];
            12 * (i32::from(self.octave) + 1) + SEMI[usize::from(self.step)] + i32::from(self.alter)
        }
        /// Diatonic index (C4 = 28), for staff positions.
        pub fn diatonic(&self) -> i32 {
            i32::from(self.octave) * 7 + i32::from(self.step)
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub enum EventKind {
        /// One pitch, or several for a chord in brackets.
        Notes(Vec<Pitch>),
        Rest,
        /// A whole bar of rest (one bar of a `Z` multi-bar rest, or `z` filling the bar).
        BarRest,
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct Event {
        pub kind: EventKind,
        /// Sounding length in ticks.
        pub dur: i64,
        /// The written value before a tuplet scaled it (what the note is drawn as).
        pub written: i64,
        /// Start within the bar.
        pub at: i64,
        /// The note's text in the source (accidental, letter, octave marks, length).
        pub src: Range<usize>,
        /// Tied to the next note.
        pub tie: bool,
        /// A quoted chord symbol written before it.
        pub chord: Option<String>,
        /// Index in `Score::events`.
        pub id: u32,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
    pub enum BarLine {
        #[default]
        Single,
        Double,
        Final,
        RepeatEnd,
        RepeatStart,
    }

    #[derive(Clone, Debug, PartialEq, Default)]
    pub struct Bar {
        pub events: Vec<Event>,
        /// A `% section` comment that came before this bar.
        pub section: Option<String>,
        /// The bar's text in the source.
        pub src: Range<usize>,
        pub end: BarLine,
        pub start_line: BarLine,
        /// Meter (numerator, denominator); `None` for free meter.
        pub meter: Option<(u32, u32)>,
        /// Key signature in fifths (+ sharps, − flats).
        pub key: i8,
        /// Part of a `Z` multi-bar rest: (this bar's index in it, its length in bars).
        pub multi: Option<(u32, u32)>,
    }

    impl Bar {
        pub fn length(&self) -> i64 {
            self.meter
                .map_or(0, |(n, d)| WHOLE * i64::from(n) / i64::from(d.max(1)))
        }
        /// Where the last event ends.
        pub fn filled(&self) -> i64 {
            self.events.iter().map(|e| e.at + e.dur).max().unwrap_or(0)
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct Voice {
        pub id: String,
        pub name: String,
        pub clef: Clef,
        pub bars: Vec<Bar>,
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct Issue {
        pub error: bool,
        pub message: String,
        pub src: Range<usize>,
    }

    /// Where an event sits: voice, bar and index in the bar.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct EventRef {
        pub voice: usize,
        pub bar: usize,
        pub index: usize,
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct Score {
        pub title: String,
        pub meter: Option<(u32, u32)>,
        pub key_name: String,
        pub key: i8,
        /// Quarter notes per minute.
        pub tempo: f64,
        pub voices: Vec<Voice>,
        pub issues: Vec<Issue>,
        /// Every event in source order of creation, by `Event::id`.
        pub events: Vec<EventRef>,
    }

    impl Score {
        pub fn event(&self, id: u32) -> Option<&Event> {
            let r = self.events.get(id as usize)?;
            self.voices
                .get(r.voice)?
                .bars
                .get(r.bar)?
                .events
                .get(r.index)
        }
        pub fn bars(&self) -> usize {
            self.voices.iter().map(|v| v.bars.len()).max().unwrap_or(0)
        }
        /// The event whose source holds `offset` (a cursor in the text), if any.
        pub fn event_at_offset(&self, offset: usize) -> Option<u32> {
            self.events.iter().enumerate().find_map(|(i, r)| {
                let e = &self.voices[r.voice].bars[r.bar].events[r.index];
                (e.src.start <= offset && offset <= e.src.end && !e.src.is_empty())
                    .then_some(i as u32)
            })
        }
        pub fn errors(&self) -> usize {
            self.issues.iter().filter(|i| i.error).count()
        }
        /// "4/4 · G major · 96 bpm · 24 bars".
        pub fn summary(&self) -> String {
            let meter = self
                .meter
                .map_or_else(|| "free meter".to_owned(), |(n, d)| format!("{n}/{d}"));
            let bars = self.bars();
            format!(
                "{meter} \u{b7} {} \u{b7} {} bpm \u{b7} {bars} bar{}",
                self.key_name,
                self.tempo.round(),
                if bars == 1 { "" } else { "s" }
            )
        }
    }

    // ---------------------------------------------------------------- parsing

    fn gcd(a: i64, b: i64) -> i64 {
        if b == 0 {
            a.abs().max(1)
        } else {
            gcd(b, a % b)
        }
    }

    /// "3/8" → (3, 8).
    fn fraction(s: &str) -> Option<(i64, i64)> {
        let (a, b) = s.trim().split_once('/')?;
        let (a, b) = (a.trim().parse::<i64>().ok()?, b.trim().parse::<i64>().ok()?);
        (a > 0 && b > 0).then_some((a, b))
    }

    fn meter_of(s: &str) -> Result<Option<(u32, u32)>, ()> {
        let s = s.trim();
        match s {
            "C" => Ok(Some((4, 4))),
            "C|" => Ok(Some((2, 2))),
            "" | "none" => Ok(None),
            _ => {
                // "2+3/8" sums the numerators.
                let (n, d) = s.split_once('/').ok_or(())?;
                let n: u32 = n
                    .split('+')
                    .map(|p| p.trim().parse::<u32>().map_err(|_| ()))
                    .sum::<Result<u32, ()>>()?;
                let d: u32 = d.trim().parse().map_err(|_| ())?;
                if n == 0 || d == 0 {
                    Err(())
                } else {
                    Ok(Some((n, d)))
                }
            }
        }
    }

    /// Quarter notes per minute from `Q:` ("1/4=120", "3/8=60", "120", "\"Allegro\" 1/4=132").
    fn tempo_of(s: &str) -> Option<f64> {
        let s = s
            .split('"')
            .enumerate()
            .filter(|(i, _)| i % 2 == 0)
            .map(|(_, p)| p)
            .collect::<String>();
        let s = s.trim();
        if let Some((beat, bpm)) = s.split_once('=') {
            let bpm: f64 = bpm.split_whitespace().next()?.parse().ok()?;
            let beat = beat
                .split_whitespace()
                .filter_map(fraction)
                .map(|(a, b)| a as f64 / b as f64)
                .sum::<f64>();
            let beat = if beat > 0.0 { beat } else { 0.25 };
            return (bpm > 0.0).then_some(bpm * beat * 4.0);
        }
        s.split_whitespace()
            .next()?
            .parse::<f64>()
            .ok()
            .filter(|v| *v > 0.0)
    }

    /// Key in fifths and its display name; `None` when unreadable. A `clef=bass` word sets `clef`.
    fn key_of(s: &str) -> Option<(i8, String)> {
        let s = s.trim();
        let word = s.split_whitespace().next().unwrap_or("");
        if word.is_empty()
            || word.eq_ignore_ascii_case("none")
            || word.contains('=')
            || word == "bass"
            || word == "treble"
        {
            return Some((0, "C major".to_owned()));
        }
        if word == "HP" || word == "Hp" {
            return Some((2, "Highland pipes".to_owned()));
        }
        let mut chars = word.chars();
        let letter = chars.next()?.to_ascii_uppercase();
        let base: i8 = match letter {
            'C' => 0,
            'D' => 2,
            'E' => 4,
            'F' => -1,
            'G' => 1,
            'A' => 3,
            'B' => 5,
            _ => return None,
        };
        let rest: String = chars.collect();
        let (acc, mode) = match rest.chars().next() {
            Some('#') => (7, &rest[1..]),
            Some('b') => (-7, &rest[1..]),
            _ => (0, rest.as_str()),
        };
        let mode_word = mode.trim().to_ascii_lowercase();
        let mode_word = if mode_word.is_empty() {
            s.split_whitespace()
                .nth(1)
                .map(str::to_ascii_lowercase)
                .filter(|w| !w.contains('='))
                .unwrap_or_default()
        } else {
            mode_word
        };
        let (shift, name) = match mode_word.get(..3).unwrap_or(mode_word.as_str()) {
            "" | "maj" | "ion" => (0, "major"),
            "m" | "min" | "aeo" => (-3, "minor"),
            "mix" => (-1, "mixolydian"),
            "dor" => (-2, "dorian"),
            "phr" => (-4, "phrygian"),
            "lyd" => (1, "lydian"),
            "loc" => (-5, "locrian"),
            _ if mode_word.starts_with('m') => (-3, "minor"),
            _ => return None,
        };
        let fifths = base + acc + shift;
        if !(-7..=7).contains(&fifths) {
            return None;
        }
        let sign = match acc {
            7 => "\u{266f}",
            -7 => "\u{266d}",
            _ => "",
        };
        Some((fifths, format!("{letter}{sign} {name}")))
    }

    fn clef_in(s: &str) -> Option<Clef> {
        let s = s.to_ascii_lowercase();
        if s.contains("clef=bass")
            || s.split_whitespace()
                .any(|w| w == "bass" || w == "bass4" || w == "f")
        {
            Some(Clef::Bass)
        } else if s.contains("clef=treble") || s.split_whitespace().any(|w| w == "treble") {
            Some(Clef::Treble)
        } else {
            None
        }
    }

    /// The key signature's alteration of a step.
    fn key_alter(fifths: i8, step: u8) -> i8 {
        const SHARPS: [u8; 7] = [3, 0, 4, 1, 5, 2, 6];
        const FLATS: [u8; 7] = [6, 2, 5, 1, 4, 0, 3];
        let n = usize::from(fifths.unsigned_abs());
        if fifths > 0 && SHARPS[..n].contains(&step) {
            1
        } else if fifths < 0 && FLATS[..n].contains(&step) {
            -1
        } else {
            0
        }
    }

    /// The steps the key signature alters, in the order it is written.
    pub fn signature(fifths: i8) -> Vec<u8> {
        const SHARPS: [u8; 7] = [3, 0, 4, 1, 5, 2, 6];
        const FLATS: [u8; 7] = [6, 2, 5, 1, 4, 0, 3];
        let n = usize::from(fifths.unsigned_abs()).min(7);
        if fifths >= 0 {
            SHARPS[..n].to_vec()
        } else {
            FLATS[..n].to_vec()
        }
    }

    struct VoiceState {
        voice: usize,
        bar: Bar,
        bar_started: bool,
        at: i64,
        unit: i64,
        meter: Option<(u32, u32)>,
        key: i8,
        accidentals: Vec<((u8, i8), i8)>,
        chord: Option<String>,
        /// A `>` or `<` after the last note: the next note's factor (num, den).
        broken_next: Option<(i64, i64)>,
        /// Tuplet: notes left, factor (num, den), and the written factor's inverse.
        tuplet: Option<(u32, i64, i64)>,
        section: Option<String>,
        bar_count: usize,
    }

    struct Parser {
        score: Score,
        states: Vec<VoiceState>,
        cur: usize,
        default_unit: Option<i64>,
        default_meter: Option<(u32, u32)>,
        default_key: i8,
        saw_key: bool,
        /// A section comment met before any voice had a bar open.
        pending_section: Option<String>,
        /// Voices whose clef comes from their notes (no clef word).
        auto_clef: Vec<usize>,
    }

    /// Parse ABC text. Never fails: what it cannot read becomes an issue with its place in the text.
    pub fn parse(src: &str) -> Score {
        let mut p = Parser {
            score: Score {
                title: String::new(),
                meter: Some((4, 4)),
                key_name: "C major".into(),
                key: 0,
                tempo: 120.0,
                voices: Vec::new(),
                issues: Vec::new(),
                events: Vec::new(),
            },
            states: Vec::new(),
            cur: usize::MAX,
            default_unit: None,
            default_meter: Some((4, 4)),
            default_key: 0,
            saw_key: false,
            pending_section: None,
            auto_clef: Vec::new(),
        };
        let mut in_body = false;
        let mut offset = 0;
        for raw in src.split_inclusive('\n') {
            let start = offset;
            offset += raw.len();
            let line = raw.trim_end_matches(['\n', '\r']);
            let trimmed = line.trim_start();
            let lead = line.len() - trimmed.len();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(comment) = trimmed.strip_prefix('%') {
                if !comment.starts_with('%') {
                    p.section_comment(comment);
                }
                continue;
            }
            let b = trimmed.as_bytes();
            if b.len() >= 2
                && b[1] == b':'
                && b[0].is_ascii_alphabetic()
                && !(in_body && b[0] == b'|')
            {
                let field = b[0] as char;
                let value = trimmed[2..].split('%').next().unwrap_or("").trim();
                let range = start + lead..start + line.len();
                if field == 'K' {
                    in_body = true;
                }
                p.field(field, value, range, in_body);
                continue;
            }
            if !in_body {
                // Music before any K: field: read it anyway, as if the header ended.
                in_body = true;
                p.issue(
                    false,
                    "No K: field before the music; read as C major",
                    start + lead..start + line.len(),
                );
            }
            p.body_line(line, start);
        }
        p.finish()
    }

    impl Parser {
        fn issue(&mut self, error: bool, message: impl Into<String>, src: Range<usize>) {
            if self.score.issues.len() < 200 {
                self.score.issues.push(Issue {
                    error,
                    message: message.into(),
                    src,
                });
            }
        }

        fn section_comment(&mut self, text: &str) {
            let text = text.trim();
            if text.is_empty() || text.len() > 40 {
                return;
            }
            let label: String = text
                .chars()
                .filter(|c| !matches!(c, '[' | ']'))
                .collect::<String>()
                .trim()
                .to_owned();
            if label.is_empty() {
                return;
            }
            match self.states.get_mut(self.cur) {
                Some(st) => st.section = Some(label),
                None => self.pending_section = Some(label),
            }
        }

        fn unit(&self) -> i64 {
            self.default_unit.unwrap_or(match self.default_meter {
                Some((n, d)) if (n as f64 / d as f64) < 0.75 => WHOLE / 16,
                _ => WHOLE / 8,
            })
        }

        fn voice(&mut self, spec: &str) {
            let id = spec.split_whitespace().next().unwrap_or("1").to_owned();
            let name = spec
                .split("name=")
                .nth(1)
                .map(|n| {
                    n.trim_start_matches('"')
                        .split('"')
                        .next()
                        .unwrap_or("")
                        .trim()
                        .to_owned()
                })
                .filter(|n| !n.is_empty())
                .unwrap_or_else(|| id.clone());
            let clef = clef_in(spec);
            if let Some(i) = self.score.voices.iter().position(|v| v.id == id) {
                self.cur = i;
                if let Some(c) = clef {
                    self.score.voices[i].clef = c;
                }
                return;
            }
            let unit = self.unit();
            let (meter, key) = (self.default_meter, self.default_key);
            self.score.voices.push(Voice {
                id,
                name,
                clef: clef.unwrap_or(Clef::Treble),
                bars: Vec::new(),
            });
            // A voice without a clef word gets one from its notes once they are known.
            if clef.is_none() {
                self.auto_clef.push(self.score.voices.len() - 1);
            }
            let section = self.pending_section.take();
            self.states.push(VoiceState {
                voice: self.score.voices.len() - 1,
                bar: Bar::default(),
                bar_started: false,
                at: 0,
                unit,
                meter,
                key,
                accidentals: Vec::new(),
                chord: None,
                broken_next: None,
                tuplet: None,
                section,
                bar_count: 0,
            });
            self.cur = self.states.len() - 1;
        }

        fn ensure_voice(&mut self) {
            if self.cur == usize::MAX {
                self.voice("1");
            }
        }

        fn field(&mut self, field: char, value: &str, range: Range<usize>, in_body: bool) {
            match field {
                'T' if self.score.title.is_empty() => self.score.title = value.to_owned(),
                'L' => match fraction(value) {
                    Some((a, b)) if (WHOLE * a) % b == 0 => {
                        let u = WHOLE * a / b;
                        if in_body && self.cur != usize::MAX {
                            self.states[self.cur].unit = u;
                        } else {
                            self.default_unit = Some(u);
                            for st in &mut self.states {
                                st.unit = u;
                            }
                        }
                    }
                    _ => self.issue(true, format!("Can't read the unit length L:{value}"), range),
                },
                'M' => match meter_of(value) {
                    Ok(m) => {
                        if in_body && self.cur != usize::MAX {
                            self.states[self.cur].meter = m;
                        } else {
                            self.default_meter = m;
                            self.score.meter = m;
                        }
                    }
                    Err(()) => self.issue(true, format!("Can't read the meter M:{value}"), range),
                },
                'Q' => match tempo_of(value) {
                    Some(t) => self.score.tempo = t.clamp(10.0, 600.0),
                    None => self.issue(
                        false,
                        format!("Can't read the tempo Q:{value}; using 120 bpm"),
                        range,
                    ),
                },
                'K' => {
                    let clef = clef_in(value);
                    match key_of(value) {
                        Some((fifths, name)) => {
                            if !self.saw_key || self.cur == usize::MAX {
                                self.default_key = fifths;
                                self.score.key = fifths;
                                self.score.key_name = name;
                                for st in &mut self.states {
                                    st.key = fifths;
                                }
                            } else {
                                self.states[self.cur].key = fifths;
                            }
                        }
                        None => self.issue(true, format!("Can't read the key K:{value}"), range),
                    }
                    if let (Some(c), Some(st)) = (clef, self.states.get(self.cur)) {
                        self.score.voices[st.voice].clef = c;
                        self.auto_clef.retain(|v| *v != st.voice);
                    }
                    self.saw_key = true;
                }
                'V' => self.voice(value),
                _ => {}
            }
        }

        fn state(&mut self) -> &mut VoiceState {
            self.ensure_voice();
            &mut self.states[self.cur]
        }

        fn start_bar(&mut self, at: usize) {
            let st = self.state();
            if !st.bar_started {
                st.bar_started = true;
                st.bar.src = at..at;
                st.bar.meter = st.meter;
                st.bar.key = st.key;
                if st.bar.section.is_none() {
                    st.bar.section = st.section.take();
                }
            }
        }

        /// Close the open bar (if it has anything in it) with `line`.
        fn end_bar(&mut self, line: BarLine, end: usize) {
            let st = &mut self.states[self.cur];
            if !st.bar_started || st.bar.events.is_empty() {
                // "|:" at a line start, or a bar line right after a multi-bar rest.
                if line == BarLine::RepeatStart {
                    st.bar.start_line = BarLine::RepeatStart;
                }
                if let Some(last) = self.score.voices[st.voice]
                    .bars
                    .last_mut()
                    .filter(|_| !st.bar_started)
                {
                    // The end of the text closes with a final bar only where the music did not end otherwise.
                    if matches!(line, BarLine::Final | BarLine::Double | BarLine::RepeatEnd)
                        && last.end == BarLine::Single
                    {
                        last.end = line;
                    }
                }
                return;
            }
            st.bar.end = line;
            st.bar.src.end = end;
            let mut bar = std::mem::take(&mut st.bar);
            if line == BarLine::RepeatStart {
                st.bar.start_line = BarLine::RepeatStart;
                bar.end = BarLine::Single;
            }
            // A bar of only `z` filling it reads as a whole-bar rest.
            if bar.events.len() == 1
                && bar.events[0].kind == EventKind::Rest
                && bar.meter.is_some()
                && bar.events[0].dur == bar.length()
            {
                bar.events[0].kind = EventKind::BarRest;
            }
            st.bar_started = false;
            st.at = 0;
            st.accidentals.clear();
            st.bar_count += 1;
            let voice = st.voice;
            self.push_bar(voice, bar);
        }

        fn push_bar(&mut self, voice: usize, mut bar: Bar) {
            let bar_ix = self.score.voices[voice].bars.len();
            for (index, e) in bar.events.iter_mut().enumerate() {
                e.id = self.score.events.len() as u32;
                self.score.events.push(EventRef {
                    voice,
                    bar: bar_ix,
                    index,
                });
            }
            self.score.voices[voice].bars.push(bar);
        }

        fn multi_rest(&mut self, count: u32, src: Range<usize>) {
            let end = src.start;
            self.end_bar(BarLine::Single, end);
            let st = &mut self.states[self.cur];
            let (meter, key, voice) = (st.meter, st.key, st.voice);
            let section = st.bar.section.take().or_else(|| st.section.take());
            let length = meter.map_or(WHOLE, |(n, d)| WHOLE * i64::from(n) / i64::from(d.max(1)));
            st.chord = None;
            for i in 0..count {
                let bar = Bar {
                    events: vec![Event {
                        kind: EventKind::BarRest,
                        dur: length,
                        written: length,
                        at: 0,
                        src: src.clone(),
                        tie: false,
                        chord: None,
                        id: 0,
                    }],
                    section: if i == 0 { section.clone() } else { None },
                    src: src.clone(),
                    end: BarLine::Single,
                    start_line: BarLine::Single,
                    meter,
                    key,
                    multi: Some((i, count)),
                };
                self.push_bar(voice, bar);
            }
            self.states[self.cur].bar_count += count as usize;
        }

        /// Read a length suffix at `i`: (numerator, denominator, end).
        fn length(b: &[u8], mut i: usize) -> (i64, i64, usize) {
            let mut num = 0i64;
            let mut digits = false;
            while i < b.len() && b[i].is_ascii_digit() {
                num = num
                    .saturating_mul(10)
                    .saturating_add(i64::from(b[i] - b'0'));
                digits = true;
                i += 1;
            }
            let mut den = 1i64;
            while i < b.len() && b[i] == b'/' {
                i += 1;
                let mut d = 0i64;
                let mut dd = false;
                while i < b.len() && b[i].is_ascii_digit() {
                    d = d.saturating_mul(10).saturating_add(i64::from(b[i] - b'0'));
                    dd = true;
                    i += 1;
                }
                den = den.saturating_mul(if dd && d > 0 { d } else { 2 });
            }
            (if digits { num.max(0) } else { 1 }, den.max(1), i)
        }

        /// One note or rest's length in ticks (unit · num / den, then broken rhythm and tuplets).
        fn ticks(&mut self, num: i64, den: i64, range: &Range<usize>) -> (i64, i64) {
            let st = &mut self.states[self.cur];
            let mut written = st.unit.saturating_mul(num);
            if written % den != 0 {
                let r = range.clone();
                self.issue(true, "This length is too short to show", r);
                let st = &mut self.states[self.cur];
                written = (st.unit * num / den).max(1);
                return (written, written);
            }
            written /= den;
            let mut dur = written;
            if let Some((n, d)) = st.broken_next.take() {
                dur = dur * n / d;
                written = dur;
            }
            if let Some((left, n, d)) = st.tuplet {
                dur = dur * n / d;
                st.tuplet = (left > 1).then_some((left - 1, n, d));
            }
            (dur, written)
        }

        fn push_event(&mut self, kind: EventKind, dur: i64, written: i64, src: Range<usize>) {
            self.start_bar(src.start);
            let st = &mut self.states[self.cur];
            let chord = st.chord.take();
            let at = st.at;
            st.at += dur;
            st.bar.src.end = src.end;
            st.bar.events.push(Event {
                kind,
                dur,
                written,
                at,
                src,
                tie: false,
                chord,
                id: 0,
            });
        }

        /// A note's pitch from accidental, letter and octave marks at `i`; returns the end.
        fn pitch(&mut self, b: &[u8], mut i: usize) -> Option<(Pitch, usize)> {
            let mut shown: Option<i8> = None;
            while i < b.len() && matches!(b[i], b'^' | b'_' | b'=') {
                shown = Some(match (b[i], shown) {
                    (b'^', Some(1)) => 2,
                    (b'^', _) => 1,
                    (b'_', Some(-1)) => -2,
                    (b'_', _) => -1,
                    _ => 0,
                });
                i += 1;
            }
            let c = *b.get(i)?;
            let (step, mut octave) = match c {
                b'C'..=b'G' => (c - b'C', 4i8),
                b'A' | b'B' => (c - b'A' + 5, 4i8),
                b'c'..=b'g' => (c - b'c', 5i8),
                b'a' | b'b' => (c - b'a' + 5, 5i8),
                _ => return None,
            };
            i += 1;
            while i < b.len() && matches!(b[i], b',' | b'\'') {
                octave += if b[i] == b'\'' { 1 } else { -1 };
                i += 1;
            }
            let octave = octave.clamp(-1, 9);
            let st = &mut self.states[self.cur];
            let alter = match shown {
                Some(a) => {
                    st.accidentals.retain(|(k, _)| *k != (step, octave));
                    st.accidentals.push(((step, octave), a));
                    a
                }
                None => st
                    .accidentals
                    .iter()
                    .find(|(k, _)| *k == (step, octave))
                    .map_or_else(|| key_alter(st.key, step), |(_, a)| *a),
            };
            Some((
                Pitch {
                    step,
                    octave,
                    alter,
                    shown,
                },
                i,
            ))
        }

        fn body_line(&mut self, line: &str, base: usize) {
            self.ensure_voice();
            let b = line.as_bytes();
            let mut i = 0;
            while i < b.len() {
                let c = b[i];
                let at = base + i;
                match c {
                    b' ' | b'\t' | b'\\' | b'`' | b'y' => i += 1,
                    b'%' => {
                        let comment = &line[i + 1..];
                        if !comment.starts_with('%') {
                            self.section_comment(comment);
                        }
                        break;
                    }
                    b'"' => {
                        let Some(len) = line[i + 1..].find('"') else {
                            self.issue(
                                true,
                                "A chord symbol is missing its closing quote",
                                at..base + b.len(),
                            );
                            break;
                        };
                        let text = line[i + 1..i + 1 + len].trim();
                        // Annotations (^_<>@ first) are not chords; they are still shown above the staff.
                        let text = text
                            .trim_start_matches(['^', '_', '<', '>', '@'])
                            .to_owned();
                        if !text.is_empty() {
                            self.state().chord = Some(text);
                        }
                        i += len + 2;
                    }
                    b'!' | b'+' => match line[i + 1..].find(c as char) {
                        Some(len) => i += len + 2,
                        None => {
                            self.issue(
                                false,
                                "A decoration is missing its closing mark",
                                at..at + 1,
                            );
                            i += 1;
                        }
                    },
                    b'{' => match line[i + 1..].find('}') {
                        Some(len) => i += len + 2,
                        None => {
                            self.issue(
                                true,
                                "Grace notes are missing their closing brace",
                                at..base + b.len(),
                            );
                            break;
                        }
                    },
                    b'.' | b'~' | b'H' | b'L' | b'M' | b'O' | b'P' | b'S' | b'T' | b'u' | b'v' => {
                        i += 1
                    }
                    b'(' => {
                        let mut j = i + 1;
                        if j < b.len() && b[j].is_ascii_digit() {
                            let p = i64::from(b[j] - b'0');
                            j += 1;
                            // "(p:q:r" forms: only p (and q when given) are read.
                            let mut q = match p {
                                2 | 4 | 8 => 3,
                                3 | 6 => 2,
                                _ => 2,
                            };
                            if j + 1 < b.len() && b[j] == b':' && b[j + 1].is_ascii_digit() {
                                q = i64::from(b[j + 1] - b'0');
                                j += 2;
                            }
                            while j < b.len() && (b[j] == b':' || b[j].is_ascii_digit()) {
                                j += 1;
                            }
                            if p >= 2 && q >= 1 {
                                self.state().tuplet = Some((p as u32, q, p));
                            }
                        }
                        i = j;
                    }
                    b')' => i += 1,
                    b'-' => {
                        if let Some(e) = self.states[self.cur].bar.events.last_mut() {
                            e.tie = true;
                        } else if let Some(e) = self.score.voices[self.states[self.cur].voice]
                            .bars
                            .last_mut()
                            .and_then(|b| b.events.last_mut())
                        {
                            e.tie = true;
                        }
                        i += 1;
                    }
                    b'>' | b'<' => {
                        let mut n = 0;
                        while i < b.len() && b[i] == c {
                            n += 1;
                            i += 1;
                        }
                        let n = n.min(3);
                        // ">" lengthens the note before by 1/2 (1/2 + 1/4 for ">>" …) and shortens the next.
                        let short_den = 1i64 << n;
                        let (long_num, long_den) = (2 * short_den - 1, short_den);
                        let (prev, next) = if c == b'>' {
                            ((long_num, long_den), (1, short_den))
                        } else {
                            ((1, short_den), (long_num, long_den))
                        };
                        let st = &mut self.states[self.cur];
                        if let Some(e) = st.bar.events.last_mut() {
                            let new = e.dur * prev.0 / prev.1;
                            st.at += new - e.dur;
                            e.dur = new;
                            e.written = e.written * prev.0 / prev.1;
                        }
                        st.broken_next = Some(next);
                    }
                    b'|' | b':' | b'['
                        if c != b'[' || matches!(b.get(i + 1), Some(b'|') | Some(b'1'..=b'9')) =>
                    {
                        let mut j = i;
                        while j < b.len() && matches!(b[j], b'|' | b':' | b'[' | b']') {
                            // Stop before a chord "[" or an inline field.
                            if b[j] == b'['
                                && !matches!(b.get(j + 1), Some(b'|') | Some(b'1'..=b'9'))
                            {
                                break;
                            }
                            j += 1;
                        }
                        while j < b.len()
                            && (b[j].is_ascii_digit()
                                || (b[j] == b',' && b.get(j + 1).is_some_and(u8::is_ascii_digit)))
                        {
                            j += 1;
                        }
                        let tok = &line[i..j];
                        let core = tok
                            .trim_end_matches(|c: char| c.is_ascii_digit() || c == ',' || c == '[');
                        let reopen = tok.starts_with(':') && core.len() > 1 && core.ends_with(':');
                        let kind = if tok.starts_with(':') {
                            BarLine::RepeatEnd
                        } else if tok.contains("|]") || tok.contains("[|") {
                            BarLine::Final
                        } else if tok.contains("||") {
                            BarLine::Double
                        } else if core.ends_with(':') {
                            BarLine::RepeatStart
                        } else {
                            BarLine::Single
                        };
                        if tok == ":" {
                            self.issue(false, "A lone ':' outside a bar line", at..at + 1);
                        }
                        self.end_bar(kind, base + j);
                        if reopen {
                            self.states[self.cur].bar.start_line = BarLine::RepeatStart;
                        }
                        i = j.max(i + 1);
                    }
                    b'[' => {
                        // Inline field "[K:G]" or a chord "[CEG]2".
                        if b.get(i + 2) == Some(&b':')
                            && b.get(i + 1).is_some_and(u8::is_ascii_alphabetic)
                        {
                            let Some(len) = line[i..].find(']') else {
                                self.issue(
                                    true,
                                    "An inline field is missing its closing bracket",
                                    at..base + b.len(),
                                );
                                break;
                            };
                            let field = b[i + 1] as char;
                            let value = line[i + 3..i + len].trim().to_owned();
                            if field == 'V' {
                                self.voice(&value);
                            } else {
                                self.field(field, &value, at..at + len + 1, true);
                            }
                            i += len + 1;
                            continue;
                        }
                        let Some(len) = line[i..].find(']') else {
                            self.issue(
                                true,
                                "A chord is missing its closing bracket",
                                at..base + b.len(),
                            );
                            break;
                        };
                        let inner_end = i + len;
                        let mut pitches = Vec::new();
                        let mut first: Option<(i64, i64)> = None;
                        let mut j = i + 1;
                        while j < inner_end {
                            match self.pitch(&b[..inner_end], j) {
                                Some((p, e)) => {
                                    let (n, d, e) = Self::length(&b[..inner_end], e);
                                    first.get_or_insert((n, d));
                                    pitches.push(p);
                                    j = e;
                                    while j < inner_end && b[j] == b'-' {
                                        j += 1;
                                    }
                                }
                                None => j += 1,
                            }
                        }
                        let (n2, d2, end) = Self::length(b, inner_end + 1);
                        let (n1, d1) = first.unwrap_or((1, 1));
                        let range = at..base + end;
                        if pitches.is_empty() {
                            self.issue(true, "An empty chord", range);
                        } else {
                            let (dur, written) = self.ticks(n1 * n2, d1 * d2, &range);
                            self.push_event(EventKind::Notes(pitches), dur, written, range);
                        }
                        i = end;
                    }
                    b'^' | b'_' | b'=' | b'A'..=b'G' | b'a'..=b'g' => match self.pitch(b, i) {
                        Some((p, e)) => {
                            let (n, d, end) = Self::length(b, e);
                            let range = at..base + end;
                            let (dur, written) = self.ticks(n, d, &range);
                            if dur > 0 {
                                self.push_event(EventKind::Notes(vec![p]), dur, written, range);
                            } else {
                                self.issue(true, "A note of length 0", range);
                            }
                            i = end;
                        }
                        None => {
                            self.issue(true, "An accidental without a note", at..at + 1);
                            i += 1;
                        }
                    },
                    b'z' | b'x' => {
                        let (n, d, end) = Self::length(b, i + 1);
                        let range = at..base + end;
                        let (dur, written) = self.ticks(n, d, &range);
                        if dur > 0 {
                            self.push_event(EventKind::Rest, dur, written, range);
                        }
                        i = end;
                    }
                    b'Z' | b'X' => {
                        let mut j = i + 1;
                        let mut n = 0u32;
                        while j < b.len() && b[j].is_ascii_digit() {
                            n = n.saturating_mul(10).saturating_add(u32::from(b[j] - b'0'));
                            j += 1;
                        }
                        let n = if j == i + 1 { 1 } else { n };
                        if n == 0 || n > 999 {
                            self.issue(true, "A multi-bar rest needs 1 to 999 bars", at..base + j);
                        } else {
                            self.multi_rest(n, at..base + j);
                        }
                        i = j;
                    }
                    b'&' => {
                        self.issue(false, "Voice overlays (&) are not drawn; the notes after it are skipped to the bar line", at..at + 1);
                        let mut j = i;
                        while j < b.len() && b[j] != b'|' {
                            j += 1;
                        }
                        i = j;
                    }
                    _ => {
                        let ch = line[i..].chars().next().unwrap_or('?');
                        self.issue(true, format!("Unexpected '{ch}'"), at..at + ch.len_utf8());
                        i += ch.len_utf8();
                    }
                }
            }
        }

        fn finish(mut self) -> Score {
            for k in 0..self.states.len() {
                self.cur = k;
                let end = self.states[k].bar.src.end;
                self.end_bar(BarLine::Final, end);
            }
            for v in std::mem::take(&mut self.auto_clef) {
                let voice = &mut self.score.voices[v];
                let mut notes: Vec<i32> = voice
                    .bars
                    .iter()
                    .flat_map(|b| b.events.iter())
                    .filter_map(|e| match &e.kind {
                        EventKind::Notes(p) => p.first().map(Pitch::diatonic),
                        _ => None,
                    })
                    .collect();
                if !notes.is_empty() {
                    notes.sort_unstable();
                    // Below the B3 line on the median: bass clef.
                    if notes[notes.len() / 2] < 27 {
                        voice.clef = Clef::Bass;
                    }
                }
            }
            check(&mut self.score);
            self.score
        }
    }

    // ---------------------------------------------------------------- validation

    fn beats(ticks: i64, den: u32) -> String {
        let unit = WHOLE / i64::from(den.max(1));
        let whole = ticks / unit;
        let rem = ticks % unit;
        if rem == 0 {
            return whole.to_string();
        }
        let g = gcd(rem, unit);
        let frac = format!("{}/{}", rem / g, unit / g);
        if whole == 0 {
            frac
        } else {
            format!("{whole} {frac}")
        }
    }

    /// The structure check: bar lengths against the meter, equal bar counts across voices, ties to the
    /// same pitch, and music at all.
    fn check(score: &mut Score) {
        let mut issues = Vec::new();
        if score.events.is_empty() {
            issues.push(Issue {
                error: true,
                message: "No notes".into(),
                src: 0..0,
            });
        }
        for v in &score.voices {
            let n = v.bars.len();
            for (i, bar) in v.bars.iter().enumerate() {
                let (Some((_, den)), false) = (bar.meter, bar.multi.is_some()) else {
                    continue;
                };
                let (len, filled) = (bar.length(), bar.filled());
                // A short first bar is a pickup; a short last bar completes it.
                let short_ok = filled < len && (i == 0 || i + 1 == n);
                if filled != len && !short_ok {
                    let (n_, d_) = bar.meter.unwrap_or((4, 4));
                    issues.push(Issue {
                        error: true,
                        message: format!(
                            "Bar {} ({}) has {} beats; {n_}/{d_} needs {}",
                            i + 1,
                            v.name,
                            beats(filled, den),
                            beats(len, den)
                        ),
                        src: bar.src.clone(),
                    });
                }
                for (k, e) in bar.events.iter().enumerate() {
                    if !e.tie {
                        continue;
                    }
                    let next = bar
                        .events
                        .get(k + 1)
                        .or_else(|| v.bars.get(i + 1).and_then(|b| b.events.first()));
                    let same = match (&e.kind, next.map(|n| &n.kind)) {
                        (EventKind::Notes(a), Some(EventKind::Notes(b))) => {
                            a.iter().any(|p| b.iter().any(|q| q.midi() == p.midi()))
                        }
                        _ => false,
                    };
                    if !same {
                        issues.push(Issue {
                            error: false,
                            message: format!(
                                "Bar {} ({}): a tie to a different note",
                                i + 1,
                                v.name
                            ),
                            src: e.src.clone(),
                        });
                    }
                }
            }
        }
        if let (Some(most), Some(least)) = (
            score.voices.iter().max_by_key(|v| v.bars.len()),
            score.voices.iter().min_by_key(|v| v.bars.len()),
        ) && most.bars.len() != least.bars.len()
        {
            let src = least.bars.last().map_or(0..0, |b| b.src.clone());
            issues.push(Issue {
                error: true,
                message: format!(
                    "{} has {} bars, {} has {}",
                    most.name,
                    most.bars.len(),
                    least.name,
                    least.bars.len()
                ),
                src,
            });
        }
        score.issues.extend(issues);
        score.issues.sort_by_key(|i| (i.src.start, !i.error));
    }

    // ---------------------------------------------------------------- audition

    /// A sine rendering of every voice (the first voice louder), mono at [`AUDITION_RATE`], with the
    /// time each event starts and ends (seconds) for the playhead.
    pub fn audition(score: &Score) -> (Vec<i16>, Vec<(f64, f64, u32)>) {
        let sec_per_tick = 60.0 / score.tempo.max(1.0) / QUARTER as f64;
        let rate = f64::from(AUDITION_RATE);
        let mut notes: Vec<(f64, f64, f64, f32)> = Vec::new(); // start, end, freq, amp
        let mut times = Vec::new();
        let mut total = 0.0f64;
        for (vi, v) in score.voices.iter().enumerate() {
            let amp = if vi == 0 {
                0.28
            } else {
                0.16 / (score.voices.len() - 1).max(1) as f32
            };
            let mut bar_start = 0i64;
            let mut held: Vec<(i32, usize)> = Vec::new(); // tied pitch → index in notes
            for bar in &v.bars {
                for e in &bar.events {
                    let t0 = (bar_start + e.at) as f64 * sec_per_tick;
                    let t1 = (bar_start + e.at + e.dur) as f64 * sec_per_tick;
                    if t0 >= MAX_AUDITION_S {
                        break;
                    }
                    times.push((t0, t1, e.id));
                    let mut still = Vec::new();
                    if let EventKind::Notes(ps) = &e.kind {
                        let each = amp / (ps.len() as f32).sqrt();
                        for p in ps {
                            let m = p.midi();
                            if let Some(&(_, ix)) = held.iter().find(|(hm, _)| *hm == m) {
                                notes[ix].1 = t1;
                                if e.tie {
                                    still.push((m, ix));
                                }
                                continue;
                            }
                            let f = 440.0 * 2f64.powf((f64::from(m) - 69.0) / 12.0);
                            notes.push((t0, t1, f, each));
                            if e.tie {
                                still.push((m, notes.len() - 1));
                            }
                        }
                    }
                    held = still;
                    total = total.max(t1);
                }
                bar_start += bar.length().max(bar.filled());
            }
        }
        let total = total.min(MAX_AUDITION_S);
        let n = (total * rate).ceil() as usize + (rate * 0.05) as usize;
        let mut mix = vec![0f32; n];
        let (attack, release) = (0.008, 0.04);
        for (t0, t1, f, a) in notes {
            let s0 = (t0 * rate) as usize;
            let s1 = (((t1 + release) * rate) as usize).min(n);
            let len = (t1 - t0).max(1e-3);
            let w = std::f64::consts::TAU * f / rate;
            for (k, out) in mix.iter_mut().enumerate().take(s1).skip(s0) {
                let t = (k - s0) as f64 / rate;
                let env = if t < attack {
                    t / attack
                } else if t < len {
                    1.0 - 0.25 * ((t - attack) / len)
                } else {
                    (0.75 * (1.0 - (t - len) / release)).max(0.0)
                };
                let ph = w * (k - s0) as f64;
                *out += a * (env * (ph.sin() + 0.18 * (2.0 * ph).sin())) as f32;
            }
        }
        let samples = mix
            .into_iter()
            .map(|v| (v.clamp(-1.0, 1.0) * 32767.0) as i16)
            .collect();
        (samples, times)
    }

    /// When the bar holding event `id` starts (seconds), to audition from there.
    pub fn bar_time(score: &Score, id: u32) -> f64 {
        let Some(r) = score.events.get(id as usize) else {
            return 0.0;
        };
        let v = &score.voices[r.voice];
        let ticks: i64 = v.bars[..r.bar]
            .iter()
            .map(|b| b.length().max(b.filled()))
            .sum();
        ticks as f64 * 60.0 / score.tempo.max(1.0) / QUARTER as f64
    }

    // ---------------------------------------------------------------- layout

    /// One staff space in design px at zoom 1.
    pub const S: f32 = 6.0;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Ink {
        Staff,
        Note,
        Chord,
        Section,
        Faint,
    }

    #[derive(Clone, Debug, PartialEq)]
    pub enum Op {
        Line {
            a: (f32, f32),
            b: (f32, f32),
            w: f32,
            ink: Ink,
            ev: Option<u32>,
        },
        /// A notehead centred on `c` (1.3 × 1.0 spaces).
        Head {
            c: (f32, f32),
            filled: bool,
            ev: u32,
        },
        Rect {
            x: f32,
            y: f32,
            w: f32,
            h: f32,
            ink: Ink,
            ev: Option<u32>,
        },
        Dot {
            c: (f32, f32),
            r: f32,
            ink: Ink,
            ev: Option<u32>,
        },
        Poly {
            pts: Vec<(f32, f32)>,
            w: f32,
            ink: Ink,
            ev: Option<u32>,
        },
        /// A tie arc from `a` to `b`, bulging up or down.
        Tie {
            a: (f32, f32),
            b: (f32, f32),
            up: bool,
            ev: u32,
        },
        /// Text whose left edge is `at.0` and vertical centre `at.1`.
        Text {
            at: (f32, f32),
            text: String,
            size: f32,
            ink: Ink,
            bold: bool,
            ev: Option<u32>,
        },
    }

    /// The box a click selects an event in.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Hit {
        pub x0: f32,
        pub y0: f32,
        pub x1: f32,
        pub y1: f32,
        pub ev: u32,
    }

    #[derive(Clone, Debug, PartialEq, Default)]
    pub struct Sheet {
        pub width: f32,
        pub height: f32,
        pub ops: Vec<Op>,
        pub hits: Vec<Hit>,
    }

    impl Sheet {
        /// The event under (or nearest within a space of) `p`, in sheet units.
        pub fn hit(&self, p: (f32, f32)) -> Option<u32> {
            let d = |h: &Hit| {
                let dx = (h.x0 - p.0).max(p.0 - h.x1).max(0.0);
                let dy = (h.y0 - p.1).max(p.1 - h.y1).max(0.0);
                dx * dx + dy * dy
            };
            self.hits
                .iter()
                .map(|h| (d(h), h.ev))
                .filter(|(d, _)| *d <= S * S)
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, e)| e)
        }
    }

    /// Staff position of the bottom line's pitch: E4 (treble), G2 (bass).
    fn base_of(clef: Clef) -> i32 {
        match clef {
            Clef::Treble => 30,
            Clef::Bass => 18,
        }
    }

    /// Largest plain note value not longer than `ticks`, and its dots (0, 1 or 2 when exact).
    fn value_of(ticks: i64) -> (i64, u8) {
        let mut base = WHOLE;
        while base > WHOLE / 64 && base > ticks {
            base /= 2;
        }
        let dots = if ticks == base * 3 / 2 {
            1
        } else if ticks == base * 7 / 4 {
            2
        } else {
            0
        };
        (base, dots)
    }

    fn spacing(ticks: i64) -> f32 {
        let r = (ticks.max(1) as f32 / (WHOLE / 16) as f32).log2().max(-1.0);
        S * (1.7 + 1.1 * r).max(1.4)
    }

    struct Col {
        t: i64,
        w: f32,
        acc: f32,
    }

    struct BarCols {
        cols: Vec<Col>,
        min: f32,
    }

    const BAR_PAD_L: f32 = 1.2 * S;
    const BAR_PAD_R: f32 = 0.8 * S;

    fn columns(score: &Score, j: usize) -> BarCols {
        let mut onsets: Vec<(i64, f32)> = Vec::new();
        let mut end = 0i64;
        let mut rest_only = true;
        for v in &score.voices {
            let Some(bar) = v.bars.get(j) else { continue };
            end = end.max(bar.length()).max(bar.filled());
            for e in &bar.events {
                let acc = match &e.kind {
                    EventKind::Notes(ps) => ps.iter().filter(|p| p.shown.is_some()).count() as f32,
                    _ => 0.0,
                };
                if e.kind != EventKind::BarRest {
                    rest_only = false;
                }
                match onsets.iter_mut().find(|(t, _)| *t == e.at) {
                    Some(o) => o.1 = o.1.max(acc),
                    None => onsets.push((e.at, acc)),
                }
            }
        }
        if rest_only {
            return BarCols {
                cols: vec![Col {
                    t: 0,
                    w: 3.0 * S,
                    acc: 0.0,
                }],
                min: BAR_PAD_L + 3.0 * S + BAR_PAD_R,
            };
        }
        onsets.sort_by_key(|o| o.0);
        let mut cols = Vec::with_capacity(onsets.len());
        for (k, (t, acc)) in onsets.iter().enumerate() {
            let next = onsets.get(k + 1).map_or(end.max(t + 1), |o| o.0);
            let acc_w = if *acc > 0.0 {
                1.1 * S * acc.min(2.0)
            } else {
                0.0
            };
            cols.push(Col {
                t: *t,
                w: spacing(next - t) + acc_w,
                acc: acc_w,
            });
        }
        let min = BAR_PAD_L + cols.iter().map(|c| c.w).sum::<f32>() + BAR_PAD_R;
        BarCols { cols, min }
    }

    fn glyph_accidental(ops: &mut Vec<Op>, a: i8, x: f32, y: f32, ev: Option<u32>) {
        let ink = Ink::Note;
        let line = |ops: &mut Vec<Op>, a: (f32, f32), b: (f32, f32), w: f32| {
            ops.push(Op::Line { a, b, w, ink, ev })
        };
        match a {
            1 => {
                line(
                    ops,
                    (x + 0.3 * S, y - 1.2 * S),
                    (x + 0.3 * S, y + 1.35 * S),
                    0.12 * S,
                );
                line(
                    ops,
                    (x + 0.75 * S, y - 1.35 * S),
                    (x + 0.75 * S, y + 1.2 * S),
                    0.12 * S,
                );
                line(
                    ops,
                    (x, y - 0.25 * S),
                    (x + 1.05 * S, y - 0.6 * S),
                    0.28 * S,
                );
                line(
                    ops,
                    (x, y + 0.6 * S),
                    (x + 1.05 * S, y + 0.25 * S),
                    0.28 * S,
                );
            }
            -1 => {
                line(
                    ops,
                    (x + 0.2 * S, y - 1.8 * S),
                    (x + 0.2 * S, y + 0.5 * S),
                    0.14 * S,
                );
                ops.push(Op::Poly {
                    pts: vec![
                        (x + 0.2 * S, y + 0.5 * S),
                        (x + 0.95 * S, y - 0.05 * S),
                        (x + 0.8 * S, y - 0.5 * S),
                        (x + 0.2 * S, y - 0.15 * S),
                    ],
                    w: 0.2 * S,
                    ink,
                    ev,
                });
            }
            0 => {
                line(
                    ops,
                    (x + 0.2 * S, y - 1.3 * S),
                    (x + 0.2 * S, y + 0.6 * S),
                    0.12 * S,
                );
                line(
                    ops,
                    (x + 0.8 * S, y - 0.6 * S),
                    (x + 0.8 * S, y + 1.3 * S),
                    0.12 * S,
                );
                line(
                    ops,
                    (x + 0.2 * S, y - 0.3 * S),
                    (x + 0.8 * S, y - 0.55 * S),
                    0.26 * S,
                );
                line(
                    ops,
                    (x + 0.2 * S, y + 0.55 * S),
                    (x + 0.8 * S, y + 0.3 * S),
                    0.26 * S,
                );
            }
            2 => {
                line(
                    ops,
                    (x + 0.1 * S, y - 0.45 * S),
                    (x + 0.9 * S, y + 0.45 * S),
                    0.18 * S,
                );
                line(
                    ops,
                    (x + 0.1 * S, y + 0.45 * S),
                    (x + 0.9 * S, y - 0.45 * S),
                    0.18 * S,
                );
            }
            _ => {
                glyph_accidental(ops, -1, x - 0.5 * S, y, ev);
                glyph_accidental(ops, -1, x + 0.3 * S, y, ev);
            }
        }
    }

    fn glyph_clef(ops: &mut Vec<Op>, clef: Clef, x: f32, y: &dyn Fn(f32) -> f32) {
        let ink = Ink::Note;
        let c = x + 1.2 * S;
        match clef {
            Clef::Treble => {
                let pts = vec![
                    (c - 0.6 * S, y(-2.6)),
                    (c - 0.1 * S, y(-3.4)),
                    (c + 0.3 * S, y(-2.0)),
                    (c - 0.1 * S, y(10.2)),
                    (c + 0.55 * S, y(9.6)),
                    (c + 0.5 * S, y(7.6)),
                    (c - 0.9 * S, y(3.6)),
                    (c - 0.7 * S, y(0.6)),
                    (c + 0.5 * S, y(-0.1)),
                    (c + 1.05 * S, y(1.9)),
                    (c + 0.4 * S, y(3.3)),
                    (c - 0.25 * S, y(2.3)),
                ];
                ops.push(Op::Poly {
                    pts,
                    w: 0.22 * S,
                    ink,
                    ev: None,
                });
            }
            Clef::Bass => {
                ops.push(Op::Dot {
                    c: (c - 0.55 * S, y(6.0)),
                    r: 0.38 * S,
                    ink,
                    ev: None,
                });
                let pts = vec![
                    (c - 0.55 * S, y(6.0)),
                    (c - 0.1 * S, y(7.5)),
                    (c + 0.65 * S, y(7.3)),
                    (c + 0.95 * S, y(5.7)),
                    (c + 0.4 * S, y(3.0)),
                    (c - 0.8 * S, y(0.8)),
                ];
                ops.push(Op::Poly {
                    pts,
                    w: 0.24 * S,
                    ink,
                    ev: None,
                });
                ops.push(Op::Dot {
                    c: (c + 1.55 * S, y(7.0)),
                    r: 0.2 * S,
                    ink,
                    ev: None,
                });
                ops.push(Op::Dot {
                    c: (c + 1.55 * S, y(5.0)),
                    r: 0.2 * S,
                    ink,
                    ev: None,
                });
            }
        }
    }

    const SHARP_POS: [f32; 7] = [8.0, 5.0, 9.0, 6.0, 3.0, 7.0, 4.0];
    const FLAT_POS: [f32; 7] = [4.0, 7.0, 3.0, 6.0, 2.0, 5.0, 1.0];

    fn header_width(fifths: i8, first: bool) -> f32 {
        3.0 * S
            + f32::from(fifths.unsigned_abs()) * 1.0 * S
            + 0.6 * S
            + if first { 2.2 * S } else { 0.0 }
    }

    /// Lay a score out as a lead sheet `width` design px wide: systems of aligned bars, one staff per
    /// voice, chord symbols above each staff, section labels above the system.
    /// A tie waiting for its second note: where it starts, whether it points up, and the note it joins.
    type PendingTie = ((f32, f32), bool, u32);

    pub fn layout(score: &Score, width: f32) -> Sheet {
        let width = width.max(20.0 * S);
        let mut sheet = Sheet {
            width,
            ..Sheet::default()
        };
        let nb = score.bars();
        if nb == 0 || score.voices.is_empty() {
            sheet.height = 4.0 * S;
            sheet.ops.push(Op::Text {
                at: (S, 2.0 * S),
                text: "No notes".into(),
                size: 1.8 * S,
                ink: Ink::Faint,
                bold: false,
                ev: None,
            });
            return sheet;
        }
        let bars: Vec<BarCols> = (0..nb).map(|j| columns(score, j)).collect();
        let margin = 0.4 * S;
        // Systems: greedy, at least one bar each.
        let mut systems: Vec<Range<usize>> = Vec::new();
        let mut j = 0;
        while j < nb {
            let key = score.voices[0].bars.get(j).map_or(score.key, |b| b.key);
            let avail = width - 2.0 * margin - header_width(key, systems.is_empty());
            let mut used = 0.0;
            let start = j;
            while j < nb && (j == start || used + bars[j].min <= avail) {
                used += bars[j].min;
                j += 1;
            }
            systems.push(start..j);
        }
        let any_chord = |v: &Voice, r: &Range<usize>| {
            v.bars.get(r.clone()).is_some_and(|bs| {
                bs.iter()
                    .any(|b| b.events.iter().any(|e| e.chord.is_some()))
            })
        };
        let any_section = |r: &Range<usize>| {
            score.voices.iter().any(|v| {
                v.bars
                    .get(r.clone())
                    .is_some_and(|bs| bs.iter().any(|b| b.section.is_some()))
            })
        };
        let mut top = 0.6 * S;
        let mut pending_ties: Vec<Option<PendingTie>> = vec![None; score.voices.len()];
        for (si, sys) in systems.iter().enumerate() {
            let first = si == 0;
            let key = score.voices[0]
                .bars
                .get(sys.start)
                .map_or(score.key, |b| b.key);
            let x0 = margin;
            let head_w = header_width(key, first);
            let avail = width - 2.0 * margin - head_w;
            let used: f32 = bars[sys.clone()].iter().map(|b| b.min).sum();
            let last = si + 1 == systems.len();
            let stretch = if used > avail || (last && used < 0.7 * avail) {
                1.0
            } else {
                avail / used
            };
            let x_end = x0 + head_w + used * stretch;
            if any_section(sys) {
                top += 2.4 * S;
            }
            let section_y = top - 1.2 * S;
            let mut bar_x = Vec::with_capacity(sys.len());
            let mut x = x0 + head_w;
            for b in &bars[sys.clone()] {
                bar_x.push(x);
                x += b.min * stretch;
            }
            for (vi, v) in score.voices.iter().enumerate() {
                let base = base_of(v.clef);
                // Vertical room: the highest and lowest staff positions of heads and stems here.
                let (mut hi, mut lo) = (8i32, 0i32);
                for bar in v.bars.get(sys.clone()).unwrap_or(&[]) {
                    for e in &bar.events {
                        if let EventKind::Notes(ps) = &e.kind {
                            let pos: Vec<i32> = ps.iter().map(|p| p.diatonic() - base).collect();
                            let (mx, mn) = (
                                *pos.iter().max().unwrap_or(&4),
                                *pos.iter().min().unwrap_or(&4),
                            );
                            let avg = pos.iter().sum::<i32>() as f32 / pos.len().max(1) as f32;
                            if avg >= 4.0 {
                                lo = lo.min(mn - 7);
                                hi = hi.max(mx);
                            } else {
                                hi = hi.max(mx + 7);
                                lo = lo.min(mn);
                            }
                        }
                    }
                }
                let chords = any_chord(v, sys);
                if chords {
                    top += 2.2 * S;
                }
                let chord_y = top - 1.0 * S;
                let above = (((hi - 8) as f32) * S / 2.0 + 1.0 * S).max(if first && vi == 0 {
                    2.2 * S
                } else {
                    1.2 * S
                });
                let staff_top = top + above;
                let y = |p: f32| staff_top + (8.0 - p) * S / 2.0;
                // Staff lines, clef, key, meter, the voice name and the first bar's number.
                for l in 0..5 {
                    let ly = y(l as f32 * 2.0);
                    sheet.ops.push(Op::Line {
                        a: (x0, ly),
                        b: (x_end, ly),
                        w: 0.1 * S,
                        ink: Ink::Staff,
                        ev: None,
                    });
                }
                sheet.ops.push(Op::Line {
                    a: (x0, y(8.0)),
                    b: (x0, y(0.0)),
                    w: 0.12 * S,
                    ink: Ink::Staff,
                    ev: None,
                });
                glyph_clef(&mut sheet.ops, v.clef, x0, &y);
                let shift = if v.clef == Clef::Bass { -2.0 } else { 0.0 };
                let mut kx = x0 + 3.0 * S;
                for (k, _) in signature(key).iter().enumerate() {
                    let pos = if key > 0 { SHARP_POS[k] } else { FLAT_POS[k] } + shift;
                    glyph_accidental(
                        &mut sheet.ops,
                        if key > 0 { 1 } else { -1 },
                        kx,
                        y(pos),
                        None,
                    );
                    kx += 1.0 * S;
                }
                if first {
                    if let Some((n, d)) = v.bars.first().and_then(|b| b.meter).or(score.meter) {
                        let tx = kx + 0.5 * S;
                        sheet.ops.push(Op::Text {
                            at: (tx, y(6.0)),
                            text: n.to_string(),
                            size: 2.2 * S,
                            ink: Ink::Note,
                            bold: true,
                            ev: None,
                        });
                        sheet.ops.push(Op::Text {
                            at: (tx, y(2.0)),
                            text: d.to_string(),
                            size: 2.2 * S,
                            ink: Ink::Note,
                            bold: true,
                            ev: None,
                        });
                    }
                    sheet.ops.push(Op::Text {
                        at: (x0, staff_top - 1.4 * S),
                        text: v.name.clone(),
                        size: 1.3 * S,
                        ink: Ink::Faint,
                        bold: true,
                        ev: None,
                    });
                } else if vi == 0 {
                    sheet.ops.push(Op::Text {
                        at: (x0, staff_top - 1.0 * S),
                        text: (sys.start + 1).to_string(),
                        size: 1.2 * S,
                        ink: Ink::Faint,
                        bold: false,
                        ev: None,
                    });
                }
                // Bars.
                for (k, jb) in sys.clone().enumerate() {
                    let bx = bar_x[k];
                    let bw = bars[jb].min * stretch;
                    let cols = &bars[jb];
                    let inner = (bw - BAR_PAD_L - BAR_PAD_R).max(S);
                    let natural: f32 = cols.cols.iter().map(|c| c.w).sum::<f32>().max(S);
                    let col_x = |t: i64| -> f32 {
                        let mut cx = bx + BAR_PAD_L;
                        for c in &cols.cols {
                            if c.t >= t {
                                return cx + c.acc * inner / natural;
                            }
                            cx += c.w * inner / natural;
                        }
                        cx
                    };
                    let bar = v.bars.get(jb);
                    if (vi == 0 || bar.is_some_and(|b| b.section.is_some()))
                        && let Some(sec) = score
                            .voices
                            .iter()
                            .find_map(|vv| vv.bars.get(jb).and_then(|b| b.section.clone()))
                            .filter(|_| vi == 0)
                    {
                        sheet.ops.push(Op::Text {
                            at: (bx + 0.2 * S, section_y),
                            text: sec,
                            size: 1.6 * S,
                            ink: Ink::Section,
                            bold: true,
                            ev: None,
                        });
                    }
                    // The bar line at its end.
                    let end_x = bx + bw;
                    let kind = bar.map_or(BarLine::Single, |b| b.end);
                    let (l0, l1) = (y(8.0), y(0.0));
                    match kind {
                        BarLine::Final => {
                            sheet.ops.push(Op::Line {
                                a: (end_x - 0.7 * S, l0),
                                b: (end_x - 0.7 * S, l1),
                                w: 0.12 * S,
                                ink: Ink::Note,
                                ev: None,
                            });
                            sheet.ops.push(Op::Line {
                                a: (end_x - 0.2 * S, l0),
                                b: (end_x - 0.2 * S, l1),
                                w: 0.45 * S,
                                ink: Ink::Note,
                                ev: None,
                            });
                        }
                        BarLine::Double | BarLine::RepeatEnd => {
                            sheet.ops.push(Op::Line {
                                a: (end_x - 0.5 * S, l0),
                                b: (end_x - 0.5 * S, l1),
                                w: 0.12 * S,
                                ink: Ink::Note,
                                ev: None,
                            });
                            sheet.ops.push(Op::Line {
                                a: (end_x, l0),
                                b: (end_x, l1),
                                w: 0.12 * S,
                                ink: Ink::Note,
                                ev: None,
                            });
                            if kind == BarLine::RepeatEnd {
                                sheet.ops.push(Op::Dot {
                                    c: (end_x - 1.1 * S, y(5.0)),
                                    r: 0.25 * S,
                                    ink: Ink::Note,
                                    ev: None,
                                });
                                sheet.ops.push(Op::Dot {
                                    c: (end_x - 1.1 * S, y(3.0)),
                                    r: 0.25 * S,
                                    ink: Ink::Note,
                                    ev: None,
                                });
                            }
                        }
                        _ => sheet.ops.push(Op::Line {
                            a: (end_x, l0),
                            b: (end_x, l1),
                            w: 0.12 * S,
                            ink: Ink::Note,
                            ev: None,
                        }),
                    }
                    if bar.is_some_and(|b| b.start_line == BarLine::RepeatStart) {
                        sheet.ops.push(Op::Dot {
                            c: (bx + 0.5 * S, y(5.0)),
                            r: 0.25 * S,
                            ink: Ink::Note,
                            ev: None,
                        });
                        sheet.ops.push(Op::Dot {
                            c: (bx + 0.5 * S, y(3.0)),
                            r: 0.25 * S,
                            ink: Ink::Note,
                            ev: None,
                        });
                    }
                    let Some(bar) = bar else { continue };
                    for e in &bar.events {
                        let ex = if e.kind == EventKind::BarRest {
                            bx + bw / 2.0 - 0.6 * S
                        } else {
                            col_x(e.at)
                        };
                        let ev = Some(e.id);
                        if let Some(text) = &e.chord {
                            sheet.ops.push(Op::Text {
                                at: (ex, chord_y),
                                text: text.clone(),
                                size: 1.5 * S,
                                ink: Ink::Chord,
                                bold: true,
                                ev,
                            });
                        }
                        match &e.kind {
                            EventKind::BarRest => {
                                sheet.ops.push(Op::Rect {
                                    x: ex,
                                    y: y(6.0),
                                    w: 1.2 * S,
                                    h: 0.55 * S,
                                    ink: Ink::Note,
                                    ev,
                                });
                                sheet.hits.push(Hit {
                                    x0: bx,
                                    y0: y(8.0),
                                    x1: bx + bw,
                                    y1: y(0.0),
                                    ev: e.id,
                                });
                            }
                            EventKind::Rest => {
                                let (val, dots) = value_of(e.written);
                                let r = |p: f32| y(p);
                                match val {
                                    v_ if v_ >= WHOLE => sheet.ops.push(Op::Rect {
                                        x: ex,
                                        y: r(6.0),
                                        w: 1.2 * S,
                                        h: 0.55 * S,
                                        ink: Ink::Note,
                                        ev,
                                    }),
                                    v_ if v_ >= WHOLE / 2 => sheet.ops.push(Op::Rect {
                                        x: ex,
                                        y: r(4.0) - 0.55 * S,
                                        w: 1.2 * S,
                                        h: 0.55 * S,
                                        ink: Ink::Note,
                                        ev,
                                    }),
                                    v_ if v_ >= QUARTER => sheet.ops.push(Op::Poly {
                                        pts: vec![
                                            (ex + 0.3 * S, r(7.4)),
                                            (ex + 0.95 * S, r(6.1)),
                                            (ex + 0.35 * S, r(5.0)),
                                            (ex + 1.0 * S, r(3.7)),
                                            (ex + 0.3 * S, r(3.3)),
                                            (ex + 0.75 * S, r(2.2)),
                                        ],
                                        w: 0.26 * S,
                                        ink: Ink::Note,
                                        ev,
                                    }),
                                    _ => {
                                        let flags = (QUARTER / val.max(1)).ilog2() as i32;
                                        sheet.ops.push(Op::Line {
                                            a: (ex + 1.1 * S, r(6.0)),
                                            b: (ex + 0.4 * S, r(1.5 - flags as f32)),
                                            w: 0.16 * S,
                                            ink: Ink::Note,
                                            ev,
                                        });
                                        for f in 0..flags {
                                            let fy = r(6.0) + f as f32 * 0.9 * S;
                                            sheet.ops.push(Op::Dot {
                                                c: (
                                                    ex + 0.45 * S - f as f32 * 0.15 * S,
                                                    fy - 0.2 * S,
                                                ),
                                                r: 0.3 * S,
                                                ink: Ink::Note,
                                                ev,
                                            });
                                            sheet.ops.push(Op::Line {
                                                a: (
                                                    ex + 0.45 * S - f as f32 * 0.15 * S,
                                                    fy - 0.1 * S,
                                                ),
                                                b: (ex + 1.1 * S - f as f32 * 0.2 * S, fy),
                                                w: 0.14 * S,
                                                ink: Ink::Note,
                                                ev,
                                            });
                                        }
                                    }
                                }
                                for d in 0..dots {
                                    sheet.ops.push(Op::Dot {
                                        c: (ex + 1.6 * S + f32::from(d) * 0.5 * S, r(5.0)),
                                        r: 0.2 * S,
                                        ink: Ink::Note,
                                        ev,
                                    });
                                }
                                sheet.hits.push(Hit {
                                    x0: ex,
                                    y0: y(7.0),
                                    x1: ex + 1.4 * S,
                                    y1: y(1.0),
                                    ev: e.id,
                                });
                            }
                            EventKind::Notes(ps) => {
                                let (val, dots) = value_of(e.written);
                                let pos: Vec<i32> =
                                    ps.iter().map(|p| p.diatonic() - base).collect();
                                let avg = pos.iter().sum::<i32>() as f32 / pos.len().max(1) as f32;
                                let down = avg >= 4.0;
                                let (mx, mn) = (
                                    *pos.iter().max().unwrap_or(&4),
                                    *pos.iter().min().unwrap_or(&4),
                                );
                                let hx = ex + 0.65 * S;
                                for (p, &ps_pos) in ps.iter().zip(&pos) {
                                    let hy = y(ps_pos as f32);
                                    // Ledger lines.
                                    let mut q = -2;
                                    while q >= ps_pos {
                                        sheet.ops.push(Op::Line {
                                            a: (ex - 0.35 * S, y(q as f32)),
                                            b: (ex + 1.65 * S, y(q as f32)),
                                            w: 0.12 * S,
                                            ink: Ink::Staff,
                                            ev: None,
                                        });
                                        q -= 2;
                                    }
                                    let mut q = 10;
                                    while q <= ps_pos {
                                        sheet.ops.push(Op::Line {
                                            a: (ex - 0.35 * S, y(q as f32)),
                                            b: (ex + 1.65 * S, y(q as f32)),
                                            w: 0.12 * S,
                                            ink: Ink::Staff,
                                            ev: None,
                                        });
                                        q += 2;
                                    }
                                    if let Some(a) = p.shown {
                                        glyph_accidental(&mut sheet.ops, a, ex - 1.15 * S, hy, ev);
                                    }
                                    sheet.ops.push(Op::Head {
                                        c: (hx, hy),
                                        filled: val < WHOLE / 2,
                                        ev: e.id,
                                    });
                                    for d in 0..dots {
                                        let dy = if ps_pos % 2 == 0 { hy - S / 2.0 } else { hy };
                                        sheet.ops.push(Op::Dot {
                                            c: (ex + 1.75 * S + f32::from(d) * 0.5 * S, dy),
                                            r: 0.2 * S,
                                            ink: Ink::Note,
                                            ev,
                                        });
                                    }
                                }
                                if val < WHOLE {
                                    let (sx, y_from, tip) = if down {
                                        (ex + 0.07 * S, y(mx as f32), y(mn as f32) + 3.5 * S)
                                    } else {
                                        (ex + 1.23 * S, y(mn as f32), y(mx as f32) - 3.5 * S)
                                    };
                                    sheet.ops.push(Op::Line {
                                        a: (sx, y_from),
                                        b: (sx, tip),
                                        w: 0.13 * S,
                                        ink: Ink::Note,
                                        ev,
                                    });
                                    if val < QUARTER {
                                        let flags = (QUARTER / val.max(1)).ilog2() as i32;
                                        for f in 0..flags {
                                            let off = f as f32 * 0.8 * S;
                                            let (a, b) = if down {
                                                (
                                                    (sx, tip - off),
                                                    (sx + 0.9 * S, tip - off - 1.3 * S),
                                                )
                                            } else {
                                                (
                                                    (sx, tip + off),
                                                    (sx + 0.9 * S, tip + off + 1.3 * S),
                                                )
                                            };
                                            sheet.ops.push(Op::Line {
                                                a,
                                                b,
                                                w: 0.22 * S,
                                                ink: Ink::Note,
                                                ev,
                                            });
                                        }
                                    }
                                }
                                let (top_y, bot_y) = (
                                    y(mx as f32) - if down { 0.8 * S } else { 3.6 * S },
                                    y(mn as f32) + if down { 3.6 * S } else { 0.8 * S },
                                );
                                sheet.hits.push(Hit {
                                    x0: ex - 0.2 * S,
                                    y0: top_y,
                                    x1: ex + 1.6 * S,
                                    y1: bot_y,
                                    ev: e.id,
                                });
                                // Ties: the one waiting from the previous note ends here.
                                if let Some((a, up, tev)) = pending_ties[vi].take() {
                                    sheet.ops.push(Op::Tie {
                                        a,
                                        b: (ex + 0.1 * S, a.1),
                                        up,
                                        ev: tev,
                                    });
                                }
                                if e.tie {
                                    let ty = if down {
                                        y(mx as f32) - 0.8 * S
                                    } else {
                                        y(mn as f32) + 0.8 * S
                                    };
                                    pending_ties[vi] = Some(((ex + 1.3 * S, ty), down, e.id));
                                }
                            }
                        }
                        if !matches!(e.kind, EventKind::Notes(_)) {
                            pending_ties[vi] = None;
                        }
                    }
                }
                // A tie that runs past the system ends at its edge.
                if let Some((a, up, tev)) = pending_ties[vi].take() {
                    sheet.ops.push(Op::Tie {
                        a,
                        b: (x_end - 0.2 * S, a.1),
                        up,
                        ev: tev,
                    });
                }
                let below = ((-lo) as f32 * S / 2.0 + 1.0 * S).max(1.2 * S);
                top = staff_top + 4.0 * S + below + 0.6 * S;
            }
            top += 1.6 * S;
        }
        sheet.height = top;
        sheet
    }
}

/// The mime ABC files carry.
pub const MIME: &str = "text/vnd.abc";

/// Whether a file is an ABC score: by its mime, else by its extension.
pub fn is_abc(source: &MediaSource) -> bool {
    let mime = source
        .mime
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    mime == MIME
        || mime == "text/x-abc"
        || source
            .path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("abc"))
}

fn ink(i: Ink) -> Hsla {
    theme::color(match i {
        Ink::Staff => tk::ColorRole::Muted,
        Ink::Note => tk::ColorRole::Foreground,
        Ink::Chord => tk::ColorRole::AccentHover,
        Ink::Section => tk::ColorRole::Warn,
        Ink::Faint => tk::ColorRole::Faint,
    })
}

/// The ink of the note under the cursor and of the one sounding.
pub fn mark_selected() -> Hsla {
    theme::color(tk::ColorRole::Accent)
}

pub fn mark_sounding() -> Hsla {
    theme::color(tk::ColorRole::Ok)
}

fn op_y(op: &Op) -> f32 {
    match op {
        Op::Line { a, .. } | Op::Tie { a, .. } => a.1,
        Op::Head { c, .. } | Op::Dot { c, .. } => c.1,
        Op::Rect { y, .. } => *y,
        Op::Poly { pts, .. } => pts.first().map_or(0.0, |p| p.1),
        Op::Text { at, .. } => at.1,
    }
}

/// Paint `sheet` scaled to the width of `bounds`; events in `marks` take the mark's ink. Only what
/// falls inside the current content mask (a scrolled area) is drawn.
pub fn paint_sheet(
    sheet: &Sheet,
    bounds: Bounds<Pixels>,
    marks: &[(u32, Hsla)],
    window: &mut Window,
    cx: &mut App,
) {
    if sheet.width <= 0.0 {
        return;
    }
    let k = f32::from(bounds.size.width) / sheet.width;
    let o = bounds.origin;
    let p = |(x, y): (f32, f32)| point(o.x + px(x * k), o.y + px(y * k));
    let color = |ev: Option<u32>, base: Ink| {
        ev.and_then(|e| marks.iter().find(|(m, _)| *m == e).map(|(_, c)| *c))
            .unwrap_or_else(|| ink(base))
    };
    let mask = window.content_mask().bounds;
    let (vis_top, vis_bottom) = (
        (f32::from(mask.top() - o.y)) / k - 6.0 * S,
        (f32::from(mask.bottom() - o.y)) / k + 6.0 * S,
    );
    let stroke = |window: &mut Window, pts: &[(f32, f32)], w: f32, c: Hsla| {
        let mut path = PathBuilder::stroke(px((w * k).max(0.5)));
        path.move_to(p(pts[0]));
        for q in &pts[1..] {
            path.line_to(p(*q));
        }
        if let Ok(path) = path.build() {
            window.paint_path(path, c);
        }
    };
    let f = tk::font(tk::TypeRole::UiSmall);
    for op in &sheet.ops {
        let y = op_y(op);
        if y < vis_top || y > vis_bottom {
            continue;
        }
        match op {
            Op::Line {
                a,
                b,
                w,
                ink: i,
                ev,
            } => {
                let c = color(*ev, *i);
                if a.0 == b.0 || a.1 == b.1 {
                    let h = w / 2.0;
                    let (x0, x1) = (a.0.min(b.0), a.0.max(b.0));
                    let (y0, y1) = (a.1.min(b.1), a.1.max(b.1));
                    let r = if a.0 == b.0 {
                        Bounds::from_corners(p((x0 - h, y0)), p((x0 + h, y1)))
                    } else {
                        Bounds::from_corners(p((x0, y0 - h)), p((x1, y0 + h)))
                    };
                    window.paint_quad(fill(r, c));
                } else {
                    stroke(window, &[*a, *b], *w, c);
                }
            }
            Op::Head { c: ctr, filled, ev } => {
                let col = color(Some(*ev), Ink::Note);
                let r = Bounds::from_corners(
                    p((ctr.0 - 0.65 * S, ctr.1 - 0.5 * S)),
                    p((ctr.0 + 0.65 * S, ctr.1 + 0.5 * S)),
                );
                let round = Corners::all(px(0.5 * S * k));
                if *filled {
                    window.paint_quad(quad(
                        r,
                        round,
                        col,
                        Edges::default(),
                        col,
                        BorderStyle::Solid,
                    ));
                } else {
                    window.paint_quad(quad(
                        r,
                        round,
                        transparent_black(),
                        Edges::all(px((0.18 * S * k).max(0.5))),
                        col,
                        BorderStyle::Solid,
                    ));
                }
            }
            Op::Rect {
                x,
                y,
                w,
                h,
                ink: i,
                ev,
            } => window.paint_quad(fill(
                Bounds::from_corners(p((*x, *y)), p((x + w, y + h))),
                color(*ev, *i),
            )),
            Op::Dot {
                c: ctr,
                r,
                ink: i,
                ev,
            } => {
                let b = Bounds::from_corners(p((ctr.0 - r, ctr.1 - r)), p((ctr.0 + r, ctr.1 + r)));
                window.paint_quad(fill(b, color(*ev, *i)).corner_radii(px(r * k)));
            }
            Op::Poly { pts, w, ink: i, ev } if pts.len() > 1 => {
                stroke(window, pts, *w, color(*ev, *i))
            }
            Op::Poly { .. } => {}
            Op::Tie { a, b, up, ev } => {
                let lift =
                    if *up { -1.0 } else { 1.0 } * (0.8 * S + 0.05 * (b.0 - a.0)).min(2.0 * S);
                let ctrl = ((a.0 + b.0) / 2.0, a.1 + lift);
                let mut path = PathBuilder::stroke(px((0.16 * S * k).max(0.5)));
                path.move_to(p(*a));
                path.curve_to(p(*b), p(ctrl));
                if let Ok(path) = path.build() {
                    window.paint_path(path, color(Some(*ev), Ink::Note));
                }
            }
            Op::Text {
                at,
                text,
                size,
                ink: i,
                bold,
                ev,
            } => {
                let size = px(size * k);
                if size < px(4.0) || text.is_empty() {
                    continue;
                }
                let font = Font {
                    weight: if *bold {
                        FontWeight::BOLD
                    } else {
                        FontWeight(f32::from(f.weight))
                    },
                    ..gpui_kit::font(f.family)
                };
                let run = TextRun {
                    len: text.len(),
                    font,
                    color: color(*ev, *i),
                    background_color: None,
                    underline: None,
                    strikethrough: None,
                };
                let line = window.text_system().shape_line(
                    SharedString::from(text.clone()),
                    size,
                    &[run],
                    None,
                );
                let lh = size * 1.25;
                let at = p(*at);
                let _ = line.paint(
                    point(at.x, at.y - lh / 2.0),
                    lh,
                    TextAlign::Left,
                    None,
                    window,
                    cx,
                );
            }
        }
    }
}

/// A sheet painted at its element's width, which it records in design px (`width`, with the view to
/// notify when it changed, so the view lays the sheet out again) and window bounds (`bounds`, for hit
/// tests).
pub fn sheet_canvas(
    sheet: Rc<Sheet>,
    marks: Vec<(u32, Hsla)>,
    width: Option<(Rc<Cell<f32>>, EntityId)>,
    bounds: Rc<Cell<Bounds<Pixels>>>,
) -> impl IntoElement {
    canvas(
        move |b, window, cx| {
            bounds.set(b);
            if let Some((cell, view)) = &width {
                let w = f32::from(b.size.width) / f32::from(window.rem_size()) * tk::REM_PX;
                if (w - cell.get()).abs() > 0.5 {
                    cell.set(w);
                    cx.notify(*view);
                }
            }
            b
        },
        move |_, b, window, cx| paint_sheet(&sheet, b, &marks, window, cx),
    )
    .size_full()
}

/// The event a press at window position `at` lands on.
pub fn hit(sheet: &Sheet, bounds: Bounds<Pixels>, at: Point<Pixels>) -> Option<u32> {
    let w = f32::from(bounds.size.width);
    if w <= 0.0 {
        return None;
    }
    let k = w / sheet.width;
    sheet.hit((
        f32::from(at.x - bounds.origin.x) / k,
        f32::from(at.y - bounds.origin.y) / k,
    ))
}

/// The sine audition playing, with when each event sounds.
pub struct Audition {
    output: AudioOutput,
    times: Vec<(f64, f64, u32)>,
    end: f64,
}

impl Audition {
    /// Play `score`, from the bar of event `from` when given.
    pub fn start(score: &Score, from: Option<u32>) -> Result<Self, String> {
        let (samples, times) = score::audition(score);
        if samples.is_empty() || times.is_empty() {
            return Err("Nothing to play".into());
        }
        let pcm = Pcm {
            rate: score::AUDITION_RATE,
            channels: 1,
            samples: samples.into(),
            truncated: false,
        };
        let end = pcm.duration_s();
        let from_s = from.map_or(0.0, |id| score::bar_time(score, id));
        let output = AudioOutput::start(Arc::new(pcm), from_s).map_err(|e| e.to_string())?;
        Ok(Self { output, times, end })
    }

    pub fn done(&self) -> bool {
        self.output.position() >= self.end
    }

    /// Events sounding now.
    pub fn sounding(&self) -> Vec<u32> {
        let t = self.output.position();
        self.times
            .iter()
            .filter(|(a, b, _)| *a <= t && t < *b)
            .map(|x| x.2)
            .collect()
    }
}

/// The ABC file viewer: summary and audition bar, the check's problems, the sheet and the source.
pub struct AbcView {
    text: String,
    /// Byte range of each source line.
    lines: Vec<Range<usize>>,
    score: Rc<Score>,
    sheet: Rc<Sheet>,
    width: Rc<Cell<f32>>,
    bounds: Rc<Cell<Bounds<Pixels>>>,
    selected: Option<u32>,
    play: Option<Audition>,
    note: Option<String>,
    source_scroll: ScrollHandle,
}

/// A wide viewer draws the sheet larger: it is laid out at most this wide (design px) and scaled up,
/// up to [`MAX_ZOOM`].
const ZOOM_FROM: f32 = 560.0;
const MAX_ZOOM: f32 = 1.8;

/// The sheet's scale in a viewer `width` design px wide.
fn zoom(width: f32) -> f32 {
    (width / ZOOM_FROM).clamp(1.0, MAX_ZOOM)
}

/// Width (design px) a sheet is laid out at before its element was measured.
const FIRST_WIDTH: f32 = 480.0;
/// Problems listed above the sheet.
const SHOWN_ISSUES: usize = 3;

fn line_ranges(text: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    for l in text.split_inclusive('\n') {
        let body = l.trim_end_matches(['\n', '\r']);
        out.push(start..start + body.len());
        start += l.len();
    }
    out
}

impl AbcView {
    pub fn new(text: String) -> Self {
        let score = Rc::new(parse(&text));
        let sheet = Rc::new(score::layout(&score, FIRST_WIDTH));
        Self {
            lines: line_ranges(&text),
            text,
            score,
            sheet,
            width: Rc::new(Cell::new(FIRST_WIDTH)),
            bounds: Rc::new(Cell::new(Bounds::default())),
            selected: None,
            play: None,
            note: None,
            source_scroll: ScrollHandle::new(),
        }
    }

    /// Show new text (the file changed): parse and lay out again, keep nothing selected.
    pub fn set_text(&mut self, text: String, cx: &mut Context<Self>) {
        if text == self.text {
            return;
        }
        *self = Self {
            width: self.width.clone(),
            source_scroll: self.source_scroll.clone(),
            ..Self::new(text)
        };
        let w = self.width.get();
        self.sheet = Rc::new(score::layout(&self.score, w / zoom(w)));
        cx.notify();
    }

    fn select(&mut self, id: Option<u32>, cx: &mut Context<Self>) {
        self.selected = id;
        if let Some(e) = id.and_then(|id| self.score.event(id)) {
            let line = self
                .lines
                .iter()
                .position(|r| r.end >= e.src.start)
                .unwrap_or(0);
            self.source_scroll.scroll_to_item(line);
        }
        cx.notify();
    }

    fn toggle_play(&mut self, cx: &mut Context<Self>) {
        self.note = None;
        if self.play.take().is_none() {
            match Audition::start(&self.score, self.selected) {
                Ok(a) => self.play = Some(a),
                Err(e) => self.note = Some(e),
            }
        }
        cx.notify();
    }

    fn toolbar(&self, cx: &mut Context<Self>) -> Div {
        let playing = self.play.is_some();
        let (glyph, glyph_ink) = if playing {
            (Icon::Stop, tk::ColorRole::OnAccent)
        } else {
            (Icon::Play, tk::ColorRole::Foreground)
        };
        let errors = self.score.errors();
        let warnings = self.score.issues.len() - errors;
        let status = match (errors, warnings, &self.note) {
            (_, _, Some(n)) => Some((n.clone(), tk::ColorRole::Warn)),
            (0, 0, _) => None,
            (0, w, _) => Some((
                format!("{w} warning{}", if w == 1 { "" } else { "s" }),
                tk::ColorRole::Warn,
            )),
            (e, _, _) => Some((
                format!("{e} problem{}", if e == 1 { "" } else { "s" }),
                tk::ColorRole::Error,
            )),
        };
        div()
            .w_full()
            .flex_none()
            .flex()
            .items_center()
            .gap(theme::rem_space(tk::Space::Xs))
            .child(
                button("abc-play", playing)
                    .child(icon_rem(glyph, tk::Size::IconSmall, glyph_ink))
                    .on_click(cx.listener(|v, _: &ClickEvent, _, cx| {
                        cx.stop_propagation();
                        v.toggle_play(cx)
                    })),
            )
            .child(
                label(self.score.summary(), tk::ColorRole::Muted)
                    .flex_1()
                    .min_w_0()
                    .truncate(),
            )
            .children(status.map(|(t, role)| label(t, role).flex_none()))
    }

    fn issues(&self, cx: &mut Context<Self>) -> Div {
        let mut list = div().w_full().flex_none().flex().flex_col();
        for (i, issue) in self.score.issues.iter().take(SHOWN_ISSUES).enumerate() {
            let role = if issue.error {
                tk::ColorRole::Error
            } else {
                tk::ColorRole::Warn
            };
            let at = issue.src.start;
            list = list.child(
                div()
                    .id(("abc-issue", i))
                    .w_full()
                    .type_role_rem(tk::TypeRole::UiSmall)
                    .text_color(theme::color(role))
                    .truncate()
                    .cursor_pointer()
                    .child(issue.message.clone())
                    .on_click(cx.listener(move |v, _: &ClickEvent, _, cx| {
                        cx.stop_propagation();
                        let id = v.score.events.iter().enumerate().find_map(|(k, r)| {
                            let e = &v.score.voices[r.voice].bars[r.bar].events[r.index];
                            (e.src.end >= at).then_some(k as u32)
                        });
                        v.select(id, cx);
                    })),
            );
        }
        let more = self.score.issues.len().saturating_sub(SHOWN_ISSUES);
        if more > 0 {
            list = list.child(label(format!("\u{2026} {more} more"), tk::ColorRole::Faint));
        }
        list
    }

    fn source(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let selected = self
            .selected
            .and_then(|id| self.score.event(id))
            .map(|e| e.src.clone());
        let entity = cx.entity().downgrade();
        let mut col = div()
            .id("abc-source")
            .track_scroll(&self.source_scroll)
            .w_full()
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .p(theme::rem_space(tk::Space::Xs))
            .flex()
            .flex_col()
            .type_role_rem(tk::TypeRole::Value)
            .text_color(theme::color(tk::ColorRole::Foreground));
        let mark = HighlightStyle {
            background_color: Some(mark_selected().opacity(0.45)),
            ..HighlightStyle::default()
        };
        let bad = HighlightStyle {
            color: Some(theme::color(tk::ColorRole::Error)),
            underline: Some(UnderlineStyle {
                thickness: px(1.0),
                color: Some(theme::color(tk::ColorRole::Error)),
                wavy: false,
            }),
            ..HighlightStyle::default()
        };
        for (n, r) in self.lines.iter().enumerate() {
            let text = &self.text[r.clone()];
            let clip = |s: &Range<usize>| -> Option<Range<usize>> {
                let (a, b) = (s.start.max(r.start), s.end.min(r.end));
                (a < b).then(|| a - r.start..b - r.start)
            };
            let mut highs: Vec<(Range<usize>, HighlightStyle)> = Vec::new();
            for issue in self.score.issues.iter().filter(|i| i.error) {
                if let Some(c) = clip(&issue.src) {
                    highs.push((c, bad));
                }
            }
            if let Some(c) = selected.as_ref().and_then(clip) {
                highs.retain(|(h, _)| h.end <= c.start || h.start >= c.end);
                highs.push((c, mark));
            }
            highs.sort_by_key(|(h, _)| h.start);
            let mut last = 0;
            highs.retain(|(h, _)| {
                let keep = h.start >= last;
                if keep {
                    last = h.end;
                }
                keep
            });
            // Notes on this line, clickable.
            let notes: Vec<(Range<usize>, u32)> = self
                .score
                .events
                .iter()
                .enumerate()
                .filter_map(|(k, er)| {
                    let e = &self.score.voices[er.voice].bars[er.bar].events[er.index];
                    clip(&e.src).map(|c| (c, k as u32))
                })
                .collect();
            let shown: SharedString = if text.is_empty() {
                " ".into()
            } else {
                text.to_owned().into()
            };
            let styled = StyledText::new(shown).with_highlights(highs);
            let ids: Vec<u32> = notes.iter().map(|(_, id)| *id).collect();
            let ranges: Vec<Range<usize>> = notes.into_iter().map(|(r, _)| r).collect();
            let entity = entity.clone();
            col = col.child(div().flex_none().whitespace_nowrap().child(
                InteractiveText::new(("abc-line", n), styled).on_click(ranges, move |ix, _, cx| {
                    let id = ids.get(ix).copied();
                    entity.update(cx, |v, cx| v.select(id, cx)).ok();
                }),
            ));
        }
        col
    }
}

impl Render for AbcView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let w = self.width.get();
        let z = zoom(w);
        if (w / z - self.sheet.width).abs() > 0.5 && w > 0.0 {
            self.sheet = Rc::new(score::layout(&self.score, w / z));
        }
        let mut marks: Vec<(u32, Hsla)> = self
            .selected
            .map(|id| (id, mark_selected()))
            .into_iter()
            .collect();
        if let Some(p) = &self.play {
            if p.done() {
                self.play = None;
            } else {
                marks.extend(p.sounding().into_iter().map(|id| (id, mark_sounding())));
                window.request_animation_frame();
            }
        }
        let sheet = self.sheet.clone();
        let sheet_area = div()
            .id("abc-sheet")
            .w_full()
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .rounded(theme::rem_radius(tk::Radius::Small))
            .bg(theme::color(tk::ColorRole::Surface))
            .child(
                div()
                    .w_full()
                    .h(theme::rem_of(sheet.height * z))
                    .child(sheet_canvas(
                        sheet.clone(),
                        marks,
                        Some((self.width.clone(), cx.entity_id())),
                        self.bounds.clone(),
                    )),
            )
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |v, e: &MouseDownEvent, _, cx| {
                    let id = hit(&v.sheet, v.bounds.get(), e.position);
                    v.select(id, cx);
                    cx.stop_propagation();
                }),
            );
        div()
            .size_full()
            .p(theme::rem_space(tk::Space::Xs))
            .flex()
            .flex_col()
            .gap(theme::rem_space(tk::Space::Xs))
            .child(self.toolbar(cx))
            .child(self.issues(cx))
            .child(sheet_area)
            .child(
                div()
                    .w_full()
                    .h(theme::rem_of(source_pane_height(self.lines.len())))
                    .flex_none()
                    .flex()
                    .flex_col()
                    .rounded(theme::rem_radius(tk::Radius::Small))
                    .bg(theme::color(tk::ColorRole::Field))
                    .child(self.source(cx)),
            )
    }
}

thread_local! {
    /// One viewer per (still viewer, file): the same file in a node card and in the dock keeps two
    /// views, each measuring its own width.
    static VIEWS: RefCell<HashMap<(EntityId, PathBuf), Entity<AbcView>>> = RefCell::default();
}

/// Views kept before the oldest are dropped.
const MAX_VIEWS: usize = 64;

/// Source lines the viewer shows before its source pane scrolls.
const SOURCE_LINES: usize = 10;

fn source_pane_height(lines: usize) -> f32 {
    lines.clamp(1, SOURCE_LINES) as f32 * tk::font(tk::TypeRole::Value).line_height
        + 2.0 * tk::space(tk::Space::Xs)
}

thread_local! {
    static HEIGHTS: RefCell<Option<(String, f32, f32)>> = const { RefCell::new(None) };
}

/// The viewer's height for an ABC file at `width` (design px): the whole sheet and up to ten source
/// lines, within the layout's height limit.
pub(super) fn preferred_height(
    item: &super::item::Item,
    layout: &super::item::StillLayout,
    width: f32,
) -> f32 {
    let limit = if layout.dock {
        f32::MAX
    } else {
        layout.max_height
    };
    let super::item::Full::Text(t) = &item.full else {
        return (48.0 * S).min(limit);
    };
    let text = t.lines.join("\n");
    let cached = HEIGHTS.with(|h| {
        h.borrow()
            .as_ref()
            .filter(|(s, w, _)| *s == text && (*w - width).abs() < 0.5)
            .map(|c| c.2)
    });
    let height = cached.unwrap_or_else(|| {
        let pad = tk::space(tk::Space::Xs);
        let score = parse(&text);
        let inner = width - 2.0 * pad;
        let sheet = score::layout(&score, inner / zoom(inner));
        let issues = score.issues.len().min(SHOWN_ISSUES + 1) as f32
            * tk::font(tk::TypeRole::UiSmall).line_height;
        let h = 2.0 * pad
            + tk::size(tk::Size::NodeControl)
            + 3.0 * pad
            + issues
            + sheet.height * zoom(inner)
            + source_pane_height(t.lines.len());
        HEIGHTS.with(|c| *c.borrow_mut() = Some((text, width, h)));
        h
    });
    height.min(limit)
}

/// The still viewer's body for an ABC file whose text (its first lines) is `lines`.
pub fn body<V: 'static>(
    source: &MediaSource,
    lines: &[String],
    height: f32,
    cx: &mut Context<V>,
) -> Div {
    let text = lines.join("\n");
    let key = (cx.entity_id(), source.path.clone());
    let view = VIEWS.with(|m| m.borrow().get(&key).cloned());
    let view = match view {
        Some(v) => {
            v.update(cx, |v, cx| v.set_text(text, cx));
            v
        }
        None => {
            let v = cx.new(|_| AbcView::new(text));
            VIEWS.with(|m| {
                let mut m = m.borrow_mut();
                if m.len() >= MAX_VIEWS {
                    m.clear();
                }
                m.insert(key, v.clone());
            });
            v
        }
    };
    div()
        .w_full()
        .h(theme::rem_of(height))
        .flex_none()
        .overflow_hidden()
        .rounded(theme::rem_radius(tk::Radius::Small))
        .bg(theme::color(tk::ColorRole::SurfaceSunken))
        .child(view)
}
