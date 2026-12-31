//! A streamed sound in the player: what each piece costs, and what is heard when pieces come late.

use std::{cell::RefCell, rc::Rc, sync::Arc, time::Duration};

use gpui_kit::{AppContext as _, Entity, TestAppContext};

use super::decode::decode_file;
use super::loudness::Loudness;
use super::player::{AudioLayout, AudioPlayer, AudioState};
use super::summary::Summary;
use super::volume::{Volume, set_level, toggle_mute};
use crate::media::MediaEvent;

const RATE: u32 = 48_000;

fn player(cx: &mut TestAppContext) -> Entity<AudioPlayer> {
    cx.new(|cx| {
        let mut player = AudioPlayer::new(AudioLayout::node_body(), cx);
        player.begin_stream(RATE, 2, cx);
        player
    })
}

/// `frames` stereo frames that all differ from silence.
fn piece(frames: usize) -> Vec<f32> {
    vec![0.25; frames * 2]
}

/// While the output plays the sound and so holds it, a piece writes its own samples and no others.
#[gpui_kit::test]
fn a_piece_costs_its_own_length_while_the_sound_plays(cx: &mut TestAppContext) {
    let player = player(cx);
    let more = piece(RATE as usize / 5);
    player.update(cx, |p, cx| {
        p.push_stream(&more, 2, cx);
        p.play(cx);
        for n in 0..40 {
            let before = p.pcm().cloned().expect("a sound");
            p.push_stream(&more, 2, cx);
            let now = p.pcm().cloned().expect("a sound");
            assert_eq!(
                now.samples_not_shared_with(&before),
                more.len(),
                "piece {n}"
            );
            assert!(Arc::strong_count(&now) > 1, "the output plays it");
        }
        p.pause(cx);
    });
}

/// Lets the output (which plays in real time) and the timers of the app go on.
fn wait(ms: u64, cx: &mut TestAppContext) {
    for _ in 0..ms / 20 {
        std::thread::sleep(Duration::from_millis(20));
        cx.executor().advance_clock(Duration::from_millis(20));
        cx.run_until_parked();
    }
}

fn at(player: &Entity<AudioPlayer>, cx: &mut TestAppContext) -> (AudioState, f64) {
    player.read_with(cx, |p, _| (p.state(), p.position()))
}

/// A live take: it starts by itself once a second is there, out of view and with nothing drawn; it stands still at the end
/// of what came, goes on with the next pieces, and says how far it was heard.
#[gpui_kit::test]
fn a_live_take_plays_by_itself_and_tells_how_far(cx: &mut TestAppContext) {
    let player = player(cx);
    let heard = Rc::new(RefCell::new(Vec::new()));
    let told = heard.clone();
    let _events = cx.update(|cx| {
        cx.subscribe(&player, move |_, event: &MediaEvent, _| {
            if let MediaEvent::Heard { position, playing } = event {
                told.borrow_mut().push((*position, *playing));
            }
        })
    });
    let half = piece(RATE as usize / 2);
    player.update(cx, |p, cx| {
        p.set_live(cx);
        p.push_stream(&half, 2, cx);
        p.set_visible(false, cx);
    });
    wait(200, cx);
    assert_eq!(at(&player, cx), (AudioState::Playing, 0.0), "half a second is not enough to start");
    assert_eq!(heard.borrow().as_slice(), [(0.0, false)]);

    player.update(cx, |p, cx| p.push_stream(&half, 2, cx));
    wait(400, cx);
    let (_, position) = at(&player, cx);
    assert!((0.2..0.9).contains(&position), "{position}");
    wait(1_200, cx);
    assert_eq!(at(&player, cx), (AudioState::Playing, 1.0), "it stands at the end of what came");
    assert_eq!(heard.borrow().last(), Some(&(1.0, false)));

    player.update(cx, |p, cx| p.push_stream(&half, 2, cx));
    wait(200, cx);
    assert_eq!(at(&player, cx).1, 1.0, "until a second is ahead again");
    player.update(cx, |p, cx| {
        p.push_stream(&half, 2, cx);
        p.end_stream(false, cx);
    });
    wait(300, cx);
    let (_, position) = at(&player, cx);
    assert!((1.1..1.7).contains(&position), "it goes on from there: {position}");
    wait(1_200, cx);
    assert_eq!(at(&player, cx).0, AudioState::Ended);
    let heard = heard.borrow();
    assert!(heard.iter().any(|(_, playing)| *playing));
    assert!(heard.windows(2).all(|w| w[0].0 <= w[1].0), "{heard:?}");
}

/// Every other streamed sound waits for Play, pauses out of view, and starts with whatever is there.
#[gpui_kit::test]
fn a_streamed_sound_waits_for_play_and_pauses_out_of_view(cx: &mut TestAppContext) {
    let player = player(cx);
    player.update(cx, |p, cx| p.push_stream(&piece(RATE as usize / 5), 2, cx));
    wait(100, cx);
    assert_eq!(at(&player, cx), (AudioState::Ready, 0.0));
    player.update(cx, |p, cx| p.play(cx));
    wait(500, cx);
    assert_eq!(at(&player, cx), (AudioState::Playing, 0.2), "it has played all there was, and waits");
    player.update(cx, |p, cx| p.set_visible(false, cx));
    assert_eq!(at(&player, cx).0, AudioState::Paused);
    player.update(cx, |p, cx| {
        p.push_stream(&piece(RATE as usize), 2, cx);
        p.set_visible(true, cx);
    });
    wait(200, cx);
    let (state, position) = at(&player, cx);
    assert!(state == AudioState::Playing && position > 0.25, "{position}");
}

/// The file of the finished sound takes the place of the stream: it goes on where the stream was.
#[gpui_kit::test]
fn the_file_takes_the_streams_place_while_it_plays(cx: &mut TestAppContext) {
    let player = player(cx);
    let more = piece(RATE as usize);
    let file = std::env::temp_dir().join(format!("graft-take-{}.wav", std::process::id()));
    player.update(cx, |p, cx| {
        p.push_stream(&more, 2, cx);
        p.play(cx);
        p.push_stream(&more, 2, cx);
        p.end_stream(false, cx);
        std::fs::write(&file, p.pcm().expect("a sound").to_wav()).expect("a file");
        assert!(p.is_streaming() && !p.can_save_take());
    });
    wait(200, cx);
    let before = at(&player, cx).1;
    // The worker that decodes does not run in a test: its answer is given here.
    player.update(cx, |p, cx| {
        p.set_source(&file, cx);
        assert_eq!(p.state(), AudioState::Playing, "it plays on while the file is read");
        let pcm = decode_file(&file).expect("a sound");
        let (summary, loudness) = (Summary::build(&pcm), Loudness::measure(&pcm));
        p.on_decoded(0, Ok((Arc::new(pcm), Arc::new(summary), Arc::new(loudness))), cx);
    });
    wait(100, cx);
    let (state, position) = at(&player, cx);
    std::fs::remove_file(&file).ok();
    player.read_with(cx, |p, _| {
        assert!(!p.is_streaming() && !p.growing() && !p.can_save_take());
        assert_eq!(p.duration(), 2.0);
    });
    assert_eq!(state, AudioState::Playing);
    assert!(position > before && position < 2.0, "{before} then {position}");
}

/// A run that left no file: what was heard can be saved, and the file holds every sample.
#[gpui_kit::test]
fn a_take_without_a_file_can_be_saved(cx: &mut TestAppContext) {
    let player = player(cx);
    player.update(cx, |p, cx| {
        p.end_stream(true, cx);
        assert!(!p.can_save_take(), "nothing was heard");
        p.begin_stream(RATE, 2, cx);
        p.push_stream(&piece(4_800), 2, cx);
        assert!(!p.can_save_take(), "it still comes");
        p.end_stream(true, cx);
        assert!(p.can_save_take());
        let wav = p.pcm().expect("a sound").to_wav();
        assert_eq!(wav.len(), 44 + 4_800 * 4);
        assert_eq!((&wav[..4], &wav[8..16], &wav[36..40]), (&b"RIFF"[..], &b"WAVEfmt "[..], &b"data"[..]));
        assert_eq!(wav[24..28], RATE.to_le_bytes());
        assert!(wav[44..].as_chunks::<2>().0.iter().all(|s| i16::from_le_bytes(*s) == 8_191));
    });
}

#[gpui_kit::test]
fn the_volume_is_one_for_every_player(cx: &mut TestAppContext) {
    let _player = player(cx);
    cx.update(|cx| {
        set_level(0.5, cx);
        assert_eq!(cx.global::<Volume>().linear(), 0.25);
        toggle_mute(cx);
        assert_eq!(cx.global::<Volume>().linear(), 0.0);
        toggle_mute(cx);
        assert_eq!(cx.global::<Volume>().linear(), 0.25);
        set_level(0.0, cx);
        toggle_mute(cx);
        assert_eq!(cx.global::<Volume>().linear(), 1.0, "unmuting is always heard");
    });
}
