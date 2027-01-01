//! A streamed sound in the player: what each piece costs, and what is heard when pieces come late.

use std::sync::Arc;

use gpui_kit::{AppContext as _, Entity, TestAppContext};

use super::player::{AudioLayout, AudioPlayer};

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
