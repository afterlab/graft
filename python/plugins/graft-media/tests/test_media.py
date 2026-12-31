"""Media helpers, all but one without ffmpeg or a file: subtitle text and cues, the plan of a chunked render and the mux command.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-media/tests`."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import graft as g
import torch

from graft_media import chunks, video_formats, video_io
from graft_media.subtitles import formats, nodes

SRT = """1
00:00:01,000 --> 00:00:02,500
Hello <i>there</i>

2
00:01:00,250 --> 01:00:03,000
Second
line
"""

VTT = """WEBVTT

NOTE a comment

intro
00:01.500 --> 00:03.000 align:start
First &amp; <b>last</b>
"""


class Subtitles(unittest.TestCase):
    def test_srt_is_read_with_its_markup_dropped_and_hours_counted(self):
        cues = formats.parse(SRT)
        self.assertEqual(cues, [{"start": 1.0, "end": 2.5, "text": "Hello there"}, {"start": 60.25, "end": 3603.0, "text": "Second\nline"}])

    def test_webvtt_is_read_without_notes_ids_and_settings(self):
        self.assertEqual(formats.parse(VTT), [{"start": 1.5, "end": 3.0, "text": "First &amp; last"}])

    def test_a_cue_that_ends_before_it_starts_ends_where_it_starts(self):
        [cue] = formats.parse("00:00:05,000 --> 00:00:04,000\nx\n")
        self.assertEqual((cue["start"], cue["end"]), (5.0, 5.0))

    def test_a_time_line_that_cannot_be_read_is_named(self):
        with self.assertRaisesRegex(formats.SubtitleError, "cannot read the time line"):
            formats.parse("1\n00:00:01 --> later\ntext\n")

    def test_cues_written_as_srt_or_webvtt_read_back_the_same(self):
        cues = formats.parse(SRT)
        for fmt in ("srt", "vtt"):
            with self.subTest(fmt=fmt):
                text = formats.format_cues(cues, fmt)
                self.assertEqual(text.startswith("WEBVTT"), fmt == "vtt")
                self.assertEqual(formats.parse(text), cues)

    def test_webvtt_escapes_what_could_be_taken_for_markup_and_empty_cues_are_skipped(self):
        text = formats.format_cues([{"start": 0, "end": 1, "text": "a < b & c"}, {"start": 1, "end": 2, "text": "  "}], "vtt")
        self.assertIn("a &lt; b &amp; c", text)
        self.assertEqual(text.count("-->"), 1)
        with self.assertRaisesRegex(formats.SubtitleError, "srt or vtt"):
            formats.format_cues([], "ass")

    def test_cues_travel_as_json_and_a_subtitle_text_is_accepted_in_its_place(self):
        cues = [{"start": 0.0, "end": 1.0, "text": "x", "words": [{"start": 0.0, "end": 1.0, "text": "x"}]}]
        self.assertEqual(formats.loads(formats.dumps(cues)), cues)
        self.assertEqual(formats.loads(json.dumps({"segments": cues}))[0]["text"], "x")
        self.assertEqual(formats.loads(SRT)[0]["text"], "Hello there")

    def test_bad_subtitle_text_is_refused_with_the_reason(self):
        for text, message in (("  ", "empty"), ("[1, 2", "not valid JSON"), ("{}", "list of cues"), ('[{"start": "a", "end": 1, "text": "x"}]', "cue 1")):
            with self.subTest(text=text), self.assertRaisesRegex(formats.SubtitleError, message):
                formats.loads(text)

    def test_shifting_drops_what_ends_before_zero_and_never_starts_before_it(self):
        cues = [{"start": 0.0, "end": 1.0, "text": "gone"}, {"start": 1.0, "end": 3.0, "text": "cut", "words": [{"start": 1.0, "end": 2.0, "text": "cut"}]}]
        out = formats.shift(cues, -1.5)
        self.assertEqual([c["text"] for c in out], ["cut"])
        self.assertEqual((out[0]["start"], out[0]["end"]), (0.0, 1.5))
        self.assertEqual(out[0]["words"][0], {"start": 0.0, "end": 0.5, "text": "cut"})


class Frames(unittest.TestCase):
    def test_frames_kept_as_bytes_are_written_as_they_are(self):
        floats = torch.tensor([0.0, 1 / 255, 0.5, 1.0]).reshape(1, 2, 2, 1).repeat(1, 1, 1, 3)
        as_bytes = video_io.to_uint8(floats)
        self.assertEqual(as_bytes[0, :, :, 0].tolist(), [[0, 1], [128, 255]])
        self.assertTrue((video_io.to_uint8(torch.from_numpy(as_bytes)) == as_bytes).all())

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_an_odd_side_gets_a_copy_of_its_last_line_not_a_black_one(self):
        ctx = mock.Mock(check_cancelled=lambda: None, cancelled=False)
        clip = torch.full((2, 33, 47, 3), 0.8)
        with tempfile.TemporaryDirectory() as tmp:
            mp4, mov = Path(tmp) / "clip.mp4", Path(tmp) / "clip.mov"
            video_io.encode(ctx, clip, 8.0, mp4, chosen=video_io.choose("mp4", "auto"), crf=10)
            video_formats.encode_ext(ctx, clip, 8.0, mov, video_formats.Options(format="prores", prores_profile="hq"))
            for path, size in ((mp4, (34, 48)), (mov, (33, 48))):
                raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                                     capture_output=True, check=True).stdout
                picture = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(size).int()
                self.assertLess(int(picture.max() - picture.min()), 6, path.name)


class Chunks(unittest.TestCase):
    def test_pieces_cover_every_frame_once_and_lead_in_with_the_overlap(self):
        pieces = chunks.plan_pieces(10, 4, 1)
        self.assertEqual([(p.start, p.end, p.lead) for p in pieces], [(0, 4, 0), (3, 8, 1), (7, 10, 1)])
        own = [i for p in pieces for i in range(p.start + p.lead, p.end)]
        self.assertEqual(own, list(range(10)))

    def test_no_overlap_is_plain_slicing_and_no_frames_is_no_pieces(self):
        self.assertEqual([(p.start, p.end) for p in chunks.plan_pieces(5, 2, 0)], [(0, 2), (2, 4), (4, 5)])
        self.assertEqual(chunks.plan_pieces(0, 2, 0), [])

    def test_a_size_or_overlap_that_cannot_work_is_refused(self):
        with self.assertRaisesRegex(g.UserError, "at least 1"):
            chunks.plan_pieces(10, 0, 0)
        with self.assertRaisesRegex(g.UserError, "between 0 and chunk_frames - 1 \\(3\\), got 4"):
            chunks.plan_pieces(10, 4, 4)

    def test_segment_names_and_markers_sort_by_index(self):
        self.assertLess(chunks.segment_name(2, "mp4"), chunks.segment_name(10, "mp4"))
        self.assertTrue(chunks.segment_name(3, "mp4").endswith(".mp4"))


class Mux(unittest.TestCase):
    def setUp(self):
        # The command is built for an ffmpeg that need not be installed here.
        patch = mock.patch.object(nodes.ff, "find", lambda tool: tool)
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_container_is_the_choice_or_the_source_s_own(self):
        self.assertEqual(nodes.pick_container("mkv", Path("clip.mp4")), "mkv")
        for name, container in (("a.MP4", "mp4"), ("a.mov", "mp4"), ("a.webm", "webm"), ("a.avi", "mkv")):
            self.assertEqual(nodes.pick_container("auto", Path(name)), container)

    def test_the_command_copies_picture_and_sound_and_adds_one_default_subtitle_track(self):
        args = nodes.mux_args("in.mp4", "subs.srt", "out.mp4", "mp4", "deu", "Deutsch")
        self.assertIn("mov_text", args)
        self.assertEqual(args[args.index("-c:v") + 1], "copy")
        self.assertEqual(args[args.index("-c:a") + 1], "copy")
        self.assertIn("language=deu", args)
        self.assertIn("title=Deutsch", args)
        self.assertEqual(args[-1], "out.mp4")
        self.assertNotIn("title=", " ".join(nodes.mux_args("in.mp4", "subs.srt", "out.mkv", "mkv", "eng", "")))
        self.assertIn("webvtt", nodes.mux_args("a", "b", "c", "webm", "eng", ""))


class Values(unittest.TestCase):
    """A tool that changes the frames or the sound keeps what it does not change."""

    def clip(self, frames: int = 4) -> g.VideoValue:
        import torch

        return g.VideoValue(frames=torch.zeros(frames, 8, 8, 3), fps=30000 / 1001, fps_num=30000, fps_den=1001,
                            audio=g.AudioValue(waveform=torch.zeros(1, 2, 400 * frames), sample_rate=12000, labels=["left", "right"]))

    def test_video_tools_keep_the_exact_rate_and_the_channel_names(self):
        from graft_media.edit import ops

        video = self.clip()
        for name, out in (("trim", ops.trim(video, 0, 2, "frames")), ("concat", ops.concat([video, self.clip()], 0, "crop")),
                          ("reverse", ops.reverse(video)), ("speed", ops.change_speed(video, 2.0, False, "stretch"))):
            with self.subTest(tool=name):
                self.assertEqual((out.fps_num, out.fps_den), (30000, 1001))
                self.assertEqual(out.audio.labels, ["left", "right"])

    def test_a_new_rate_is_not_the_old_fraction(self):
        from graft_media.edit import ops

        out = ops.with_frames(self.clip(), self.clip().frames, fps=24.0)
        self.assertEqual((out.fps, out.fps_num, out.fps_den), (24.0, None, None))

    def test_audio_tools_keep_the_channel_names(self):
        from types import SimpleNamespace

        from graft_media import audio_edit_nodes as audio

        out = audio.gain(SimpleNamespace(), audio=self.clip().audio, gain_db=-6.0)["audio"]
        self.assertEqual(out.labels, ["left", "right"])


if __name__ == "__main__":
    unittest.main()
