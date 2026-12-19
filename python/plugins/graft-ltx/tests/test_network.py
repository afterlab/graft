"""LTX-2 without weights: the errors of reading a file that is not an audio-video transformer, and the renaming of the reference's
tensor names to the module's.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-ltx/tests`."""

from __future__ import annotations

import unittest

from graft_ltx.dit import network as ln


class Files(unittest.TestCase):
    def test_a_file_without_the_audio_video_tensors_is_refused_by_name(self):
        with self.assertRaisesRegex(ln.UnsupportedTransformer, "audio_patchify_proj.weight"):
            ln.config_from({})

    def test_the_marker_without_the_rest_names_what_is_missing(self):
        with self.assertRaisesRegex(ln.UnsupportedTransformer, "patchify_proj"):
            ln.config_from({ln.MARKER: (4, 4)})

    def test_reference_names_become_the_modules_names(self):
        for reference, module in (("patchify_proj.weight", "proj_in.weight"), ("audio_patchify_proj.bias", "audio_proj_in.bias"),
                                  ("adaln_single.linear.weight", "time_embed.linear.weight"),
                                  ("audio_adaln_single.linear.weight", "audio_time_embed.linear.weight"),
                                  ("transformer_blocks.0.attn1.q_norm.weight", "transformer_blocks.0.attn1.norm_q.weight"),
                                  ("video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight", "video_connector.transformer_blocks.0.attn1.to_q.weight"),
                                  ("audio_embeddings_connector.learnable_registers", "audio_connector.learnable_registers")):
            with self.subTest(reference=reference):
                self.assertEqual(ln.rename(reference), module)


if __name__ == "__main__":
    unittest.main()
