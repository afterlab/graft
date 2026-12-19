"""A function a plugin wrote for Graft 0.1.0 goes on working when a later 0.1.x has more to tell it."""

from __future__ import annotations

import unittest

from graft_core.callbacks import named


class Named(unittest.TestCase):
    def test_a_function_gets_the_new_arguments_it_names(self):
        def as_of_0_1_0(module, x):
            return x

        def chunked(module, x, *, chunk=0):
            return x + chunk

        def anything(module, x, **more):
            return x + sum(more.values())

        for fn, want in ((as_of_0_1_0, 1), (chunked, 9), (anything, 12)):
            with self.subTest(fn.__name__):
                self.assertEqual(fn(None, 1, **named(fn, chunk=8, later=3)), want)

    def test_every_kind_of_callable(self):
        class Codec:
            def encode(self, x, chunk=0): ...

            def __call__(self, x): ...

        def by_place(chunk, /): ...

        self.assertEqual(named(Codec().encode, chunk=8, later=3), {"chunk": 8})
        self.assertEqual(named(Codec(), chunk=8), {})
        self.assertEqual(named(by_place, chunk=8), {})  # a later argument goes by keyword only
        self.assertEqual(named(dict.fromkeys, chunk=8), {})


if __name__ == "__main__":
    unittest.main()
