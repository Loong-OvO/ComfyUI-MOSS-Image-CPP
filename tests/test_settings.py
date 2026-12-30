"""Run with python -m unittest discover -s tests. No GPU or ComfyUI required."""
import unittest

from settings import Guidance, Hires, Sampling, size


class SettingsTests(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(Sampling().params(), dict(seed=42, steps=25, cfg=2.5,
                                                   sampler='er_sde', scheduler='simple'))
        self.assertEqual(Hires().options(1024, 1024), {})
        self.assertEqual(Guidance().options(), {})

    def test_second_pass(self):
        self.assertEqual(Hires(True).options(1024, 768)['hires'],
                         dict(width=1536, height=1152, strength=.35, steps=0))
        self.assertEqual(Hires(True, 1.25, .18, 11).options(1024, 768)['hires']['steps'], 11)
        with self.assertRaises(ValueError):
            Hires(True).options(2048, 1536)

    def test_dimensions(self):
        self.assertEqual(size(2048, 2048), (2048, 2048))
        for pair in [(512, 513), (128, 512), (4096, 1040), (4112, 512)]:
            with self.assertRaises(ValueError):
                size(*pair)

    def test_guidance(self):
        self.assertEqual(Guidance(True, '22, 24').options()['slg_layers'], [22, 24])
        for layers in ('-1', '42', '22,22', 'foo'):
            with self.assertRaises(ValueError):
                Guidance(True, layers).options()
        with self.assertRaises(ValueError):
            Guidance(True, start=.8, stop=.2).options()

    def test_unknown_scheduler(self):
        with self.assertRaises(ValueError):
            Sampling(scheduler='unknown').params()
