"""Small deterministic tests without the course archive or decoder download."""
import unittest
import numpy as np
from emnist.detect import signatures, find_boxes
from emnist.recover import pairs, uniform_match, noisy_match
from emnist.evaluate import family


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(16)
        self.bank = self.rng.integers(0, 256, (40, 1024)).astype('f')

    def test_blend(self):
        q = (self.bank[2] + self.bank[17]) / 2
        np.testing.assert_array_equal(np.sort(pairs(q[None], self.bank)), [[2, 17]])
        q[0] += .5
        np.testing.assert_array_equal(pairs(q[None], self.bank), [[-1, -1]])

    def test_clipped_noise(self):
        q = np.clip(self.bank + self.rng.normal(0, 200, self.bank.shape), 0, 255).astype('f')
        idx, gap = noisy_match(q, self.bank)
        np.testing.assert_array_equal(idx, np.arange(len(q)))
        self.assertTrue((gap > 0).all())
        q = np.minimum(self.bank + self.rng.integers(5, 95, self.bank.shape), 255)
        np.testing.assert_array_equal(uniform_match(q, self.bank), np.arange(len(q)))

    def test_rectangle_and_translation(self):
        x = self.bank.reshape(-1, 32, 32)
        x[1] = x[0]
        x[1, 5:15, 11:24] = 255
        self.assertEqual(find_boxes(x, np.arange(len(x)))[1], 0)
        x[:, :4] = 0
        self.assertEqual(family(x[0]), family(np.roll(x[0], -2, axis=0)))
        self.assertNotEqual(family(x[0]), family(x[1]))

    def test_signatures(self):
        x = np.zeros((4, 32, 32), dtype='f')
        x[:, 8:16, 8:16] = 100
        x[0] = 255-x[0]
        x[1, 10, 10] = .5
        x[2, 10, 10] = .25
        self.assertEqual(signatures(x).tolist(), ['negative','blend','gaussian','ordinary'])


if __name__ == '__main__':
    unittest.main()
