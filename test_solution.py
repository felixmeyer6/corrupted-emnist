"""Small deterministic tests without the course archive."""
import unittest
import numpy as np
from emnist.detect import signatures, find_boxes
from emnist.recover import pairs, uniform_match, noisy_match
from emnist.evaluate import family, split, inject, thresholds
from emnist.models import features, dense_ae, conv_ae, reconstruct, errors


class DetectionTests(unittest.TestCase):
    def test_features(self):
        x = np.zeros((5, 32, 32), dtype='f')
        x[0, 5, 6] = 127.5
        x[1] = 10
        x[2, 8:12, 8:12] = 255
        x[3, ::2] = 255
        x[4, 8:15, 8:15] = 255
        x[4, 7:16, 7:16] = np.maximum(200, x[4, 7:16, 7:16])
        np.testing.assert_array_equal(features(x), np.vstack([np.eye(4), np.zeros(4)]))

    def test_family_split(self):
        keys = [i // 2 for i in range(400)]
        pool, held = split(keys, np.arange(400), n=1)
        families = {keys[i] for i in held.ravel()}
        self.assertEqual(held.shape, (7, 22))
        self.assertEqual(len(families), held.size)
        self.assertFalse(families & {keys[i] for i in pool})

    def test_edge_error(self):
        # A constant reconstruction misses the rectangle but has no edges itself.
        model = dense_ae()
        for parameter in model.parameters():
            parameter.detach().zero_()
        x = np.zeros((2, 32, 32), dtype='f')
        x[1, 5:8, 5:8] = 255
        loss, edge = errors(model, x).T
        np.testing.assert_allclose(loss[0], loss[1])
        np.testing.assert_allclose(edge, [0, 1])

    def test_rounding(self):
        a = np.zeros((3, 32, 32), dtype='f')
        for hard in (True, False):
            q = inject(a, a+255, np.random.default_rng(2), hard)
            self.assertEqual(q['blend'][0, 0, 0], 128 if hard else 127.5)
            self.assertEqual(q['box'].shape, a.shape)

    def test_thresholds(self):
        scores = np.array([[1., 0.], [2., 0.], [3., 1.], [4., 1.]])
        cuts = thresholds(scores, np.array([0, 0, 1, 1]))
        np.testing.assert_allclose(cuts, [2.5, .5])

    def test_autoencoders(self):
        x = np.zeros((2, 32, 32), dtype='f')
        for model in (dense_ae(), conv_ae()):
            result = reconstruct(model, x)
            self.assertEqual(result.shape, x.shape)
            self.assertTrue(((0 <= result) & (result <= 255)).all())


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
