import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'forecasting'))
from chronos_model import HypergraphAwareAttention


class NeighborCacheTest(unittest.TestCase):
    def test_in_place_revision(self):
        layer = HypergraphAwareAttention(8, 2).eval()
        mask = torch.eye(3)
        mask[0, 1] = mask[1, 0] = 1
        before = layer._neighbor_index(mask).clone()
        ptr = mask.data_ptr()
        mask[0, 1] = mask[1, 0] = 0
        mask[0, 2] = mask[2, 0] = 1
        self.assertEqual(ptr, mask.data_ptr())
        after = layer._neighbor_index(mask)
        expected = HypergraphAwareAttention(8, 2)._neighbor_index(mask)
        self.assertFalse(torch.equal(before, after))
        self.assertTrue(torch.equal(after, expected))

    def test_inference_tensor_without_version(self):
        layer = HypergraphAwareAttention(8, 2).eval()
        with torch.inference_mode():
            mask = torch.eye(3)
            mask[0, 1] = mask[1, 0] = 1
            before = layer._neighbor_index(mask).clone()
            mask[0, 1] = mask[1, 0] = 0
            mask[0, 2] = mask[2, 0] = 1
            after = layer._neighbor_index(mask)
            self.assertFalse(torch.equal(before, after))


if __name__ == '__main__':
    unittest.main()
