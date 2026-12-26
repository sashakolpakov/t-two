"""CPU-only regression checks for W32 launch order and the recorded experiments."""
import copy
from pathlib import Path
import json
import unittest
import sys

HERE = Path(__file__).resolve().parent
import check
import fusion
import prefix_tiles


class Prefix(unittest.TestCase):
    def test_schedule(self):
        # An independent lexicographic traversal includes the three ragged
        # dimensions (the last group on each axis has length two).
        from itertools import product
        side = 8
        expected = []
        for starts in product(range(0,34,side), repeat=3):
            for i,j,k in product(*(range(x, min(x+side,34)) for x in starts)):
                expected.append((34*i+j)*34+k)
        self.assertEqual(expected,prefix_tiles.permutation(side).tolist())
        self.assertEqual(sorted(expected),list(range(34**3)))
        for n in check.ORDERS:
            self.assertEqual(check.paired.configuration(n)['side'],side)

    def test_both_projections(self):
        fusion.check()

    def test_preserve_selected_pair(self):
        for n in check.ORDERS:
            data = json.loads((HERE/f'prefix-{n}.json').read_bytes())
            check.verify(data,n)
            damaged = copy.deepcopy(data)
            damaged['schedule']['side'] += 1
            with self.assertRaises(AssertionError):
                check.verify(damaged,n)
            # A replay that agrees with itself but changes the result of the
            # unchanged control must still fail the cross-session comparison.
            damaged = copy.deepcopy(data)
            for field in ('errors','replay'):
                damaged['cases'][1][field]['signed']['sha256'] = '0'*64
            with self.assertRaises(AssertionError):
                check.verify(damaged,n)
            damaged = copy.deepcopy(data)
            damaged['diagnostics']['updated']['stages_ms'][1]['fused'] = float('nan')
            with self.assertRaises(AssertionError):
                check.verify(damaged,n)


if __name__ == '__main__':
    if not __debug__:
        sys.exit('Enable assertions')
    unittest.main()
