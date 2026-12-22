"""Reject malformed Y-cut accesses before any Metal dispatch."""
import re
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import strip_cyclic as strip


class CutAddresses(TestCase):
    def test_bad_front_stores(self):
        n = 1280
        for label, base in (("c2", "i"), ("csq", "dst")):
            with patch.object(strip.compact_wide, "build", strip.wm.build):
                src, plan, regions, info = strip.qm.method(n, label)
            start = src.index("kernel void front1(")
            target = re.search(rf"\by\[{base}\+0u\]=", src[start:])
            self.assertIsNotNone(target)
            for expr in ("j+0u", f"{base}+1u", f"{base}+4096u",
                         f"{base}+{487*4096}u", f"{base}+0u+1u"):
                with self.subTest(label=label, expr=expr):
                    bad = src[:start+target.start()] + f"y[{expr}]=" + src[start+target.end():]
                    result = bad, deepcopy(plan), regions, deepcopy(info)
                    with patch.object(strip.qm, "method", return_value=result):
                        with self.assertRaisesRegex(ValueError, "front1"):
                            strip.method(n, label)
