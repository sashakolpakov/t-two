"""Synthetic tests and an independent check of every constrained fit with SciPy."""
from copy import deepcopy
import unittest

import calibrate as cal


def example(x,y,t):
    return dict(case='test',method='bands',ops=1e9*x,dram_bytes=1e9*y,gpu_ms=t)


class Fits(unittest.TestCase):
    def test_units(self):
        rows=[example(x,y,3*x+2*y) for x,y in [(1,2),(3,1),(5,6)]]
        coeff=cal.fit(rows,'CD')
        self.assertAlmostEqual(coeff['C'],3)
        self.assertAlmostEqual(coeff['D'],2)
        self.assertAlmostEqual(cal.predict(coeff,example(4,5,1)),22)

    def test_nonnegative(self):
        rows=[example(x,y,4*x-y) for x,y in [(1,2),(3,1),(5,6)]]
        self.assertEqual(cal.fit(rows,'CD')['D'],0)
        self.assertEqual(cal.fit(rows,'CD'),dict(cal.fit(rows,'C'),D=0))

    def test_collinear(self):
        rows=[example(x,2*x,3*x) for x in (1,5,8)]
        fit=cal.fit(rows,'CD')
        self.assertAlmostEqual(fit['C']+2*fit['D'],3)

    def test_capture(self):
        obj=cal.json.loads((cal.HERE/'small.jsonl').read_text().splitlines()[1])
        self.assertEqual(len(list(cal.observe('2048',obj))),3)
        for field in ('sha256','dram__bytes_read.sum'):
            clone=deepcopy(obj)
            sample=clone['trials'][0]['observations']['bands']['samples'][0]
            sample[field]=0
            with self.assertRaises(AssertionError):
                list(cal.observe('2048',clone))

    def test_folds(self):
        data,_=cal.archive()
        rows=[r for k,x in data.items() for r in cal.observe(k,x)]
        _,_,before=cal.summary(rows)
        for row in rows:
            if row['n']==2048:
                row['gpu_ms']*=10
        _,_,after=cal.summary(rows)
        # The entire order, including repeats, must be excluded together.
        self.assertEqual([r for r in before if r['held_order']==2048],
                         [r for r in after if r['held_order']==2048])
        self.assertNotEqual(before,after)

    def test_projection_independence(self):
        data,_=cal.archive()
        rows=[r for k,x in data.items() for r in cal.observe(k,x)]
        baseline=dict(cal.deployment(rows))
        for r in rows:
            if r['case']=='cycle':
                r['gpu_ms']*=7
                r['dram_bytes']*=2
        change=dict(cal.deployment(rows))
        for name in ('projected_pairs','projected'):
            fields=['estimated_bytes','estimated_ms'] if name=='projected' else ['held_pct']
            for a,b in zip(baseline[name],change[name],strict=True):
                if a['case']=='cycle':
                    for key in fields:
                        self.assertEqual(a[key],b[key])

    def test_scipy(self):
        try:
            import numpy as np
            from scipy.optimize import nnls
        except ImportError:
            self.skipTest('SciPy optional')
        data,_=cal.archive()
        rows=[r for k,x in data.items() for r in cal.observe(k,x) if cal.eligible(r)]
        for col in ('gpu_ms','fresh_ms'):
            for exclude in {None,*[r['n'] for r in rows]}:
                train=[dict(r,gpu_ms=r[col]) for r in rows if r['n']!=exclude]
                for model in cal.MODELS:
                    fit=cal.fit(train,model)
                    x=np.array([[r[cal.FEATURE[k]]/1e9/r[col] for k in model] for r in train])
                    v,_=nnls(x,np.ones(len(train)))
                    np.testing.assert_allclose([fit[k] for k in model],v,atol=1e-8,rtol=1e-8)


if __name__=='__main__':
    unittest.main()
