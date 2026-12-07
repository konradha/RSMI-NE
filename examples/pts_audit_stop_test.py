"""CPU-only stopping contract tests. Boolean fixtures are controller inputs, not physics runs."""
import unittest
import numpy as np
from pts_audit_stop import (CAP, Check, Decision, bin_edges, bootstrap, check, check_frames,
                            contrasts, decide, kill_verdict, looks, parent_weights, snapshot_times)
from pts_audit_stop_replay import IN, frame_core, interval, precision

YES = Check(True, False)
WIDE = Check(False, False)
OFF = Check(False, True)


class RuleTests(unittest.TestCase):
    def test_literal_edges(self):
        for c in CAP.values():
            grid = looks(c)
            self.assertEqual(grid[-1], c)
            self.assertIn(c//2, grid)
            for k in (2,3,4,6,8): self.assertIn(c*k//8, bin_edges(c))
            for t in grid:
                self.assertIn(3*t//4, bin_edges(c))
                if t>=128 and t & (t-1)==0 and 4*t<=c:
                    self.assertTrue(set(t*k for k in (1,2,3,4)) <= set(snapshot_times(c)))

    def test_earliest_confirmed_collection_and_counterexample(self):
        cap = 4096; checks = {}; bank = None; first = None; frames = []
        def field(ts):
            frames.append(ts); return YES
        for t in looks(cap):
            checks[t] = YES if t<cap else OFF
            if first is None:
                d = decide(8,3,cap,t,checks,field)
                if d.status!='continue': first=d
            d = decide(9,3,cap,t,checks,field,bank); bank=d.teq
            if t==512: self.assertEqual(d.status, 'provisional_continue')
        self.assertEqual((first.at,first.teq), (512,128))
        self.assertEqual(frames, [(128,256,384,512)]*2)
        self.assertEqual((d.status,bank), ('cap_nonconverged',None))
        self.assertIn('resolved', d.reason)

    def test_production_terminal_truth_table(self):
        c=CAP[9]; checks=dict.fromkeys(looks(c), YES)
        # At non-power-of-two cap, optional early evidence never overwrites the literal pair.
        full=decide(9,1,c,c,checks,None,128)
        self.assertEqual((full.status,full.teq), ('cap_converged',128))
        results={(9,r):full for r in range(1,6)}
        self.assertTrue(kill_verdict(results).startswith('SURVIVES'))
        for r in range(1,6):
            for t in (c//2,c):
                bad=decide(9,r,c,c,{**checks,t:WIDE},None,128)
                self.assertIn('insufficient precision', bad.reason)
                self.assertTrue(kill_verdict({**results,(9,r):bad}).startswith('DEAD'))
            for d in (None,Decision('cap_nonconverged',65536,65536),Decision('early_validated',c,512,128)):
                self.assertTrue(kill_verdict({**results,(9,r):d}).startswith('TECHNICAL'))
        with self.assertRaises(ValueError):
            decide(9,1,c,c,{u:v for u,v in checks.items() if u!=c//2},None)

    def test_interval_equivalence_not_zero_significance(self):
        self.assertTrue(check(np.tile([[-.05],[.05]],(1,3))).passed)
        self.assertEqual(check(np.tile([[-.06],[.06]],(1,3))), WIDE)
        self.assertEqual(check(np.tile([[.051],[.06]],(1,3))), OFF)
        with self.assertRaises(ValueError): check(np.zeros((2,2)))
        with self.assertRaises(ValueError): check(np.full((2,3), np.nan))

    def test_real_archived_frames_and_pairing(self):
        w=parent_weights(9,8)
        with np.load(IN/'b09-R1.npz') as x:
            raw=frame_core(x,(128,256,384,512)); self.assertEqual(raw.shape, (8,2,2,4))
            self.assertTrue(check_frames(raw,w).passed)
            end=x['bin_end']; q=x['means'][...,0]
            third=interval(end,q,32,48); fourth=interval(end,q,48,64)
            v,arms=contrasts(third,fourth)
            np.testing.assert_allclose(v[:,0],arms[:,0]-arms[:,1])
            with self.assertRaises(ValueError): check_frames(raw[...,:3],w)
        Z=np.arange(8.)[:,None]+np.zeros((8,2)); pr=precision(Z,w)
        self.assertAlmostEqual(pr['projected_group_se_no_center_gain'],pr['projected_anova_se_128x8'])
        self.assertEqual(bootstrap(np.zeros((8,3)),w)[2].sum(),0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
