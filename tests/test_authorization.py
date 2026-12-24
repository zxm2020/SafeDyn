"""Unit tests for the software gateway and timing metrics. No simulator or GPU."""
from pathlib import Path
from dataclasses import replace
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / part) for part in ("src", "round7")]
from gateway import Gateway
from stats import augment, timing


class Authorization(unittest.TestCase):
    def setUp(self):
        self.gate = Gateway(7, 21)
        self.action = (.15, .05)
        self.ticket = self.gate.issue(self.action, "FullCert", 85, True)

    def test_issue_requires_pass_and_budget(self):
        for route, delay in [("FullCert", 85.001), ("EmergencyCert", 100.001)]:
            gate = Gateway(7, 21)
            self.assertIsNone(gate.issue(self.action, route, delay, True))
            self.assertIsNone(gate.issue(self.action, route, 60, False))

    def test_expiry_and_single_use(self):
        self.assertEqual(self.gate.commit(self.ticket, self.action, 100.001), "expired")
        self.assertEqual(self.gate.commit(self.ticket, self.action, 100), "accepted")
        self.assertEqual(self.gate.commit(self.ticket, self.action, 100), "replay")
        self.assertEqual(len(self.gate.commits), 1)

    def test_revoke_then_independent_emergency(self):
        self.gate.revoked = True
        self.assertEqual(self.gate.commit(self.ticket, self.action, 95), "revoked")
        self.assertIsNone(self.gate.issue(self.action, "FullCert", 85, True))
        stop = (0., 0.)
        emergency = self.gate.issue(stop, "EmergencyCert", 96, True)
        self.assertEqual(self.gate.commit(emergency, stop, 98), "accepted")

    def test_binding(self):
        for ticket, action, reason in [
            (None, self.action, "missing"),
            (self.ticket, (0., 0.), "action"),
            (replace(self.ticket, pose=11), self.action, "pose"),
            (replace(self.ticket, tick=8), self.action, "expired"),
            (replace(self.ticket, config="other"), self.action, "config"),
        ]:
            self.assertEqual(self.gate.commit(ticket, action, 95), reason)
        self.assertFalse(self.gate.commits)

    def test_paired_timing_and_nonwrites(self):
        frame = pd.DataFrame(dict(
            schedule=[0]*3, t0=[0]*3, end=[100000000]*3, v=[0.]*3, w=[0.]*3,
            reason=["ok", "ok", "no_write"], path=["EmergencyCert"]*2+["none"],
            esc=[85000000]*3, decision=[86000000, 92000000, 87000000],
            write=[90000000, 93000000, 0]))
        q = augment(frame)
        s = timing(q)
        self.assertEqual((s["ticks"], s["on_time"], s["not_written"]), (3, 2, 1))
        self.assertAlmostEqual(s["on_rate"], 2/3)
        self.assertEqual(q.post_decision_ms.dropna().tolist(), [4., 1.])
        self.assertAlmostEqual(s["post_decision_ms_p99"], 3.97)


if __name__ == "__main__":
    unittest.main()
