import unittest
from unittest.mock import patch
import numpy as np
from scripts.arena import train_tunnel_forward7 as tr


class MaskAlignment(unittest.TestCase):
    def test_transition_boundaries(self):
        env = object.__new__(tr.TunnelForwardLeagueEnv)
        env.frame = {"time": 1}
        env.side = "red"
        env.tracker = env.last_ctx = env.prev_goal = env.planner = None
        env.coord_mode = "absolute"
        env.keep_central_deck = env.scoped = True
        env.last_obs334 = np.zeros(334, dtype="f")
        ctx = dict(x=3, y=4, tactical_vector=np.zeros(20), vector=np.zeros(20),
                   in_lower_right_pocket=False)
        parts = dict.fromkeys(("r_stuck","folded","cool_buff","in_deck","over_deep"), 0)
        old = new = 0
        for before, after, terminal in [(1,1,0), (1,0,0), (0,0,0), (0,1,0), (0,0,1)]:
            step = dict(obs=env.last_obs334, privileged=7, rnn_reset=False, done=terminal,
                        action_active=before, decision_active=after)
            with patch.object(tr.TunnelAsymmetricArena, "step", return_value=step), \
                 patch.object(tr, "extract_coord_context", return_value=ctx), \
                 patch.object(tr, "compute_tunnel_v3_reward", return_value=(1, parts)):
                row = env.step_action(np.zeros(2))
            initial = dict(obs="next", privileged=9, rnn_reset=True, action_active=1, x=0, y=0)
            old += (initial["action_active"] if terminal else after) != before
            if terminal:
                row = tr._attach_reset(row, initial)
                self.assertEqual((row["x"], row["y"], row["reward"], row["done"]), (3,4,1,True))
                self.assertEqual((row["obs"],row["privileged"],row["rnn_reset"]), ("next",9,True))
                self.assertEqual((row["terminal_privileged"],row["terminal_reset"]), (7,False))
                self.assertEqual(row["terminal_obs"].shape,(374,))
            new += row["action_active"] != before
        self.assertEqual((old, new), (3, 0))
