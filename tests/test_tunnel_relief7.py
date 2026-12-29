"""Command-level regression. No Arena physics, policy weights or external scripts."""
import math
from types import SimpleNamespace
import unittest

from rm_rl.tunnel_sentry7.tunnel_planner import install_tunnel_folding_drive


def fixture(blue=False, bumps=False, roof=False):
    side = "blue" if blue else "red"
    x,y = (6.41,14.73) if bumps else (8.4,13.06)
    robot = dict(team=side, slot=7, alive=True, transform_allowed=True, transform_progress=1.,
                 x=28-x if blue else x, y=15-y if blue else y,
                 heading=.8 + (math.pi if blue else 0))
    arena = dict(terrain=[dict(kind="bumps", x=20.39 if blue else 5.21,
                               y=0 if blue else 12.91,w=2.4,h=2.09)],
                 obstacles=[dict(id=side+"_road_tunnel_post", x=18.955 if blue else 8.695,
                                 y=2.215 if blue else 12.685,w=.35,h=.1)])
    if roof:
        arena["obstacles"].append(dict(id=side+"_road_tunnel_roof", x=18.505 if blue else 9.145,
                                       y=1.765 if blue else 12.235, w=.35, h=1., rotation=math.pi/2))

    def original(r, goal, obs, memory, tolerance):
        if goal is None or math.dist((r["x"],r["y"]), goal) <= tolerance:
            return dict(move=(0.,0.))
        # Reproduce alternating low progress and baseline 0.7 pulses.
        if round(obs["time"]*10)%22 >= 15:
            return dict(move=(0.,.7),power=200)
        return dict(move=(.748,-.664),power=200) if bumps else dict(move=(.053,.129))

    module = SimpleNamespace(drive=original)
    install_tunnel_folding_drive(module,side)
    memory = {}
    def step(i,goal=(14,7)):
        return module.drive(robot,goal,dict(time=i/10,arena=arena),memory)
    return robot,step


class Relief(unittest.TestCase):
    def test_mirror_and_hold(self):
        for bumps in (True,False):
            moves = []
            for blue in (False,True):
                robot, step = fixture(blue,bumps)
                for i in range(30):
                    step(i)
                fields = step(30)
                dx,dy = fields["move"]
                moves.append((dx,dy))
                self.assertTrue(.75 < math.hypot(dx,dy) <= 1.)
                self.assertTrue(fields["transform"])
                if bumps:
                    self.assertNotIn("power",fields)
                    self.assertEqual(fields["heading"],robot["heading"])
                    self.assertGreater(dy if blue else -dy,0)
                    self.assertAlmostEqual(dx*math.sin(robot["heading"]),dy*math.cos(robot["heading"]))
                else:
                    self.assertEqual(fields["power"],200)
                    self.assertGreater(dx if blue else -dx,0)
                for i in range(31,40):
                    self.assertEqual(step(i)["move"],(dx,dy))
                self.assertNotEqual(step(40)["move"],(dx,dy))
            for a,b in zip(*moves):
                self.assertAlmostEqual(a,-b)

    def test_failed_bump_retry(self):
        moves = []
        for blue in (False, True):
            robot, step = fixture(blue, True, True)
            robot["heading"] = -.025 + blue*math.pi
            for i in range(71):
                out = step(i)
            dx, dy = out["move"]
            moves.append((dx,dy))
            self.assertTrue(out["transform"])
            self.assertNotIn("power", out)
            self.assertAlmostEqual(math.hypot(dx,dy), 1.)
            self.assertGreater(dy if blue else -dy, .65)
            for i in range(71,85):
                self.assertEqual(step(i)["move"], out["move"])
        for a,b in zip(*moves):
            self.assertAlmostEqual(a,-b)

    def test_retry_heading_and_failed_side_alternation(self):
        for blue in (False, True):
            robot, step = fixture(blue, True, True)
            robot["heading"] = -.025 + blue*math.pi
            for i in range(70):
                step(i)
            for start, wing in ((70, 1), (115, -1), (160, 1)):
                for i in range(start, start+15):
                    out = step(i)
                    dx, dy = out["move"]
                    self.assertAlmostEqual(out["heading"], math.atan2(dy, dx))
                    self.assertGreater(wing * (-dx if blue else dx), .6)
                    self.assertGreater(dy if blue else -dy, .6)
                    robot["heading"] = out["heading"]
                for i in range(start+15, start+45):
                    step(i)

    def test_clear_post_retry_and_refold(self):
        for blue in (False,True):
            robot,step = fixture(blue, roof=True)
            for i in range(70):
                self.assertTrue(step(i)["transform"])
            direction = (0., 1. if blue else -1.)
            self.assertEqual(step(70)["move"], direction)
            robot["transform_progress"] = .4
            for i in range(71,78):
                out = step(i)
                self.assertFalse(out["transform"])
                self.assertEqual(out["move"], direction)
            robot["x"] = 19.4 if blue else 8.6
            out = step(78)
            self.assertTrue(out["transform"])
            self.assertTrue(out["brake"])

    def test_no_unfold_with_uncertain_clearance(self):
        for roof,x in ((False,8.31),(True,8.60),(True,9.3)):
            robot, step = fixture(roof=roof)
            robot["x"] = x
            for i in range(100):
                self.assertTrue(step(i)["transform"])

    def test_retry_timeout_and_arrival(self):
        for stop in (True,False):
            robot,step = fixture(roof=True)
            for i in range(71):
                out = step(i)
            self.assertFalse(out["transform"])
            robot["transform_progress"] = .5
            if stop:
                self.assertTrue(step(71,None)["transform"])
            else:
                for i in range(71,88):
                    self.assertFalse(step(i)["transform"])
                self.assertTrue(step(88)["transform"])

    def test_bumps_respects_current_fold_request(self):
        for blue in (False, True):
            robot, step = fixture(blue, True, True)
            goal = (23.4, .6) if blue else (4.6, 14.4)
            for i in range(31):
                step(i)
            # A pulse must not retain a stale route request.
            for i in range(31, 40):
                self.assertFalse(step(i, goal)["transform"])
            self.assertFalse(step(40, goal)["transform"])
            for i in range(41, 130):
                out = step(i, goal)
                self.assertFalse(out["transform"])

    def test_unfolded_bumps_do_not_force_folding(self):
        robot, step = fixture(True, True, True)
        robot["transform_progress"] = 0.
        for i in range(85):
            self.assertFalse(step(i, (23.4, .6))["transform"])

    def test_normal_progress(self):
        robot,step = fixture()
        for i in range(60):
            robot["x"] += .015
            expected = (0.,.7) if i%22>=15 else (.053,.129)
            self.assertEqual(step(i)["move"],expected)

    def test_idle_arrival_and_resets(self):
        for goal in (None,(8.4,13.06)):
            robot,step = fixture()
            for i in range(31):
                step(i)
            self.assertEqual(step(31,goal)["move"],(0.,0.))
            self.assertEqual(step(32)["move"],(.053,.129))
        for reason in ("gap","death","progress","near","fold"):
            robot,step = fixture()
            for i in range(31):
                step(i)
            if reason=="death":
                robot["alive"]=False
            if reason=="progress":
                robot["x"]-=.7
            if reason=="fold":
                robot["transform_progress"]=.4
            self.assertEqual(step(50 if reason=="gap" else 31,
                                  (8.6,13.06) if reason=="near" else (14,7))["move"],(.053,.129))

    def test_outside_and_other_slots(self):
        for override in (dict(x=14,y=9),dict(slot=3),dict(team="blue")):
            robot,step = fixture()
            robot.update(override)
            for i in range(31):
                result=step(i)
            self.assertEqual(result["move"],(.053,.129))
