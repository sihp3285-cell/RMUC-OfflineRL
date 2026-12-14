import unittest
from rm_rl.goal_contract7.preparation import injury_status


class PreparationTests(unittest.TestCase):
    def test_target_band_with_inflight_rounds_is_not_ready(self):
        self.assertEqual(injury_status(dict(hp=55.,alive=True),80.,2),'wait')
        self.assertEqual(injury_status(dict(hp=25.,alive=True),80.,0),'reject')
        self.assertEqual(injury_status(dict(hp=70.,alive=True),80.,0),'accept')

    def test_no_new_shot_before_previous_projectile_resolves(self):
        self.assertEqual(injury_status(dict(hp=160.,alive=True),80.,1),'wait')
        self.assertEqual(injury_status(dict(hp=160.,alive=True),80.,0),'fire')

    def test_death_and_maximum_hp(self):
        self.assertEqual(injury_status(dict(hp=0.,alive=False),80.,0),'reject')
        self.assertEqual(injury_status(dict(hp=160.,alive=True),160.,0),'accept')
        self.assertEqual(injury_status(dict(hp=175.,alive=True),160.,0),'fire')


if __name__=='__main__':unittest.main()
