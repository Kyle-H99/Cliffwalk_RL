from classes.Episode import *
from classes.Grid import *
import unittest

class TestEpisode(unittest.TestCase):

    def setUp(self) -> None:

        self.spec = [
            [".", "S", "C", "C", "C", "C", "C", "C", "C", "C", "C", "F", "."],
            [".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "."],
            [".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "."],
            [".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "."],
            [".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "."],
            [".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "."],
        ]

        self.cliffwalk = Grid_NxN(self.spec)
        self.episode:Episode = Episode(0.5, 0.001)

    def test_simpleMC(self):

        a1:CellAction = CellAction(1,0)
        a2:CellAction = CellAction(0,1)
        a3:CellAction = CellAction(0,1)

        self.episode.addEvent(a1, -1)
        self.episode.addEvent(a2, -1)
        self.episode.addEvent(a3, -1)

        self.episode.updateMC()

        self.assertEqual(a3.estimatedReturn, -1 * self.episode.learningRate)
        self.assertEqual(a2.estimatedReturn, -0.0015)
        self.assertEqual(a1.estimatedReturn, -0.00175)

    def test_updateWithDupe(self):

        # get the same action
        a1:CellAction = CellAction(0,1)
        actions: list[CellAction] = [a1, a1]

        self.assertEqual(actions[0], actions[1])

        for action in actions:
            self.episode.addEvent(action, -1)

        self.assertEqual(len(self.episode.actions), 2)

        self.episode.updateMC()

        # first one should have a reward of -2
        # second should have no reward

        self.assertEqual(actions[0].estimatedReturn, -0.0015)

    def test_updateDupeSandwich(self):

        # a1, a2, a1 ,a3
        a1:CellAction = CellAction(0,1)
        a2:CellAction = CellAction(1,0)
        a3:CellAction = CellAction(1,0)


        actions: list[CellAction] = [a1, a2, a1, a3]

        for action in actions:
            self.episode.addEvent(action, -1)

        self.episode.updateMC()

        self.assertEqual(actions[3].estimatedReturn, -0.001)
        self.assertEqual(actions[1].estimatedReturn, -0.00175)
        self.assertEqual(actions[0].estimatedReturn, -0.001875)
