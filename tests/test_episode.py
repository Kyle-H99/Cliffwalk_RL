from classes.Episode import *
from classes.Grid import *
import unittest

class TestEpisode(unittest.TestCase):

    def setUp(self) -> None:

        self.spec = [
            ["#", "#", "#", "#", "#", "#", "#", "#", "#", "#", "#", "#", "#"],
            ["#", "S", "C", "C", "C", "C", "C", "C", "C", "C", "C", "F", "#"],
            ["#", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "#"],
            ["#", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "#"],
            ["#", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "#"],
            ["#", "#", "#", "#", "#", "#", "#", "#", "#", "#", "#", "#", "#"],
        ]

        self.cliffwalk = Grid_NxN(self.spec)
        self.episode:Episode = Episode(0.5, 0.001)

    def test_simpleMC(self):

        a1:CellAction = CellAction(0,1)
        a2:CellAction = CellAction(1,0)
        a3:CellAction = CellAction(1,0)

        self.episode.addEvent(a1, -1)
        self.episode.addEvent(a2, -1)
        self.episode.addEvent(a3, -1)

        self.episode.updateMC()

        self.assertEqual(a3.estimatedReturn, -1 * self.episode.learningRate)
        self.assertEqual(a2.estimatedReturn, -0.0015)
        self.assertEqual(a1.estimatedReturn, -0.00175)

    def test_updateWithDupe(self):

        # get the same action
        actions: list[CellAction] = [self.actions[0], self.actions[0]]

        self.assertEqual(actions[0], actions[1])

        for action in actions:
            self.episode.addEvent(action, -1)

        self.assertEqual(len(self.episode.actions), 2)

        self.episode.updateQtables()

        # first one should have a reward of -2
        # second should have no reward

        self.assertEqual(actions[0].reward, -0.2)

    def test_updateDupeSandwich(self):

        # a1, a2, a1 ,a3
        actions: list[CellAction] = []
        actions.append(self.actions[0])
        actions.append(self.actions[1])
        actions.append(self.actions[0])
        actions.append(self.actions[2])

        for action in actions:
            self.episode.addEvent(action, -1)

        self.episode.updateQtables()

        self.assertAlmostEqual(actions[0].reward, -0.4, 5)
        self.assertAlmostEqual(actions[1].reward, -0.3, 5)
        self.assertAlmostEqual(actions[3].reward, -0.1, 5)

    def test_TDFirst(self):

        firstAction:CellAction = self.actions[0]
        self.episode.addEvent(firstAction, 10)

        secondAction:CellAction = self.actions[1]
        self.episode.addEvent(secondAction, 10)

        self.episode.updateOneStepSarsa(finished=False)

        self.assertEqual(firstAction.reward, 1)
        self.assertEqual(secondAction.reward, 0)

    def test_TDthreeAndLast(self):
                
        firstAction:CellAction = self.actions[0]
        self.episode.addEvent(firstAction, 10)

        secondAction:CellAction = self.actions[1]
        self.episode.addEvent(secondAction, 10)

        self.episode.updateOneStepSarsa(finished=False)

        self.assertEqual(firstAction.reward, 1)
        self.assertEqual(secondAction.reward, 0)

        thirdAction:CellAction = self.actions[2]
        self.episode.addEvent(thirdAction, 10)

        self.assertEqual(self.episode.actions[2][1], 10)
        self.episode.updateOneStepSarsa(finished=True)

        self.assertEqual(secondAction.reward, 1)
        self.assertEqual(thirdAction.reward, 1)

    def test_TDdiscount(self):

        firstAction:CellAction = self.actions[0]
        self.episode.addEvent(firstAction, 10)

        secondAction:CellAction = self.actions[1]
        self.episode.addEvent(secondAction, 8)
        secondAction.reward = 10
        
        self.episode.updateOneStepSarsa(finished=True)

        self.assertEqual(firstAction.reward, 1.5)
        self.assertEqual(secondAction.reward, 9.8)