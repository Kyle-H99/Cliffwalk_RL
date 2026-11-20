from classes.Episode import *
from classes.CellFactory import *
import unittest

class TestEpisode(unittest.TestCase):

    def setUp(self) -> None:
        self.episode: Episode = Episode(discountFactor=0.5)

        self.cells: list[Cell] = [CellFactory.makeCell(".", i, j) for i in range(0,3) for j in range(0,3)]

        #### create actions, need to have different cells
        self.actions: list[CellAction] = []
        cellIndex = 0
        for i in range(-1,2):
            for j in range(-1,2):
                self.actions.append(CellAction(i,j)) 

                cellIndex += 1
        ####

    def test_update(self):

        # add a bunch of episodes 
        # udpate them with the rewards
        # check

        for action in self.actions:
            self.episode.addEvent(action, -1)

        self.episode.updateQtables()

        # last action will be the one that brings us to the 
        # terminal, so rewards start at -1 for last index and decrease backwards to first index
        for i, action in enumerate(self.actions):
            reward = -.9 + i/10
            self.assertAlmostEqual(action.reward, reward, 3)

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