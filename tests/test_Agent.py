from classes.Agent import *
from classes.Cell import *
from classes.Grid import *
import unittest


class TestAgent(unittest.TestCase):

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
        self.start:Cell = self.cliffwalk.theGrid[1][1]
        self.agent:Agent = Agent(self.start, 0.1, self.cliffwalk, 0.001)
        self.table: dict[Cell, list[CellAction]] = self.agent.getQTable()

    def test_reset(self):
        self.agent.restartAgent()

        self.assertEqual(self.agent.getCurrentCell(), self.start) 


    def test_moveAgentValid(self):

        # move down then right

        # set them
        self.agent.moveAgent(CellAction(0,1))
        self.agent.moveAgent(CellAction(1,0))

        #
        end = self.cliffwalk.theGrid[2][2]

        self.assertEqual(self.agent.currentCell, end)
        self.assertEqual(self.agent.currentCell.type, CellType.SAFE)


    def test_moveAgentRestart(self):
        
        # move to cliff
        self.agent.moveAgent(CellAction(1,0))

        end:Cell = self.cliffwalk.theGrid[1][2]
        self.assertEqual(end.type, CellType.CLIFF)
        self.assertEqual(end.reward, -100)
        self.assertEqual(self.agent.currentCell, end)

        self.agent.restartAgent()
        self.assertEqual(self.agent.currentCell, self.start)


    def test_isfinished(self):
        finish: Cell = self.cliffwalk.theGrid[1][11]
        self.agent.setCurrentCell(finish)
        self.assertTrue(self.agent.isFinished())

    def test_defaultCons(self):
        self.assertEqual(len(self.table.keys()), 6*13)
        
        for key in self.table.keys():
            actions = self.table[key]
            self.assertEqual(len(actions), 4)

            for index in range(len(actions)-1):
                self.assertNotEqual(actions[index], actions[index + 1])

    def test_breaksTies(self):

        self.agent.getBestAction()

        actions: list[CellAction] = self.table[self.agent.getCurrentCell()]

        self.assertEqual(len(actions), 4)

        rewards = np.array([action.estimatedReturn for action in actions])
        indices = np.where(rewards == np.max(rewards))[0]

        self.assertEqual(len(indices), 4)

    def test_getBestAction(self):

        self.table[self.agent.currentCell][2].estimatedReturn = 100 # go down

        action:CellAction = self.agent.getBestAction()

        self.assertEqual(action.horizontal, 0)
        self.assertEqual(action.vertical, 1)
        self.assertEqual(action.estimatedReturn, 100)