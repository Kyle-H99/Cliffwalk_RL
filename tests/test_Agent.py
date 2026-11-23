from classes.Agent import *
from classes.Cell import *
from classes.Grid import *
import unittest


class TestAgent(unittest.TestCase):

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
        self.start:Cell = self.cliffwalk.theGrid[0][1]
        self.finish:Cell = self.cliffwalk.theGrid[0][11]
        self.agent:Agent = Agent(self.start, 0.1, self.cliffwalk)
        self.table: dict[Cell, dict[tuple[int, int], CellAction]] = self.agent.getQTable()

    def test_reset(self):
        self.agent.restartPosition()

        self.assertEqual(self.agent.getCurrentCell(), self.start) 


    def test_moveAgentValid(self):

        # move down then right

        # set them
        self.agent.moveAgent(CellAction(0,1))
        self.agent.moveAgent(CellAction(1,0))

        #
        end = self.cliffwalk.theGrid[1][2]

        self.assertEqual(self.agent.currentCell, end)
        self.assertEqual(self.agent.currentCell.type, CellType.SAFE)


    def test_moveAgentRestart(self):
        
        # move to cliff
        self.agent.moveAgent(CellAction(1,0))

        end:Cell = self.cliffwalk.theGrid[0][2]
        self.assertEqual(end.type, CellType.CLIFF)
        self.assertEqual(end.reward, -100)
        self.assertEqual(self.agent.currentCell, end)

        self.agent.restartPosition()
        self.assertEqual(self.agent.currentCell, self.start)


    def test_isfinished(self):
        finish: Cell = self.cliffwalk.theGrid[0][11]
        self.agent.setCurrentCell(finish)
        self.assertTrue(self.agent.isFinished())

    def test_defaultCons(self):
        
        self.assertEqual(len(self.table.keys()), 6*13)

        
        for key in self.table.keys():
            cells = self.table[key]
            actions = cells.values()

            # should be 4 unique actions
            self.assertEqual(len(set(actions)), len(actions))

    def test_breaksTies(self):

        self.agent.currentCell = self.cliffwalk.theGrid[1][1]
        self.agent.getBestAction()

        actions: list[CellAction] = list(self.table[self.agent.getCurrentCell()].values())

        self.assertEqual(len(actions), 4)

        rewards = np.array([action.estimatedReturn for action in actions])
        indices = np.where(rewards == np.max(rewards))[0]

        self.assertEqual(len(indices), 4)

    def test_getBestAction(self):

        self.table[self.agent.currentCell][(0,1)].estimatedReturn = 100 # go down

        action:CellAction = self.agent.getBestAction()

        self.assertEqual(action.horizontal, 0)
        self.assertEqual(action.vertical, 1)
        self.assertEqual(action.estimatedReturn, 100)

    def test_bestPolicy1QReset(self):

        # create a path
        # set returns on path such that an agent following the best policy would follow it 
        # check it folows it

        path:list[Cell] = [self.start]
        path.extend([self.cliffwalk.theGrid[1][i] for i in range(1,12)])


        # create a parallel array of returns, will update the q table and have agent follow
        # one less in size of path because we don't take an action on finish cell
        actions:list[tuple[int,int]] = [(0,1)]
        actions.extend([(1,0) for _ in range(10)])
        actions.append((0,-1))


        # update actions in agent's q table
        # finish cell doesn't get a return, only the first 12
        for i in range(-1,-13,-1):
            cell:Cell = path[i]
            coords:tuple[int,int] = actions[i]
            action:CellAction = self.table[cell][coords]
            action.estimatedReturn = i * -1 # positive reward here

        path.append(self.finish) # add last cell back in

        # have agent follow policy
        bestPath:list[Cell] = self.agent.followBestPolicy(True)

        # check if follows it
        for i in range(len(bestPath)):
            self.assertEqual(path[i], bestPath[i])

        # check if table reset works
        self.agent.resetQTable()

        for cell in self.cliffwalk.theGrid.flatten():
            theActions:list[CellAction] = list(self.agent.getQTable()[cell].values())
            for action in theActions:
                self.assertEqual(action.estimatedReturn, 0)
