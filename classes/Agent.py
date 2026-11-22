from .Cell import *
from .Grid import *
from .CellAction import CellAction
import numpy as np
from numpy.typing import NDArray

# has one assigned start cell, doesn't change
class Agent:
    def __init__(self, start:Cell, epsilon: float, grid: Grid_NxN, learningRate:float) -> None:
        
    # private
        self.grid: Grid_NxN = grid
        self.startCell:Cell = start
        self.currentCell: Cell = self.startCell
        self.epsilon: float = epsilon
        self.learningRate:float = learningRate

        # holds CellActions
        self.qTable: dict[Cell, list[CellAction]] = self._createQTable()

# public methods

    # getters

    # choose an action based on policy, and then updates velocity
    def takeAction(self) -> CellAction:

        if np.random.uniform() < 1 - self.epsilon:
            return self.exploit()
        else:
            return self._explore()

    # places Agent in starting cell, resets velocity
    def restartAgent(self) -> None:
        self.currentCell = self.startCell


    # move the Agent with action
    # updates self.currentCell
    def moveAgent(self, action:CellAction) -> None:

        # get new cell from our current action
        newCell: Cell = self.grid.getNewCell(self.currentCell, action)

        # update current cell
        self.currentCell = newCell


    def isFinished(self) -> bool:
        return self.currentCell.type == CellType.FINISH


    def getEpsilon(self) -> float:
        return self.epsilon

    def getBestAction(self) -> CellAction:

        # list of actions
        actions: list[CellAction] = self.qTable[self.currentCell]

        # list of estimated returns
        estReturns: NDArray[np.float64] = np.array([action.estimatedReturn for action in actions])

        # find best action coords, break ties randomly 
        indices = np.where(estReturns == np.max(estReturns))[0]
        index: int = np.random.choice(indices)

        return actions[index]

    def getRandomAction(self) -> CellAction:

        # list of actions
        actions: list[CellAction] = self.qTable[self.currentCell]

        index: int = np.random.randint(0, len(actions))

        return actions[index]

    # follows best policy from start cell with vel
    # enumerates each cell visited
    # prints
    def followBestPolicy(self, show:bool = False) -> list[Cell]:
        raise NotImplementedError
        self.restartAgent()
        cells: list[Cell] = []
        crashed:bool = False

        count:int = 0

        ####
        while True:
            currCell:Cell = self.getCurrentCell()
            cells.append(currCell)

            if crashed:
                currCell.pathLabel = str("C")
                break


            currCell.pathLabel = str(count)

            if currCell.type == CellType.FINISH:
                print(f"finish cell, {currCell}")
                break

            action: CellAction = self.getBestAction()
            self.updateVelocity(action)
            crashed = self.moveAgent()

        
            count += 1
        ####

        if show:
            self.grid.showStates()

        for cell in cells:
            cell.resetPathLabel()

        return cells


# TESTING METHODS
    # this method takes the action, ie updates current cell
    def exploit(self) -> CellAction:

        # get best action
        return self.getBestAction()

    def getCurrentCell(self) -> Cell:
        return self.currentCell

    def setCurrentCell(self, cell: Cell) -> None:
        self.currentCell = cell


# TESTING ONLY

    def getQTable(self) -> dict[Cell, list[CellAction]]:
        return self.qTable

    def getAction(self, cell:Cell, index:int) -> CellAction:
        return self.qTable[cell][index]


# private

    def _createActionList(self) -> list[CellAction]:
        directions: list[tuple[int, int]] = [(1,0), (-1,0), (0,1), (0,-1)]
        return [CellAction(*val) for val in directions]
    

    def _createQTable(self) -> dict[Cell, list[CellAction]]:

        qTable: dict[Cell, list[CellAction]] = {}

        for cell in self.grid.theGrid.flatten():
            qTable[cell] = self._createActionList()

        return qTable


# private methods

    def _explore(self) -> CellAction:

        # choose a random action
        return self.getRandomAction()
