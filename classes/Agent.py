from .Cell import *
from .Grid import *
from .CellAction import CellAction
import numpy as np
from numpy.typing import NDArray

# has one assigned start cell, doesn't change
class Agent:
    def __init__(self, start:Cell, epsilon: float, grid: Grid_NxN) -> None:
        
    # private
        self.grid: Grid_NxN = grid
        self.startCell:Cell = start
        self.currentCell: Cell = self.startCell
        self.epsilon: float = epsilon

        # holds CellActions
        self.qTable: dict[Cell, dict[tuple[int, int], CellAction]] = self._createQTable()

# public methods

    # getters

    # choose an action based on policy, and then updates velocity
    def determineAction(self) -> CellAction:

        if np.random.uniform() < 1 - self.epsilon:
            return self.exploit()
        else:
            return self._explore()

    def getEpsilon(self) -> float:
        return self.epsilon

    def getBestAction(self) -> CellAction:

        # list of actions
        actions: list[CellAction] = list(self.qTable[self.currentCell].values())

        # list of estimated returns
        estReturns: NDArray[np.float64] = np.array([action.estimatedReturn for action in actions])

        # find best action coords, break ties randomly 
        indices = np.where(estReturns == np.max(estReturns))[0]
        index: int = np.random.choice(indices)

        return actions[index]

    def getRandomAction(self) -> CellAction:

        # list of actions
        actions: list[CellAction] = list(self.qTable[self.currentCell].values())

        index: int = np.random.randint(0, len(actions))

        return actions[index]

    # follows best policy from start cell with vel
    # enumerates each cell visited
    # prints
    def followBestPolicy(self, show:bool = False) -> list[Cell]:
        """
        - ends early if pollicy is 500+ steps
        """

        self.restartPosition()
        cells: list[Cell] = []

        pathCount:int = 0

        ####
        while True:
            """
            - add current cell to path, including the finish cell
            - if current cell is finished, break
            - otherwise get next action and move
            """

            if pathCount >= 1000:
                break

            cells.append(self.currentCell)
            self.currentCell.pathLabel = str(pathCount)

            if self.currentCell.type == CellType.FINISH:
                break

            action: CellAction = self.getBestAction()
            self.moveAgent(action.getCoords())

            pathCount += 1
        ####

        if show:
            self.grid.showStates()

        for cell in cells:
            cell.resetPathLabel()

        return cells

# setters

    # places Agent in starting cell, resets velocity
    def restartPosition(self) -> None:
        self.currentCell = self.startCell

    def resetQTable(self) -> None:
        self.qTable = self._createQTable()

    # move the Agent with action
    # updates self.currentCell
    def moveAgent(self, action:tuple[int,int]) -> None:

        # get new cell from our current action
        newCell: Cell = self.grid.getNewCell(self.currentCell, *action)

        # update current cell
        self.currentCell = newCell


    def isFinished(self) -> bool:
        return self.currentCell.type == CellType.FINISH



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

    def getQTable(self) -> dict[Cell, dict[tuple[int, int], CellAction]]:
        return self.qTable

    def getAction(self, cell:Cell, coords:tuple[int, int]) -> CellAction:
        return self.qTable[cell][coords]


# private

    def _createQTable(self) -> dict[Cell, dict[tuple[int, int], CellAction]]:

        qTable: dict[Cell, dict[tuple[int, int], CellAction]] = {}
        
        for cell in self.grid.theGrid.flatten():
            coords: list[tuple[int, int]] = self.grid.getValidActionsFromCell(cell)
            qTable[cell] = {tup: CellAction(*tup) for tup in coords}

        return qTable


# private methods

    def _explore(self) -> CellAction:

        # choose a random action
        return self.getRandomAction()
