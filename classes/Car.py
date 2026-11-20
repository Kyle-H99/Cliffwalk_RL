from .Cell import *
from .Grid import *
from .Velocity import *
import numpy as np
from numpy.typing import NDArray

# has one assigned start cell, doesn't change
class Car:
    def __init__(self, start:Cell, epsilon: float, grid: Grid_NxN, learningRate:float=0.1) -> None:
        
    # private
        self.grid: Grid_NxN = grid
        self.startCell:Cell = start
        self.currentCell: Cell = self.startCell
        self.velocity: Velocity = Velocity()
        self.epsilon: float = epsilon
        self.learningRate:float = learningRate

        self.qTable: dict[tuple[Cell, Velocity], NDArray[np.object_]] = self._createQTable()

# public methods

    # getters

    # choose an action based on policy, and then updates velocity
    def takeAction(self) -> CellAction:

        if np.random.uniform() < 1 - self.epsilon:
            return self.exploit()
        else:
            return self._explore()

    # places car in starting cell, resets velocity
    def restartCar(self) -> None:
        self.currentCell = self.startCell
        self.velocity = Velocity()

    # move the car with the current velocity. returns bool for crash
    # updates self.currentCell
    def moveCar(self) -> bool:

        # get new cell from our current velocity
        newCell: Cell = self.grid.getNewCell(self.currentCell, self.velocity)

        # update current cell
        self.currentCell = newCell

        return self.currentCell.type == CellType.BOUNDARY

    def isFinished(self) -> bool:
        return self.currentCell.type == CellType.FINISH

    def updateVelocity(self, action: CellAction) -> None:

        # reject updates that leave the car stationary in a non-starting cell
        newVel:Velocity = self.velocity.update(action)
        if newVel == Velocity(0,0) and self.currentCell.type != CellType.STARTING:
            return
        
        self.velocity = newVel
        

    def getEpsilon(self) -> float:
        return self.epsilon

    def getBestAction(self) -> CellAction:

        # list of actions
        actions: NDArray[np.object_] = self.qTable[(self.currentCell, self.velocity)]

        # list of rewards
        rewards: NDArray[np.float64] = np.array([action.reward for action in actions])

        # find best action coords, break ties randomly 
        indices = np.where(rewards == np.max(rewards))[0]
        index: int = np.random.choice(indices)

        return actions[index]

    def getRandomAction(self) -> CellAction:

        # list of actions
        actions: NDArray[np.object_] = self.qTable[(self.currentCell, self.velocity)]

        index: int = np.random.randint(0, len(actions))

        return actions[index]

    # follows best policy from start cell with vel
    # enumerates each cell visited
    # prints
    def followBestPolicy(self, show:bool = False) -> list[Cell]:

        self.restartCar()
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
            crashed = self.moveCar()

        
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

    def getCurrentVelocity(self) -> Velocity:
        return self.velocity

    def setCurrentCell(self, cell: Cell) -> None:
        self.currentCell = cell

    def setCurrentVelocity(self, vel: Velocity) -> None:
        self.velocity = vel

# TESTING ONLY

    def getQTable(self) -> dict[tuple[Cell, Velocity], NDArray[np.object_]]:
        return self.qTable

    def getAction(self, cell:Cell, vel: Velocity, index:int) -> CellAction:
        return self.qTable[(cell, vel)][index]


# private

    def createActionList(self) -> NDArray[np.object_]:
        return np.array([CellAction(x, y, self.learningRate) for x in range(-1, 2) for y in range(-1, 2)])
    

    def _createQTable(self) -> dict[tuple[Cell, Velocity], NDArray[np.object_]]:

        dictionary: dict[tuple[Cell, Velocity], NDArray[np.object_]] = {}
        cellIter: Iterator[Any] = self.grid.getFlatCellIterator()

        for cell in cellIter:
            for i in range(5):
                for j in range(5):
                    vel: Velocity = Velocity(i, j)
                    dictionary[(cell, vel)] = self.createActionList()

        return dictionary


# private methods

    def _explore(self) -> CellAction:

        # choose a random action
        return self.getRandomAction()
