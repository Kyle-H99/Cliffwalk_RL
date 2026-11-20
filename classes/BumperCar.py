from .Car import *
import numpy as np
from .globals import *
from numpy.typing import NDArray


class BumperCar:

    def __init__(self, start:Cell, epsilon: float, grid: Grid_NxN, learningRate:float) -> None:
        self.__car:Car = Car(start, epsilon, grid, learningRate)
        self.qTable: dict[tuple[Cell, Velocity, int, int], NDArray[np.object_]] = self._createQTable()

# public methods

    # getters

    # choose an action based on policy, and then updates velocity
    def takeAction(self, relRow: int, relCol: int) -> CellAction:

        if np.random.uniform() < 1 - self.__car.epsilon:
            return self.getBestAction(relRow, relCol)
        else:
            return self.getRandomAction(relRow, relCol)

    def restartCar(self) -> None:
        self.__car.restartCar()

    def moveCar(self) -> bool:
        return self.__car.moveCar()

    def isFinished(self) -> bool:
        return self.__car.isFinished()

    def updateVelocity(self, action: CellAction) -> None:
        self.__car.updateVelocity(action)

    def getEpsilon(self) -> float:
        return self.__car.epsilon

    # need the relative pos of the other car, given by the environment
    # max is 5, meaning not concerned.
    def getBestAction(self, relRow: int, relCol: int) -> CellAction:

        # list of actions
        actions: NDArray[np.object_] = self.qTable[(self.__car.currentCell, self.__car.velocity, relRow, relCol)]

        # list of rewards
        rewards: NDArray[np.float64] = np.array([action.reward for action in actions])

        # find best action coords, break ties randomly 
        indices = np.where(rewards == np.max(rewards))[0]
        index: int = np.random.choice(indices)

        return actions[index]

    def getRandomAction(self, relRow: int, relCol: int) -> CellAction:

        # list of actions
        actions: NDArray[np.object_] = self.qTable[(self.__car.currentCell, self.__car.velocity, relRow, relCol)]

        index: int = np.random.randint(0, len(actions))

        return actions[index]


    # need relative row and col of other car
    def followBestPolicy(self, trainedPath:list[Cell], show:bool = False) -> list[Cell]:

        # use the path of the trained car
        # if our path is longer, freeze the last cell of the trained car, and calc off that

        self.restartCar()
        cells: list[Cell] = []

        pathCount:int = 0
        trainIdx:int = 0

        ####
        while True:
            currCell:Cell = self.getCurrentCell()
            cells.append(currCell)
            currCell.pathLabel = str(pathCount)

            if currCell.type == CellType.FINISH:
                print(f"finish cell, {currCell}")
                break

            
            # calc dist from trained car
            relH, relV = calcRelPosition(trainedPath[trainIdx], self.getCurrentCell())
            action: CellAction = self.getBestAction(relH, relV)
            self.updateVelocity(action)
            crashed = self.moveCar()

            if crashed:
                currCell:Cell = self.getCurrentCell()
                currCell.pathLabel = str("C")
                break

            pathCount += 1

            # update index for trained path
            trainIdx += 1
            trainIdx = int(np.clip(trainIdx, 0, len(trainedPath) - 1))

        ####

        if show:
            self.__car.grid.showStates()

        for cell in cells:
            cell.resetPathLabel()

        return cells
    

# TESTING METHODS
    # this method takes the action, ie updates current cell
#    def exploit(self) -> CellAction:
#        return self.getBestAction()
#
    def getCurrentCell(self) -> Cell:
        return self.__car.currentCell
#
    def getCurrentVelocity(self) -> Velocity:
        return self.__car.velocity
#
    def setCurrentCell(self, cell: Cell) -> None:
        self.__car.currentCell = cell

    def setCurrentVelocity(self, vel: Velocity) -> None:
        self.__car.velocity = vel

# TESTING ONLY

    def getQTable(self) -> dict[tuple[Cell, Velocity, int, int], NDArray[np.object_]]:
        return self.qTable

    def getAction(self, cell:Cell, vel: Velocity, relHor:int, relVert:int, index:int) -> CellAction:
        return self.qTable[(cell, vel, relHor, relVert)][index]


# private

    def createActionList(self) -> NDArray[np.object_]:
        return self.__car.createActionList()
    

    # key is cell x velocity(0:6, 0:6), relrow(1:6), relcol(1:6)
    def _createQTable(self) -> dict[tuple[Cell, Velocity, int, int], NDArray[np.object_]]:

        dictionary: dict[tuple[Cell, Velocity, int, int], NDArray[np.object_]] = {}
        cellIter: Iterator[Any] = self.__car.grid.getFlatCellIterator()

        # the most ridiculous for loop i've ever written
        for cell in cellIter:
            for i in range(5):
                for j in range(5):
                    for k in range(-5,6):
                        for l in range(-5,6):
                            vel: Velocity = Velocity(i, j)
                            dictionary[(cell, vel, k, l)] = self.createActionList()

        return dictionary
