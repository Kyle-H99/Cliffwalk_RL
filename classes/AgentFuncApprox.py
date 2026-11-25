from .Agent import *
import numpy as np
import random

# has one assigned start cell, doesn't change
class AgentFuncApprox:

    def __init__(self, start:Cell, epsilon: float, grid: Grid_NxN, visionDistance:int) -> None:
        
    # private
        self.wrappedAgent:Agent = Agent(start, epsilon, grid)
        self.visionDistance:int = visionDistance

# public methods

    # getters

    # choose an action based on policy, and then updates velocity
    def determineAction(self, weights:np.ndarray) -> tuple[int, int]:
        if np.random.uniform() < 1 - self.wrappedAgent.epsilon:
            return self.getBestAction(weights)
        else:
            return self.getRandomAction()

    def getEpsilon(self) -> float:
        return self.wrappedAgent.epsilon

    def getBestAction(self, weights:np.ndarray) -> tuple[int,int]:
        """
        - get all valid actions for current cell
        - for each action, get the cell that takes you there. use its feature vec to get estimated return
        - choose action that maxes estimated return
        """

        actionMapReturn:dict[tuple[int,int], float] = self.wrappedAgent.grid.getMapActionValues(self.wrappedAgent.currentCell, self.visionDistance, weights)

        maxVal = max(actionMapReturn.values())
        bestKey:tuple[int,int] = random.choice([k for k, v in actionMapReturn.items() if v == maxVal])
        return bestKey

    def getRandomAction(self) -> tuple[int,int]:

        validMoves:list[tuple[int, int]] = self.wrappedAgent.grid.getValidActionsFromCell(self.getCurrentCell())
        return random.choice(validMoves)

    # follows best policy from start cell with vel
    # enumerates each cell visited
    # prints
    def followBestPolicy(self, show:bool, weights:np.ndarray) -> list[Cell]:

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

            cells.append(self.getCurrentCell())
            self.getCurrentCell().pathLabel = str(pathCount)

            if self.getCurrentCell().type == CellType.FINISH:
                print(f"finish cell, {self.getCurrentCell()}")
                break

            action:tuple[int,int] = self.getBestAction(weights)
            self.moveAgent(action)

            pathCount += 1
        ####

        if show:
            self.wrappedAgent.grid.showStates()

        for cell in cells:
            cell.resetPathLabel()

        return cells

# setters

    # places Agent in starting cell, resets velocity
    def restartPosition(self) -> None:
        self.wrappedAgent.restartPosition()

    # move the Agent with action
    # updates self.currentCell
    def moveAgent(self, action:tuple[int,int]) -> None:
        self.wrappedAgent.moveAgent(action)


    def isFinished(self) -> bool:
        return self.wrappedAgent.isFinished()


# TESTING METHODS

    def getCurrentCell(self) -> Cell:
        return self.wrappedAgent.currentCell

    def setCurrentCell(self, cell: Cell) -> None:
        self.wrappedAgent.currentCell = cell
