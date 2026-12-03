from .Cell import *
from .CellFactory import CellFactory
from .CellAction import *
import numpy as np
import pandas as pd

class Grid_NxN:

    DIRECTIONS: list[tuple[int,int]] = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    def __init__(self, spec:list[list[str]]) -> None:

    # public
        self.rows:int = len(spec)
        self.cols:int = len(spec[0])
        self.startingCells: list[Cell] = [] # assigned during makeGrid()
        self.finishCells:list[Cell] = [] # assigned during makeGrid()

        # holds Cell
        self.theGrid: np.ndarray = self._makeGrid(self.rows, self.cols, spec)
        assert(len(self.finishCells) == 1)

# setters

    def _makeGrid(self, rows:int, cols:int, spec: list[list[str]]) -> np.ndarray:
        """
        - build grid flat then reshape
        """
        flatSpec: np.ndarray = np.array(spec, dtype=object).flatten()
        flatGrid: np.ndarray = np.empty_like(flatSpec, dtype=object)

        for i, label in enumerate(flatSpec):

            cell:Cell = CellFactory.makeCell(label, *divmod(i, cols))

            if cell.type == CellType.STARTING:
                self.startingCells.append(cell)

            if cell.type == CellType.FINISH:
                self.finishCells.append(cell)
            
            flatGrid[i] = cell

        return flatGrid.reshape(rows, cols)

    
# getters

    def showStates(self) -> None:
        for _, row in enumerate(self.theGrid):
            for _, cell in enumerate(row):

                print(f"{cell.pathLabel:>4}", end=" ")

            print()


    def getStartingCell(self) -> Cell:

        # choose random starting cell
        index: int = np.random.randint(0, len(self.startingCells))
        
        return self.startingCells[index]

    # the four moves available from any cell, as (horizontal, vertical)
    
    def getValidActionsFromCell(self, cell: Cell) -> list[tuple[int, int]]:
        """
        - returns the (rowMoves, colMoves) moves from this cell that stay inside the grid
        """
        valid: list[tuple[int, int]] = []

        for horizontal, vertical in Grid_NxN.DIRECTIONS:
            row: int = cell.row + vertical
            col: int = cell.col + horizontal

            if 0 <= row < self.rows and 0 <= col < self.cols:
                valid.append((vertical, horizontal))

        return valid

    def isOOB(self, row:int, col:int) -> bool:
        return (row < 0 or row >= self.rows) or (col < 0 or col >= self.cols)

    def getNewCell(self, currentCell: Cell, rowDelta:int, colDelta:int) -> Cell:
        """
        - an action of (x,y) means we want to change the rows by x amount (vertical) and cols by y amount (horizontal)
        """
        
        # get new coordinates
        row: int = currentCell.row + rowDelta
        col: int = currentCell.col + colDelta

        # should never have OOB cells here
        if self.isOOB(row, col):
            raise Exception("oob cell")

        # get the destination cell
        destination: Cell = self.theGrid[row][col]


        return destination

    def getAllStartingCells(self) -> list[Cell]:
        return self.startingCells

# func approx methods

    # these two are used to derive the features
    def getCliffDistanceWeighted(self, start:Cell, action:tuple[int,int], dist:int) -> float:
        """
        - given a direction and distance, returns the distance to the nearest cliff within that distance.
        - weight is 1 / distance. This makes it so the model deems closer cliffs more dangerous than further away cliffs. Going from a distance of 2 to 1 should have more weight than from 4 to 5.
        - if no cliff detected, returns 0
        """

        actionND:np.ndarray = np.array(action)
        currentCellCoordND:np.ndarray = np.array(start.getCoords())
        currCell:Cell = start

        for i in range(dist):

            # take action; get new coordinates
            currentCellCoordND += actionND

            # if oob, return 0
            if self.isOOB(*currentCellCoordND):
                return 0

            currCell = self.getNewCell(currCell, *actionND)

            if currCell.type == CellType.CLIFF:
                return 1 / (i + 1) # + 1 because 0 indexed

        return 0

    def getDistancesToFinish(self, cell:Cell) -> tuple[int, int]:
        """
        - returns (x,y)
        - x is distance to finish in row movements
        - y is distance to finish in column movements
        - distances are absolute values
        """

        currCoords:np.ndarray = np.array(cell.getCoords())
        finish:Cell = self.finishCells[0]
        endCoords:np.ndarray = np.array(finish.getCoords()) #type:ignore

        return tuple(np.abs(currCoords - endCoords))

    def getFeatureVector(self, cell:Cell, visionDistance:int) -> np.ndarray:
        """
        - 7 features: 
        - 1 for bias, 
        - 4 for distances to cliffs in each direction, 
        - 2 for distance to finish in horz and vert distance
        """

        bias:float = 1.0
        distsCliffs:list[float] = ([self.getCliffDistanceWeighted(cell, coord, visionDistance) for coord in Grid_NxN.DIRECTIONS])
        distsFinish:np.ndarray = np.array(self.getDistancesToFinish(cell)) / np.array([self.rows-1, self.cols-1])

        # try dividing the distances to finish to make same size as dist to cliffs
        #distsFinish = distsFinish / 1

        result:np.ndarray = np.array(
            [bias, *distsCliffs, *distsFinish, cell.type == CellType.CLIFF, (cell.type == CellType.FINISH)]
        )
        return result

    # used by agent to choose actions
    def getMapActionValues(self, cell:Cell, visionDistance:int, weights:np.ndarray) -> dict[tuple[int,int], float]:

        validActions:list[tuple[int,int]] = self.getValidActionsFromCell(cell)
        map:dict[tuple[int,int], float] = {}

        for action in validActions:

            estimatedReturn:float = self.getActionValue(cell, action, visionDistance, weights)
            map[action] = estimatedReturn

        return map

    def getActionValue(self, cell:Cell, action:tuple[int, int], visionDistance:int, weights:np.ndarray) -> float:

        newCell:Cell = self.getNewCell(cell, *action)
        features: np.ndarray = self.getFeatureVector(newCell, visionDistance)
        estimatedReturn:float = np.dot(weights, features)

        return estimatedReturn

    def getStateValues(self, weights:np.ndarray, visionDistance:int) -> np.ndarray:

        floats:np.ndarray = np.empty((self.rows, self.cols))

        for row in range(self.rows):
            for col in range(self.cols):

                theCell:Cell = self.theGrid[row][col]
                features:np.ndarray = self.getFeatureVector(theCell, visionDistance)
                val:float = int(np.dot(features, weights))
                floats[row][col] = val

        return floats

    def getCorrMatrix(self,  weights:np.ndarray, visionDistance:int) -> pd.DataFrame:

        matrix:np.ndarray = np.array([self.getFeatureVector(cell, visionDistance) for cell in self.theGrid.flatten()])

        # corr matrix expects features in the rows
        correlationMatrix = np.corrcoef(matrix.T)

        feature_names = [
            "Bias",
            "Cliff Up",
            "Cliff Down",
            "Cliff Left",
            "Cliff Right",
            "Finish Row",
            "Finish Column",
            "Cliff Indicator",
            "Finish Indicator"
        ]

        correlation_df = pd.DataFrame(
            correlationMatrix,
            index=feature_names,
            columns=feature_names
        )

        return correlation_df