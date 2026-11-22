from .Cell import *
from .CellFactory import CellFactory
from .CellAction import *
import numpy as np

class Grid_NxN:
    def __init__(self, spec:list[list[str]]) -> None:

    # public
        self.rows:int = len(spec)
        self.cols:int = len(spec[0])
        self.startingCells: list[Cell] = [] # assigned during makeGrid()

        # holds Cell
        self.theGrid: np.ndarray = self._makeGrid(self.rows, self.cols, spec)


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
            
            flatGrid[i] = cell

        return flatGrid.reshape(rows, cols)

    
# getters

    def showStates(self) -> None:
        for _, row in enumerate(self.theGrid):
            for _, cell in enumerate(row):

                print(f"{cell.pathLabel:>3}", end=" ")

            print()


    def getStartingCell(self) -> Cell:

        # choose random starting cell
        index: int = np.random.randint(0, len(self.startingCells))
        
        return self.startingCells[index]

    # the four moves available from any cell, as (horizontal, vertical)
    

    def getValidCoords(self, cell: Cell) -> list[tuple[int, int]]:
        """
        - returns the (horizontal, vertical) moves from this cell that stay inside the grid
        """
        valid: list[tuple[int, int]] = []
        directions: list[tuple[int, int]] = [(1, 0), (-1, 0), (0, 1), (0, -1)]

        for horizontal, vertical in directions:
            row: int = cell.row + vertical
            col: int = cell.col + horizontal

            if 0 <= row < self.rows and 0 <= col < self.cols:
                valid.append((horizontal, vertical))

        return valid

    # assumes car can "teleport" using current velocity
    # as long as destination is in the grid and is not a boundary, it can go there
    def getNewCell(self, currentCell: Cell, action:CellAction) -> Cell:
        
        # get new coordinates
        row: int = currentCell.row + action.vertical
        col: int = currentCell.col + action.horizontal

        # should never have OOB cells here
        if (row < 0 or row >= self.rows) or (col < 0 or col >= self.cols):
            raise Exception("oob cell")
            return CellFactory.makeCell("OOB", row, col)

        # get the destination cell
        destination: Cell = self.theGrid[row][col]


        return destination

    # testing methods
    def getAllStartingCells(self) -> list[Cell]:
        return self.startingCells