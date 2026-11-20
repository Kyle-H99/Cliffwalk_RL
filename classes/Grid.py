from .Cell import *
from .CellFactory import CellFactory
from .Velocity import *
import numpy as np
from numpy.typing import NDArray
from collections.abc import Iterator
from typing import Any

class Grid_NxN:
    def __init__(self, dimension: int) -> None:

    # public
        self.theGrid: NDArray[np.object_] = np.empty((dimension, dimension), dtype=np.object_)

    # private
        self.__startingCells: list[Cell] = []
        self.__dimension: int = dimension

# public

    # setters

    def makeGrid(self, grid: list[list[str]]) -> None:

        for i, row in enumerate(grid):
            for j, label in enumerate(row):

                cell = CellFactory.makeCell(label, i, j)
                cell.row, cell.col = i, j

                if cell.type == CellType.STARTING:
                    self.__startingCells.append(cell)

                self.theGrid[i][j] = cell

    # getters

    def showStates(self) -> None:
        for _, row in enumerate(self.theGrid):
            for _, cell in enumerate(row):

                print(f"{cell.pathLabel:>3}", end=" ")

            print()


    def getStartingCell(self) -> Cell:

        # choose random starting cell
        index: int = np.random.randint(0, len(self.__startingCells))
        
        return self.__startingCells[index]

    # assumes car can "teleport" using current velocity
    # as long as destination is in the grid and is not a boundary, it can go there
    def getNewCell(self, currentCell: Cell, velocity: Velocity) -> Cell:
        
        # get new coordinates
        row: int = currentCell.row + velocity.vertical
        col: int = currentCell.col + velocity.horizontal

        # check if cell is OOB
        if (row < 0 or row >= self.__dimension) or (col < 0 or col >= self.__dimension):
            return CellFactory.makeCell("#", row, col)

        # get the destination cell
        destination: Cell = self.theGrid[row][col]


        return destination

    def getFlatCellIterator(self) -> Iterator[Any]:
        return iter(self.theGrid.flat)

# private


    # testing methods
    def getAllStartingCells(self) -> list[Cell]:
        return self.__startingCells