from classes.Grid import *
import unittest

class TestGrid(unittest.TestCase):

    def setUp(self) -> None:
        self.racetrack = Grid_NxN(6)
        self.racetrack.makeGrid([
            ["#", "#", "#", "#", "#", "#"],
            ["#", ".", "S", "S", ".", "#"],
            ["#", ".", ".", ".", ".", "#"],
            ["#", ".", ".", ".", ".", "#"],
            ["#", ".", ".", ".", ".", "#"],
            ["#", "F", "F", "F", "F", "#"],
        ])

    def test_make(self):

        grid = self.racetrack.theGrid

        for i, row in enumerate(grid):
            for j, _ in enumerate(row):

                cell: Cell = grid[i][j]
                self.assertEqual(cell.row, i)
                self.assertEqual(cell.col, j)

        # check starting Cells
        startingCells: list[Cell] = self.racetrack.getAllStartingCells()

        for cell in startingCells:
            print(cell.label)
            self.assertEqual(cell.label, "S")

        self.assertEqual(startingCells[0].row, 1)
        self.assertEqual(startingCells[0].col, 2)

    def test_newCellValid(self):

        # get first starting cell
        start: Cell = self.racetrack.theGrid[1][2]

        # go left 1 down 2
        vel: Velocity = Velocity(-1, 2)

        ending: Cell | None = self.racetrack.getNewCell(start, vel)

        self.assertEqual(ending, self.racetrack.theGrid[3][1])

    def test_newCellOOB(self):
        # get first starting cell
        start: Cell = self.racetrack.theGrid[1][2]

        # go down 0 left 3
        vel: Velocity = Velocity(-3, 0)

        ending: Cell = self.racetrack.getNewCell(start, vel)

        #  1, -1
        self.assertTrue(ending.type, CellType.BOUNDARY)
        self.assertEqual(ending.row, 1)
        self.assertEqual(ending.col, -1)

 
    def test_Boundary(self):
        # get second starting cell
        start: Cell = self.racetrack.theGrid[1][3]

        # go right twice
        vel: Velocity = Velocity(2, 0)

        ending: Cell = self.racetrack.getNewCell(start, vel)

        self.assertEqual(ending, self.racetrack.theGrid[1][5])
        self.assertTrue(ending.type, CellType.BOUNDARY)

    def test_twoJumps(self):
        # get second starting cell
        start: Cell = self.racetrack.theGrid[1][3]

        # go down twice, left once
        vel: Velocity = Velocity(-1, 2)

        p1 = self.racetrack.getNewCell(start, vel)

        self.assertEqual(p1, self.racetrack.theGrid[3][2])

        # go down twice
        vel = Velocity(0, 2)

        ending = self.racetrack.getNewCell(p1, vel) # type: ignore

        self.assertEqual(ending, self.racetrack.theGrid[5][2])
