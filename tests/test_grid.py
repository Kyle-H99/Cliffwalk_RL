from classes.Grid import *
from classes.CellAction import *
import unittest

class TestGrid(unittest.TestCase):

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
        
    def test_init(self):

        shape = (len(self.spec), len(self.spec[0]))
        self.assertEqual(shape, self.cliffwalk.theGrid.shape)

        # check starting Cells
        startingCells: list[Cell] = self.cliffwalk.startingCells

        self.assertEqual(startingCells[0], self.cliffwalk.theGrid[0][1])

    def test_showTest(self):

        self.cliffwalk.showStates()
        

    def test_newCellValid(self):

        # get first starting cell
        start: Cell = self.cliffwalk.theGrid[4][1]

        # go up 1
        action:CellAction = CellAction(0,1)

        end:Cell = self.cliffwalk.getNewCell(start, action)

        self.assertEqual(end, self.cliffwalk.theGrid[5][1])

 
    def test_Boundary(self):
        # get second starting cell
        start: Cell = self.cliffwalk.theGrid[1][1]


        ending: Cell = self.cliffwalk.getNewCell(start, CellAction(-1,0))

        self.assertEqual(ending, self.cliffwalk.theGrid[1][0])
        self.assertTrue(ending.type, CellType.BOUNDARY)

    def test_Cliff(self):

        start: Cell = self.cliffwalk.theGrid[1][1]

        end = self.cliffwalk.getNewCell(start, CellAction(1,0))

        self.assertEqual(end, self.cliffwalk.theGrid[1][2])

        self.assertTrue(end.type, CellType.CLIFF)


