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
        self.start:Cell = self.cliffwalk.theGrid[0][1]
        
    def test_init(self):

        shape = (len(self.spec), len(self.spec[0]))
        self.assertEqual(shape, self.cliffwalk.theGrid.shape)

        # check starting Cells
        startingCells: list[Cell] = self.cliffwalk.startingCells

        self.assertEqual(startingCells[0], self.cliffwalk.theGrid[0][1])

    def test_showTest(self):

        self.cliffwalk.showStates()
        
    def test_newCellValid(self):

        # get cell
        start: Cell = self.cliffwalk.theGrid[4][1]

        # go up 1
        action:CellAction = CellAction(1,0)

        end:Cell = self.cliffwalk.getNewCell(start, *action.getCoords())

        self.assertEqual(end, self.cliffwalk.theGrid[5][1])

    def test_CliffUp(self):

        start: Cell = self.cliffwalk.theGrid[0][1]

        # go up
        end = self.cliffwalk.getNewCell(start, *(0,1))

        self.assertEqual(end, self.cliffwalk.theGrid[0][2])

        self.assertTrue(end.type, CellType.CLIFF)

    def test_CliffLeft(self):

        start: Cell = self.cliffwalk.theGrid[0][12]

        # go left
        end = self.cliffwalk.getNewCell(start, *(0,-1))

        self.assertEqual(end, self.cliffwalk.theGrid[0][11])

        self.assertTrue(end.type, CellType.CLIFF)

    def test_cliffDistWithin(self):

        start:Cell = self.cliffwalk.theGrid[2][2]
        dist:float = self.cliffwalk.getCliffDistanceWeighted(start, (-1,0), 3)

        self.assertEqual(dist, 1/2)

    def test_cliffDistOOB(self):
        
        start:Cell = self.cliffwalk.theGrid[3][6]
        dist:float = self.cliffwalk.getCliffDistanceWeighted(start, (1,0), 5)

        self.assertEqual(dist, 0)

    def test_cliffClear(self):

        start:Cell = self.cliffwalk.theGrid[5][1]
        dist:float = self.cliffwalk.getCliffDistanceWeighted(start, (-1,0), 4)

        self.assertEqual(dist, 0)

    def test_validCoordsStart(self):

        cell:Cell = self.cliffwalk.theGrid[0][1]
        coords:list[tuple[int,int]] = self.cliffwalk.getValidActionsFromCell(cell)

        compare:list[tuple[int,int]] = [(0,-1),(0,1),(1,0)]

        self.assertEqual(set(coords), set(compare))

    def test_validCoordsMiddle(self):

        cell:Cell = self.cliffwalk.theGrid[2][2]
        coords:list[tuple[int,int]] = self.cliffwalk.getValidActionsFromCell(cell)

        compare:list[tuple[int,int]] = [(0,-1),(0,1),(1,0), (-1,0)]

        self.assertEqual(set(coords), set(compare))

    def test_validCoordsBRight(self):

        cell:Cell = self.cliffwalk.theGrid[5][12]
        coords:list[tuple[int,int]] = self.cliffwalk.getValidActionsFromCell(cell)

        # decrease col, decrease row
        compare:list[tuple[int,int]] = [(0,-1),(-1,0)]

        self.assertEqual(set(coords), set(compare))

    def test_distToFinish1(self):

        dist:tuple[int,int] = self.cliffwalk.getDistancesToFinish(self.start)
        self.assertEqual(dist, (0,10))
        
    def test_distToFinishOnFinish(self):

        dist:tuple[int,int] = self.cliffwalk.getDistancesToFinish(self.cliffwalk.theGrid[0][11])
        self.assertEqual(dist, (0,0))

    def test_distToFinish2(self):

        dist:tuple[int,int] = self.cliffwalk.getDistancesToFinish(self.cliffwalk.theGrid[3][12])
        self.assertEqual(dist, (3,1))


    def test_featureVectorStart(self):
        self.spec = [
            [".", "S", "C", "C", "C", "C", "C", "C", "C", "C", "C", "F", "."],
            [".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "."],
            [".", ".", ".", ".", "C", "C", ".", ".", ".", ".", ".", ".", "."],
            [".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "."],
            [".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "."],
            [".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "."],
        ]

        self.cliffwalk = Grid_NxN(self.spec)
        self.start:Cell = self.cliffwalk.theGrid[0][1]

        featuresND:np.ndarray = self.cliffwalk.getFeatureVector(self.start, 5)

        self.assertEqual(featuresND.size, 8)
        self.assertEqual(featuresND[0], 1)

        # up down right left
        self.assertEqual(featuresND[1], 0)
        self.assertEqual(featuresND[2], 0)
        self.assertEqual(featuresND[3], 1)
        self.assertEqual(featuresND[4], 0)

        # rows and cols to finish
        self.assertEqual(featuresND[5], 0)
        self.assertEqual(featuresND[6], 10/10)

        # cliff
        self.assertEqual(featuresND[7], 0)

    def test_featureVectorMiddle(self):

        self.spec = [
            [".", "S", "C", "C", "C", "C", "C", "C", "C", "C", "C", "F", "."],
            [".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "."],
            [".", ".", ".", ".", "C", "C", ".", ".", ".", ".", ".", ".", "."],
            [".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "."],
            [".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "."],
            [".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "."],
        ]

        self.cliffwalk = Grid_NxN(self.spec)
        self.start:Cell = self.cliffwalk.theGrid[0][1]

        featuresND:np.ndarray = self.cliffwalk.getFeatureVector(self.cliffwalk.theGrid[2][6], 5)

        self.assertEqual(featuresND.size, 8)
        self.assertEqual(featuresND[0], 1)

        # increase row, decrease row, inc col, dec col
        self.assertEqual(featuresND[1], 0)
        self.assertEqual(featuresND[2], 1/2)
        self.assertEqual(featuresND[3], 0)
        self.assertEqual(featuresND[4], 1)

        # rows and cols to finish
        self.assertEqual(featuresND[5], 2/10)
        self.assertEqual(featuresND[6], 5/10)

    def test_actionRewardMapStart(self):

        weights:np.ndarray = np.ones(8)
        map:dict[tuple[int,int], float] = self.cliffwalk.getMapActionValues(self.start, 5, weights)

        compareKeys:set[tuple[int,int]] = set(((0,-1),(1,0),(0,1)))
        self.assertEqual(set(map.keys()), compareKeys)

        # first features going left
        features:np.ndarray = self.cliffwalk.getFeatureVector(self.cliffwalk.theGrid[0][0], 5)
        self.assertEqual(np.dot(weights, features), sum([1, 0, 0, 1/2, 0, 0/10, 11/10, 0]))

        # features right
        features:np.ndarray = self.cliffwalk.getFeatureVector(self.cliffwalk.theGrid[0][2], 5)
        self.assertEqual(np.dot(weights, features), sum([1, 0, 0, 1, 0, 0/10, 9/10, 1]))

        # down
        features:np.ndarray = self.cliffwalk.getFeatureVector(self.cliffwalk.theGrid[1][1], 5)
        self.assertEqual(np.dot(weights, features), sum([1, 0, 0, 0, 0, 1/10, 10/10, 0]))


