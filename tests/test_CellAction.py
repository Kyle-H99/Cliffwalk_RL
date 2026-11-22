from classes.CellAction import *
from classes.CellFactory import *
from classes.CellType import *
import unittest

class TestCellAction(unittest.TestCase):

    def setUp(self) -> None:
        self.cells: list[Cell] = [CellFactory.makeCell(".", i, j) for i in range(0,3) for j in range(0,3)]

    def test_hashDupes(self):

        # cell actions are identified by their unique mememory addres. no two actions should ever be the same since they all have different hor & vertical actions, and different velocities associated with them
        action: CellAction = CellAction(0, 0)
        action2: CellAction = CellAction(0, 0)

        cset: set[CellAction] = set()

        cset.add(action)
        cset.add(action2)
        self.assertEqual(len(cset), 2)

    def test_hashSameCellDiffAcc(self):

        action: CellAction = CellAction(0, 0)
        action2: CellAction = CellAction(0, 1)

        cset: set[CellAction] = set()

        cset.add(action)
        cset.add(action2)
        self.assertEqual(len(cset), 2)

    def test_hashDiffCellSameAcc(self):

        action: CellAction = CellAction(0, 0)
        action2: CellAction = CellAction(0, 0)

        cset: set[CellAction] = set()

        cset.add(action)
        cset.add(action2)
        self.assertEqual(len(cset), 2)

    def test_rewardUpdates(self):

        action: CellAction = CellAction(0, 0)
        action.updateMC(10, 0.1)
        self.assertEqual(action.estimatedReturn, 1)

        action.updateMC(10, 0.1)
        self.assertEqual(action.estimatedReturn, 1.9)