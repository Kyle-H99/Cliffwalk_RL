from classes.Cell import *
from classes.CellType import *
from classes.CellFactory import *
import unittest

class TestCell(unittest.TestCase):

    def setUp(self) -> None:
        self.cell:Cell = CellFactory.makeCell(".", 0, 0)

    def test_Equality(self):

        c1:Cell = CellFactory.makeCell(".", 0, 0)
        c2:Cell = CellFactory.makeCell(".", 0, 1)
        c3:Cell = CellFactory.makeCell(".", 0, 0)

        self.assertEqual(c1, c3)
        self.assertNotEqual(c1, c2)

    def test_pathLabel(self):
        self.cell.setPathLabel("g")
        self.cell.resetPathLabel()

        self.assertEqual(self.cell.pathLabel, ".")

