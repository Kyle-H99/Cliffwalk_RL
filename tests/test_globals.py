from classes.globals import *
from classes.Grid import *
from classes.BumperCar import *
import unittest

class TestHelpers(unittest.TestCase):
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
        self.trained:Car = Car(self.racetrack.theGrid[1][2], 0.1, self.racetrack)
        self.learner:BumperCar= BumperCar(self.racetrack.theGrid[1][3], 0.1, self.racetrack)


    def test_calcRelDistTest(self):
        diffHoriz, diffVert = calcRelPosition(self.trained.getCurrentCell(), self.learner.getCurrentCell())

        self.assertEqual((1,0), (diffHoriz, diffVert))

