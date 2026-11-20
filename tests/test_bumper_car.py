from classes.BumperCar import *
from classes.Cell import *
from classes.Grid import *
from classes.helper_funcs import *
import unittest


class TestBumperCar(unittest.TestCase):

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
        self.car:BumperCar = BumperCar(self.racetrack.theGrid[1][2], 0.1, self.racetrack)
        self.start:Cell = self.car.getCurrentCell()
        self.table = self.car.getQTable()

    def test_reset(self):
        self.car.restartCar()

        self.assertEqual(self.car.getCurrentCell(), self.start) 
        self.assertEqual(self.car.getCurrentVelocity(), Velocity()
        )

    def test_moveCarValid(self):

        # get starting cell and velocity
        vel: Velocity = Velocity(1,2)

        # set them
        self.car.setCurrentCell(self.start)
        self.car.setCurrentVelocity(vel)

        #
        crashed: bool = self.car.moveCar()

        finish: Cell = self.car.getCurrentCell()
        compare: Cell = self.racetrack.theGrid[3][3]

        self.assertEqual(finish, compare)
        self.assertFalse(crashed)

        # make sure velocity didn't change
        self.assertEqual(self.car.getCurrentVelocity(), vel)

    def test_moveCarRestarts(self):
        
        # get starting cell and velocity
        vel: Velocity = Velocity(3,0)

        # set them
        self.car.setCurrentCell(self.start)
        self.car.setCurrentVelocity(vel)

        #
        crashed: bool = self.car.moveCar()
        finish: Cell = self.car.getCurrentCell()

        self.assertEqual(finish.type, CellType.BOUNDARY)
        self.assertTrue(crashed)

        self.car.restartCar()

        # make sure velocity didn't change
        self.assertEqual(self.car.getCurrentVelocity(), Velocity())

    def test_updateVelocity(self):
        action: CellAction = CellAction(2, 1)

        # get starting cell and velocity
        start: Cell = self.racetrack.theGrid[1][2]
        vel: Velocity = Velocity(1,1)

        # set them
        self.car.setCurrentCell(start)
        self.car.setCurrentVelocity(vel)

        # update
        self.car.updateVelocity(action)

        currentVel: Velocity = self.car.getCurrentVelocity()

        self.assertEqual(currentVel, Velocity(3,2))

    def test_isfinished(self):
        finish: Cell = self.racetrack.theGrid[5][1]
        self.car.setCurrentCell(finish)

        self.assertTrue(self.car.isFinished())

    def test_default_cons(self):
        self.assertEqual(len(self.table.keys()), 36* 25 * 11 * 11)
        
        for key in self.table.keys():
            actions = self.table[key]
            self.assertEqual(len(actions), 9)

            for action in actions:
                self.assertTrue(isinstance(action, CellAction))

            for index in range(len(actions)-1):
                self.assertNotEqual(actions[index], actions[index + 1])

    def test_breaks_ties(self):
        self.car.getBestAction(-5, -5)

        actions = self.table[(self.car.getCurrentCell(), self.car.getCurrentVelocity(), -5, -5)]

        self.assertEqual(len(actions), 9)

        rewards = np.array([action.reward for action in actions])
        indices = np.where(rewards == np.max(rewards))[0]

        self.assertEqual(len(indices), 9)

    def test_getBestAction(self):

        # update one of the actions to be the best
        # make sure the function returns this action
        cell:Cell = self.racetrack.theGrid[2][2]
        vel:Velocity = Velocity(0,1)


        # set reward
        self.table[(cell, vel, 1, 1)][5].reward = 10 #(0,1)

        self.car.setCurrentCell(cell)
        self.car.setCurrentVelocity(vel)

        action:CellAction = self.car.getBestAction(1, 1)

        self.assertEqual(action.horizontal, 0)
        self.assertEqual(action.vertical, 1)


        