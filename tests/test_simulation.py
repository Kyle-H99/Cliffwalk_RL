from classes.Grid import *
from classes.Agent import *
from classes.Episode import *
import unittest

def setReward(car:Car, cell:Cell, vel:Velocity, acc:int) -> None:
    action = car.getAction(cell, vel, acc)
    action.reward = 1

class TestSim(unittest.TestCase):

        # 0, -1 is #3
        # 0,0 is action #4
        # 0,1 is #5
        # 1,0 is #7

    def setUp(self) -> None:
        self.racetrack = Grid_NxN(6)
        self.racetrack.makeGrid([
            ["#", "#", "#", "#", "#", "#"],
            ["#", ".", "S", ".", ".", "#"],
            ["#", ".", ".", ".", ".", "#"],
            ["#", ".", ".", ".", ".", "#"],
            ["#", ".", ".", ".", ".", "#"],
            ["#", "F", "F", "F", "F", "#"],
        ])
        self.start:Cell = self.racetrack.theGrid[1][2]
        self.car:Car = Car(self.start, 0.1, self.racetrack)
        self.episode = Episode()


    def test_straightDown(self):

        # accelerate down
        c1: Cell = self.racetrack.theGrid[1][2]
        v1: Velocity = Velocity(0,0)
        a1: int = 5

        setReward(self.car, c1, v1, a1)

        # accelerate again
        c2: Cell = self.racetrack.theGrid[2][2]
        v2: Velocity = Velocity(0,1)
        a2: int = 5

        setReward(self.car, c2, v2, a2)

        # slow down one
        c3: Cell = self.racetrack.theGrid[4][2]
        v3: Velocity = Velocity(0,2)
        a3: int = 3

        setReward(self.car, c3, v3, a3)

        # now simulate a run
        # take action, update vel, check if finished, move car

        self.assertTrue(self.car.getCurrentCell(), self.start)
        self.assertEqual(self.car.getCurrentVelocity(), Velocity(0,0))

        action: CellAction = self.car.exploit()
        self.episode.addEvent(action, -1)
        self.car.updateVelocity(action)
        self.assertEqual(self.car.getCurrentVelocity(), Velocity(0,1))


        crashed:bool = self.car.moveCar()
        self.assertFalse(self.car.isFinished())
        self.assertFalse(crashed)
        self.assertEqual(self.car.getCurrentCell(), c2)

        # M2

        action: CellAction = self.car.exploit()
        self.episode.addEvent(action, -1)
        self.car.updateVelocity(action)
        self.assertEqual(self.car.getCurrentVelocity(), Velocity(0,2))

        crashed:bool = self.car.moveCar()
        self.assertFalse(self.car.isFinished())

        self.assertFalse(crashed)
        self.assertEqual(self.car.getCurrentCell(), c3)

        # M3

        action: CellAction = self.car.exploit()
        self.episode.addEvent(action, -1)
        self.car.updateVelocity(action)
        self.assertEqual(self.car.getCurrentVelocity(), Velocity(0,1))

        crashed:bool = self.car.moveCar()
        self.assertEqual(self.car.getCurrentCell(), self.racetrack.theGrid[5][2])
        self.assertTrue(self.car.isFinished())
        self.assertFalse(crashed)

        # check rewards are correct
        self.episode.updateQtables()
        val = 0.6
        for ep in self.episode:
            action:CellAction = ep[0]
            self.assertAlmostEqual(action.reward, val, 1)
            val += 0.1


    def test_boundaryResets(self):

        # accelerate right
        c1: Cell = self.racetrack.theGrid[1][3]
        v1: Velocity = Velocity(0,0)
        a1: int = 7

        setReward(self.car, c1, v1, a1)

        # hold
        c2: Cell = self.racetrack.theGrid[1][4]
        v2: Velocity = Velocity(1,0)
        a2: int = 4

        setReward(self.car, c2, v2, a2)

        self.car.setCurrentCell(c1)
        action = self.car.exploit()
        self.car.updateVelocity(action)

        self.car.moveCar()
        self.assertEqual(self.car.getCurrentVelocity(), Velocity(1,0))
        self.assertEqual(self.car.getCurrentCell(), c2)

        # M2
        action = self.car.exploit()
        self.car.updateVelocity(action)
        crashed: bool = self.car.moveCar()

        self.assertTrue(crashed)

        self.car.restartCar()

        self.assertTrue(self.car.getCurrentCell().type == CellType.STARTING)

