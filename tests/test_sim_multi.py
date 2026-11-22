from classes.Grid import *
from classes.Agent import *
from classes.Episode import *
from classes.helper_funcs import *
import unittest

def setReward(car:BumperCar, cell:Cell, vel:Velocity, relHor:int, relVert:int, acc:int) -> None:
    action = car.getAction(cell, vel, relHor, relVert, acc)
    action.reward = 10

class TestSim(unittest.TestCase):

        # 0, -1 is #3
        # 0,0 is action #4
        # 0,1 is #5
        # 1,0 is #7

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
        self.learner:BumperCar = BumperCar(self.racetrack.theGrid[1][3], 0.1, self.racetrack)
        self.qtable = self.learner.getQTable()
        self.episode = Episode()


    def test_downFromStart(self):

        # accelerate down
        c1: Cell = self.racetrack.theGrid[1][3]
        v1: Velocity = Velocity(0,0)
        a1: int = 5

        setReward(self.learner, c1, v1, 1, 0, a1)

        # accelerate again
        c2: Cell = self.racetrack.theGrid[2][3]
        v2: Velocity = Velocity(0,1)
        a2: int = 5

        setReward(self.learner, c2, v2, 1, 1, a2)

        # slow down one
        c3: Cell = self.racetrack.theGrid[4][3]
        v3: Velocity = Velocity(0,2)
        a3: int = 3

        setReward(self.learner, c3, v3, 1, 3, a3)

        # now simulate a run
        # take action, update vel, check if finished, move car

        self.assertEqual(self.learner.getCurrentVelocity(), Velocity(0,0))

        action: CellAction = self.learner.getBestAction(1, 0)
        self.assertEqual(action.reward, 10)
        self.episode.addEvent(action, 10)
        self.learner.updateVelocity(action)
        self.assertEqual(self.learner.getCurrentVelocity(), Velocity(0,1))


        crashed:bool = self.learner.moveCar()
        self.assertFalse(self.learner.isFinished())
        self.assertFalse(crashed)
        self.assertEqual(self.learner.getCurrentCell(), c2)

        # M2

        action: CellAction = self.learner.getBestAction(1, 1)
        self.episode.addEvent(action, 10)
        self.learner.updateVelocity(action)
        self.assertEqual(self.learner.getCurrentVelocity(), Velocity(0,2))

        crashed:bool = self.learner.moveCar()
        self.assertFalse(self.learner.isFinished())

        self.assertFalse(crashed)
        self.assertEqual(self.learner.getCurrentCell(), c3)

        # M3

        action: CellAction = self.learner.getBestAction(1, 3)
        self.episode.addEvent(action, 10)
        self.learner.updateVelocity(action)
        self.assertEqual(self.learner.getCurrentVelocity(), Velocity(0,1))

        crashed:bool = self.learner.moveCar()
        self.assertEqual(self.learner.getCurrentCell(), self.racetrack.theGrid[5][3])
        self.assertTrue(self.learner.isFinished())
        self.assertFalse(crashed)

        # check rewards are correct
        self.episode.updateQtables()
        val = 12
        for ep in self.episode:
            action:CellAction = ep[0]
            print(action.reward)
            self.assertAlmostEqual(action.reward, val, 1)
            val -= 1


    def test_trainedMoves(self):

        # accelerate down
        c1: Cell = self.racetrack.theGrid[1][3]
        v1: Velocity = Velocity(0,0)
        a1: int = 5

        setReward(self.learner, c1, v1, 1, 0, a1)

        # trained car moves down

        # accelerate again
        c2: Cell = self.racetrack.theGrid[2][3]
        v2: Velocity = Velocity(0,1)
        a2: int = 5

        setReward(self.learner, c2, v2, 1, 0, a2)

        # moved car matches

        # slow down one
        c3: Cell = self.racetrack.theGrid[4][3]
        v3: Velocity = Velocity(0,2)
        a3: int = 3

        setReward(self.learner, c3, v3, 1, 0, a3)

        # now simulate a run
        # take action, update vel, check if finished, move car

        relHor, relVer = calcRelPosition(self.trained.getCurrentCell(), self.learner.getCurrentCell())

        self.assertEqual((relHor, relVer), (1,0))

        action: CellAction = self.learner.getBestAction(relHor, relVer)
        self.assertEqual(action.reward, 10)
        self.learner.updateVelocity(action)
        self.assertEqual(self.learner.getCurrentVelocity(), Velocity(0,1))
        crashed:bool = self.learner.moveCar()
        self.assertEqual(self.learner.getCurrentCell(), c2)

        # move trained one down
        self.trained.setCurrentCell(self.racetrack.theGrid[2][2])

        # M2

        relHor, relVer = calcRelPosition(self.trained.getCurrentCell(), self.learner.getCurrentCell())

        self.assertEqual((relHor, relVer), (1,0))

        action: CellAction = self.learner.getBestAction(relHor, relVer)
        self.learner.updateVelocity(action)
        self.assertEqual(self.learner.getCurrentVelocity(), Velocity(0,2))

        crashed:bool = self.learner.moveCar()
        self.assertEqual(self.learner.getCurrentCell(), c3)

        # move trained two down
        self.trained.setCurrentCell(self.racetrack.theGrid[4][2])

        # M3

        relHor, relVer = calcRelPosition(self.trained.getCurrentCell(), self.learner.getCurrentCell())

        self.assertEqual((relHor, relVer), (1,0))

        action: CellAction = self.learner.getBestAction(relHor, relVer)

        self.learner.updateVelocity(action)
        self.assertEqual(self.learner.getCurrentVelocity(), Velocity(0,1))

        crashed:bool = self.learner.moveCar()
        self.assertEqual(self.learner.getCurrentCell(), self.racetrack.theGrid[5][3])
        self.assertTrue(self.learner.isFinished())
        self.assertFalse(crashed)