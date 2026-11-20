from classes.Velocity import *
from classes.Cell import *
from classes.CellFactory import *
import unittest

class TestVelocity(unittest.TestCase):

    def setUp(self) -> None:
        self.cells: list[Cell] = [CellFactory.makeCell(".",i, j) for i in range(0,3) for j in range(0,3)]

    def test_default_cons(self):
        vel = Velocity()
        self.assertTrue(vel.horizontal == 0 and vel.vertical == 0)

    def test_custom_cons(self):
        vel = Velocity(2,3)
        self.assertTrue(vel.horizontal == 2 and vel.vertical == 3)

    def test_eq(self):
        vel1 = Velocity(3,2)
        vel2 = Velocity(3,2)
        vel3 = Velocity(2,2)

        self.assertEqual(vel1, vel2)
        self.assertNotEqual(vel2, vel3)

    def test_update_valid(self):
        action = CellAction(2, 3)
        vel = Velocity()
        vel = vel.update(action)

        self.assertEqual(vel.horizontal, 2)
        self.assertEqual(vel.vertical, 3)

    def test_update_invalid(self):
        negative = CellAction(-1, -1)
        positive = CellAction(4, 4)

        vel = Velocity()
        vel = vel.update(negative)

        self.assertEqual(vel.horizontal, 0)
        self.assertEqual(vel.vertical, 0)

        vel.update(positive)
        self.assertEqual(vel.horizontal, 0)
        self.assertEqual(vel.vertical, 0)

    def test_vel34(self):
        action = CellAction(1, 1)
        vel = Velocity(3,4)

        vel = vel.update(action)

        self.assertEqual(vel.horizontal, 4)
        self.assertEqual(vel.vertical, 4)