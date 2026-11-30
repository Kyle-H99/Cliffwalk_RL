from .Agent import *
import numpy as np

# has one assigned start cell, doesn't change
class AgentDecayEp(Agent):
    def __init__(self, start:Cell, epsilon: float, grid: Grid_NxN, decayRate:float) -> None:
        super().__init__(start, epsilon, grid)

        self.decayRate:float = decayRate
        self.startingEpsilon:float = epsilon

    def decayEpsilon(self) -> None:

        self.epsilon = max(0.01, self.epsilon * self.decayRate)

    def resetEpsilon(self) -> None:
        self.epsilon = self.startingEpsilon