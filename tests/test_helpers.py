from classes.Grid import *
from classes.Agent import *
from classes.AgentFuncApprox import AgentFuncApprox
from classes.Episode import *
from classes.helper_funcs import *
from classes.AgentDecayEp import AgentDecayEp
import unittest

class TestSim(unittest.TestCase):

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
        self.finish:Cell = self.cliffwalk.theGrid[0][11]
        self.agent:Agent = Agent(self.start, 0.1, self.cliffwalk)
        self.table: dict[Cell, dict[tuple[int, int], CellAction]] = self.agent.getQTable()

        self.agentFunc:AgentFuncApprox = AgentFuncApprox(self.start, 0.1, self.cliffwalk, 5)

    def test_MC(self):

        episode:Episode = generateEpisodeMC(self.agent, 1, 0.1)

        # . finish cell shouldn't get an update
        for action in self.agent.qTable[self.finish].values():
            self.assertEqual(action.estimatedReturn, 0)

        print(len(episode))

    def test_singleSarsa(self):

        episode:Episode = generateEpisodeSarsa(self.agent, 1.0, 0.1)

        #  finish cell shouldn't get an update
        for action in self.agent.qTable[self.finish].values():
            self.assertEqual(action.estimatedReturn, 0)

        print(len(episode))

    def test_singleQ(self):

        episode:Episode = generateEpisodeQLearning(self.agent, 1.0, 0.1)

        #  finish cell shouldn't get an update
        for action in self.agent.qTable[self.finish].values():
            self.assertEqual(action.estimatedReturn, 0)

        print(len(episode))

    def test_multipleRunsMC(self):

        params: dict[str, object] = {
            "agent": self.agent,
            "discountRate" : 1,
            "learningRate" : 0.1
        }

        stepsPerEpisode:np.ndarray
        stepsPerEpisode = trainSingleAgent(generateEpisodeMC, 5, params)[0]

        print(stepsPerEpisode)

    def test_multipleRunsSarsa(self):
        params: dict[str, object] = {
            "agent": self.agent,
            "discountRate" : 1,
            "learningRate" : 0.1
        }

        stepsPerEpisode:np.ndarray
        stepsPerEpisode = trainSingleAgent(generateEpisodeSarsa, 10, params)[0]

        print(stepsPerEpisode)

    def test_multipleQLearning(self):
        params: dict[str, object] = {
            "agent": self.agent,
            "discountRate" : 1,
            "learningRate" : 0.1
        }

        stepsPerEpisode:np.ndarray
        stepsPerEpisode = trainSingleAgent(generateEpisodeQLearning, 10, params)[0]

        print(stepsPerEpisode)

    def test_singleSemiGrad(self):

        semiGradrewardsPerEpisode:list[float] = generateEpisodeSemiGradSarsa(self.agentFunc, 1.0, 0.1, np.zeros(8))
        print(len(semiGradrewardsPerEpisode))

    def test_multipleSemiGrad(self):

        params: dict[str, object] = {
            "agent": self.agentFunc,
            "discountRate" : 1,
            "learningRate" : 0.1,
            "weights" : np.zeros(8)
        }

        steps, rewards = trainSemiGradSarsa(10, params)

        print(f"steps: {steps}")
        print(f"rewards: {rewards}")
        print(f"weights: {params["weights"]}")

    def test_decayingMC(self):

        start = 0.3
        floor = 0.01
        targetEpisode = 400
        decayRate = (floor / start) ** (1 / targetEpisode)

        self.decaying:AgentDecayEp = AgentDecayEp(self.start, 0.3, self.cliffwalk, decayRate)

        for i in range(400):
            self.assertAlmostEqual(self.decaying.epsilon, start * decayRate**i, 10)
            _ = generateEpisodeMC(self.decaying, 1.0, 0.1)

        # stops decaying for last 100
        for _ in range(400,501):
            self.assertAlmostEqual(self.decaying.epsilon, start * decayRate**400, 10)
            _ = generateEpisodeMC(self.decaying, 1.0, 0.1)

    def test_decayingSarsa(self):

        start = 0.3
        floor = 0.01
        targetEpisode = 400
        decayRate = (floor / start) ** (1 / targetEpisode)

        self.decaying:AgentDecayEp = AgentDecayEp(self.start, 0.3, self.cliffwalk, decayRate)


        for i in range(400):
            self.assertAlmostEqual(self.decaying.epsilon, start * decayRate**i, 10)
            _ = generateEpisodeSarsa(self.decaying, 1.0, 0.1)

    def test_simResetsDecay(self):

        start = 0.3
        floor = 0.01
        targetEpisode = 400
        decayRate = (floor / start) ** (1 / targetEpisode)

        self.decaying:AgentDecayEp = AgentDecayEp(self.start, 0.3, self.cliffwalk, decayRate)

        params:dict[str, object] = {
            "agent" : self.decaying,
            "learningRate" : 0.1,
            "discountRate" : 1
        }
        
        trainMultipleSims(generateEpisodeSarsa, episodes=1, sims=3, callableParams=params)

        # should only be discounted once, the sim reset then had 1 episode

        self.assertEqual(self.decaying.epsilon, start * decayRate)





