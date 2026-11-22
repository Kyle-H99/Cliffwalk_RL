from classes.Agent import Agent
from classes.Episode import Episode
from classes.CellAction import CellAction
from classes.globals import *
import pandas as pd
import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from collections.abc import Callable

def generateEpisodeMC(agent:Agent, discountFactor:float, learningRate:float) -> Episode:

    episode: Episode = Episode(discountFactor, learningRate)
    agent.restartAgent()

    while True:

        # follow the e-greedy policy
        action: CellAction = agent.takeAction()
        agent.moveAgent(action)

        # get reward for arriving at new cell
        reward:int = agent.currentCell.reward

        # add episode
        episode.addEvent(action, reward)

        if agent.isFinished():
            break

        if agent.currentCell.type in [CellType.CLIFF, CellType.BOUNDARY]:
            agent.restartAgent()

    return episode

def genEpisodeNewWorld(Agent:Agent) -> Episode:
    raise NotImplementedError
    episode: Episode = Episode()
    agent.restartAgent()

    while True:

        action: CellAction = agent.takeAction()
        agent.updateVelocity(action)
        crashed: bool = agent.moveAgent()

        # get reward for arriving at new cell
        reward:int = agent.getCurrentCell().getReward()

        # add episode
        episode.addEvent(action, reward)

        # new conditions
        if agent.getCurrentCell().type == CellType.RIGHT:
            agent.updateVelocity(CellAction(1,0,0))

        if agent.getCurrentCell().type == CellType.TELEPORT:
            agent.setCurrentCell(agent.grid.theGrid[7][8])

        if agent.getCurrentCell().type == CellType.MUD:
            agent.updateVelocity(CellAction(-1, -1,0))

        if crashed:
            agent.restartAgent()
            continue

        if agent.isFinished():
            break

    return episode

def generateEpisodeTD(agent:Agent, discountFactor:float, learningRate:float) -> None:

    agent.restartAgent()
    action:CellAction = agent.takeAction()

    while True:

        # move agent and get reward
        agent.moveAgent(action)
        reward:int = agent.currentCell.reward

        # if we finished, end episode and update with reward = 0
        if agent.currentCell.type == CellType.FINISH:
            action.updateTD(reward=reward, theReturn=0, discount=discountFactor, learningRate=learningRate)
            return

        # if action brings us to a boundary or cliff, restart car
        if agent.currentCell.type in [CellType.CLIFF, CellType.BOUNDARY]:
            agent.restartAgent()

        # get next action, but don't take it yet
        nextAction:CellAction = agent.takeAction()

        # get bootstrapped return
        boostrappedReturn:float = nextAction.estimatedReturn

        # update current action
        action.updateTD(reward=reward, theReturn=boostrappedReturn, discount=discountFactor, learningRate=learningRate)

def trainSingleAgent(func:Callable[[Agent], Episode], Agent: Agent, loops: int) -> list[int]:
    raise NotImplementedError
    stepsPerEpisode: list[int] = []
    for _ in range(loops):

        episode: Episode = func(Agent)
        stepsPerEpisode.append(len(episode))

        # update q table
        episode.updateQtables()


    return stepsPerEpisode

def graphSeries(stepsPerEp: NDArray[np.float64], filename:str, graphTitle:str):
    raise NotImplementedError
    data = pd.Series(stepsPerEp)

    plt.plot(data.index, data.values)
    plt.xlabel("Episode")
    plt.ylabel("Steps per Episode")
    plt.yscale("log")
    plt.title(graphTitle)
    plt.ticklabel_format(style="plain", axis="x")

    plt.savefig(f"./figs/{filename}.pdf", bbox_inches="tight")
    plt.show()
