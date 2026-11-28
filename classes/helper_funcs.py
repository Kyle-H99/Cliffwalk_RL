from classes.Agent import Agent
from classes.AgentFuncApprox import AgentFuncApprox
from classes.Episode import Episode
from classes.CellAction import CellAction
from classes.globals import *
import pandas as pd
import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from collections.abc import Callable
from matplotlib.ticker import MaxNLocator

def generateEpisodeMC(agent:Agent, discountRate:float, learningRate:float) -> Episode:
    """
    - updates actions with MC within method; after episode
    """

    episode: Episode = Episode(discountRate, learningRate)
    agent.restartPosition()

    while True:

        # follow the e-greedy policy
        action: CellAction = agent.determineAction()
        agent.moveAgent(action.getCoords())

        # get reward for arriving at new cell
        reward:int = agent.currentCell.reward

        # add episode
        episode.addEvent(action, reward)

        if agent.isFinished():
            episode.updateMC()
            return episode

        if agent.currentCell.type == CellType.CLIFF:
            agent.restartPosition()

def generateEpisodeSarsa(agent:Agent, discountRate:float, learningRate:float) -> Episode:
    """
    - if we are at finish, end; actions in that state do not get updated
    """

    agent.restartPosition()
    episode:Episode = Episode(0,0) # only used for storing actions
    action:CellAction = agent.determineAction()

    while True:

        # move according to policy
        agent.moveAgent(action.getCoords())

        # get reward for moving to current state
        thisReward:int = agent.currentCell.reward

        episode.addEvent(action, thisReward)

        # if we finished, update the action that brought us here, return = 0
        # end episode
        if agent.currentCell.type == CellType.FINISH:
            action.updateTD(reward=thisReward, theReturn=0, learningRate=learningRate, discountRate=discountRate)
            return episode

        # if at a boundary or cliff, restart car
        if agent.currentCell.type == CellType.CLIFF:
            agent.restartPosition()

        # observe next action, don't move yet
        nextAction:CellAction = agent.determineAction()

        # get bootstrapped return
        bootstrappedReturn:float = nextAction.estimatedReturn

        # update current action
        action.updateTD(reward=thisReward, theReturn=bootstrappedReturn, discountRate=discountRate, learningRate=learningRate)

        # update action for next loop
        action = nextAction

def generateEpisodeQLearning(agent:Agent, discountRate:float, learningRate:float) -> Episode:
    """
    - if we are at finish, end; actions in that state do not get updated
    - we do not need to save our previous action because we are off policy now
    """

    agent.restartPosition()
    episode:Episode = Episode(0,0) # only used for storing actions
    
    while True:

        # move according to policy
        action:CellAction = agent.determineAction()
        agent.moveAgent(action.getCoords())

        # get reward for moving to current state
        thisReward:int = agent.currentCell.reward

        episode.addEvent(action, thisReward)

        # if we finished, update the action that brought us here, return = 0
        # end episode
        if agent.currentCell.type == CellType.FINISH:
            action.updateTD(reward=thisReward, theReturn=0, learningRate=learningRate, discountRate=discountRate)
            return episode

        # if at a boundary or cliff, restart car
        if agent.currentCell.type == CellType.CLIFF:
            agent.restartPosition()

        # assume next action is the best action, off policy Q learning
        nextAction:CellAction = agent.getBestAction()

        # get bootstrapped return
        bootstrappedReturn:float = nextAction.estimatedReturn

        # update current action
        action.updateTD(reward=thisReward, theReturn=bootstrappedReturn, discountRate=discountRate, learningRate=learningRate)

def trainSingleAgent(func:Callable[..., Episode], loops:int, params: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
    """
    - first array is the number of steps per episode, dimension= 1 X loops
    - second array is sum of rewards per episode
    """
    steps: np.ndarray = np.empty((loops))
    rewards: np.ndarray = np.empty((loops))

    for i in range(loops):
 
        episode: Episode = func(**params)
        steps[i] = len(episode)
        rewards[i] = episode.getSumOfRewards()

    return steps, rewards

def trainSemiGradSarsa(episodes:int, params:dict[str, object]) -> tuple[np.ndarray, np.ndarray]:

    stepsPerEpisode:np.ndarray = np.empty(episodes)
    rewardsPerEpisode:np.ndarray = np.empty(episodes)

    for i in range(episodes):

        if i > 0:
            assert np.any(params["weights"] != 0)

        rewards:list[float] = generateEpisodeSemiGradSarsa(**params) #type:ignore

        stepsPerEpisode[i] = len(rewards)
        rewardsPerEpisode[i] = sum(rewards)

        print(f"episode {i} done")

    return stepsPerEpisode, rewardsPerEpisode


def trainAverageMultipleRuns(func:Callable[..., Episode], loops:int, sims:int, params: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
 
     steps: np.ndarray = np.empty((sims, loops))
     rewards: np.ndarray = np.empty((sims, loops))
     agent:Agent = params["agent"] #type:ignore
 
     for sim in range(sims):
 
        agent.resetQTable()

        assert all(
            action.estimatedReturn == 0.0
            for actions in agent.qTable.values()
            for action in actions.values()
        ), f"Q-table not fully reset at sim {sim}"
        

        thisSteps, thisRewards = trainSingleAgent(func, loops, params)
        steps[sim] = thisSteps
        rewards[sim] = thisRewards
 
     steps = steps.mean(axis=0)
     rewards = rewards.mean(axis=0)
 
     return steps, rewards

def generateEpisodeSemiGradSarsa(agent:AgentFuncApprox, discountRate:float, learningRate:float, weights:np.ndarray) -> list[float]:
    """
    - returns a list of rewards
    - learns with given weights, does not reset them
    """

    episode:list[float] = []
    agent.restartPosition()
    action:tuple[int,int] = agent.determineAction(weights)    

    while True:

        # print(f"current cell {agent.getCurrentCell()}, action: {action}")

        # action value of current state and action
        actionValue:float = agent.wrappedAgent.grid.getActionValue(agent.getCurrentCell(), action, agent.visionDistance, weights)

        # move according to policy
        agent.moveAgent(action)

        # get reward for moving to current state
        thisReward:int = agent.getCurrentCell().reward

        # gradient
        gradient:np.ndarray = agent.wrappedAgent.grid.getFeatureVector(agent.getCurrentCell(), agent.visionDistance)

        episode.append(thisReward)

        # if we finished, update the action that brought us here, return = 0
        # end episode
        if agent.getCurrentCell().type == CellType.FINISH:
            updateWeights(weights, learningRate, discountRate, thisReward, 0, actionValue, gradient)
            return episode

        # if at a boundary or cliff, restart car
        if agent.getCurrentCell().type == CellType.CLIFF:
            agent.restartPosition()

        # observe next action, don't move yet
        nextAction:tuple[int,int] = agent.determineAction(weights)

        # get bootstrapped return
        bootstrappedReturn:float = agent.wrappedAgent.grid.getActionValue(agent.getCurrentCell(), nextAction, agent.visionDistance, weights)

        # update current action
        updateWeights(weights, learningRate, discountRate, thisReward, bootstrappedReturn, actionValue, gradient)

        # update action for next loop
        action = nextAction



def graphSeries(data: NDArray[np.float64], filename:str, graphTitle:str, yLabel:str):
    dataSeries = pd.Series(data)

    plt.plot(dataSeries.index, dataSeries.values)
    plt.xlabel("Episode")
    plt.ylabel(yLabel)
    # plt.yscale("log")
    plt.title(graphTitle)
    plt.ticklabel_format(style="plain", axis="x")

    #plt.gca().xaxis.set_major_locator(MaxNLocator(nbins=10))
    #plt.gca().yaxis.set_major_locator(MaxNLocator(nbins=10))

    plt.savefig(f"./figs/{filename}.pdf", bbox_inches="tight")
    plt.show()

def updateWeights(weights:np.ndarray, learningRate:float, discountRate:float, reward:int, bootstrappedReturn:float, actionValue:float, gradient:np.ndarray) -> None:
    """
    updates weights in place
    """

    weights[:] = weights + learningRate * (reward + discountRate * bootstrappedReturn - actionValue) * gradient
