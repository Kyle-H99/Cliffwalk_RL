from classes.Agent import Agent
from classes.AgentFuncApprox import AgentFuncApprox
from classes.AgentDecayEp import AgentDecayEp
from classes.Episode import Episode
from classes.CellAction import CellAction
from classes.globals import *
import pandas as pd
import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from collections.abc import Callable
import seaborn as sns
import pandas as pd
from copy import deepcopy
from joblib import Parallel, delayed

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
            break

        if agent.currentCell.type == CellType.CLIFF:
            agent.restartPosition()

    if isinstance(agent, AgentDecayEp):
        agent.decayEpsilon()

    return episode
            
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
            break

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

    
    if isinstance(agent, AgentDecayEp):
        agent.decayEpsilon()

    return episode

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

def trainSingleAgent(func:Callable[..., Episode], episodes:int, optimalPolicyInterval: int, callableParams: dict[str, object]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    - first array is the number of steps per episode, dimension= 1 X loops
    - second array is sum of rewards per episode
    - third array is the length of the optimal policy learned every interval
    """
    steps: np.ndarray = np.empty(episodes)
    rewards: np.ndarray = np.empty(episodes)
    optimalPolicyLengths: np.ndarray = np.empty(episodes // optimalPolicyInterval)

    for i in range(episodes):
 
        episode: Episode = func(**callableParams)
        steps[i] = len(episode)
        rewards[i] = episode.getSumOfRewards()
        agent:Agent = callableParams["agent"] #type:ignore

        # do optimal policy and save length
        if (i + 1) % optimalPolicyInterval == 0:
            cells:list[Cell] = agent.followBestPolicy(show=False)
            optimalPolicyLengths[i // optimalPolicyInterval] = len(cells)

    return steps, rewards, optimalPolicyLengths

def trainSemiGradSarsa(episodes:int, params:dict[str, object]) -> tuple[np.ndarray, np.ndarray]:

    stepsPerEpisode:np.ndarray = np.empty(episodes)
    rewardsPerEpisode:np.ndarray = np.empty(episodes)

    for i in range(episodes):

        # if i > 0:
        #     assert np.any(params["weights"] != 0)

        rewards:list[float] = generateEpisodeSemiGradSarsa(**params) #type:ignore

        stepsPerEpisode[i] = len(rewards)
        rewardsPerEpisode[i] = sum(rewards)

        print(f"episode {i} done")

    return stepsPerEpisode, rewardsPerEpisode


def trainMultipleSims(func:Callable[..., Episode], episodes:int, sims:int, optimalPolicyInterval: int, callableParams: dict[str, object]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    - returns 3 2d arrays. each row is a sim, each col is an episode
    - first array is a (Sims x Episodes) array of steps in each episode
    - second is a (Sims x Episodes) array of total rewards in each episode in each sim
    
    """
    steps: np.ndarray = np.empty((sims, episodes))
    rewards: np.ndarray = np.empty((sims, episodes))
    optPolicyLengths: np.ndarray = np.empty((sims, (episodes // optimalPolicyInterval)))
    agent:Agent = callableParams["agent"] #type:ignore

    for sim in range(sims):

       agent.resetQTable()

       if isinstance(agent, AgentDecayEp):
           agent.resetEpsilon()

       assert all(
           action.estimatedReturn == 0.0
           for actions in agent.qTable.values()
           for action in actions.values()
       ), f"Q-table not fully reset at sim {sim}"
       
       thisSteps, thisRewards, thisOpPolicyLen = trainSingleAgent(func, episodes, optimalPolicyInterval, callableParams)
       steps[sim] = thisSteps
       rewards[sim] = thisRewards
       optPolicyLengths[sim] = thisOpPolicyLen

    return steps, rewards, optPolicyLengths

def generateEpisodeSemiGradSarsa(agent:AgentFuncApprox, discountRate:float, learningRate:float, weights:np.ndarray) -> list[float]:
    """
    - returns a list of rewards
    - learns with given weights, does not reset them
    """

    episode:list[float] = []
    agent.restartPosition()
    action:tuple[int,int] = agent.determineAction(weights)    
    counter:int = 0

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

        if counter >= 1000:
            print("Episode returned early, 1000 steps")
            return episode

        counter += 1

def graphSeries(data: NDArray[np.float64], filename: str, graphTitle: str, yLabel: str, xLim: tuple[int, int]) -> None:
    runs: NDArray[np.float64] = np.atleast_2d(data)
    sims: int = runs.shape[0]
    mean: NDArray[np.float64] = runs.mean(axis=0)

    index: range = range(1, len(mean) + 1)
    subset: pd.Series = pd.Series(mean, index=index).loc[xLim[0]:xLim[1]]  #type:ignore

    # log axis only if all values are positive and span more than 2 orders of magnitude
    logY: bool = bool(subset.values.min() > 0 and subset.values.max() / subset.values.min() > 100)  #type:ignore

    fig, ax = plt.subplots(figsize=(6, 4))  #type:ignore

    if sims > 1:
        se: NDArray[np.float64] = runs.std(axis=0, ddof=1) / np.sqrt(sims)
        seSubset: pd.Series = pd.Series(se, index=index).loc[xLim[0]:xLim[1]]  #type:ignore
        lower: NDArray[np.float64] = subset.values - seSubset.values  #type:ignore
        upper: NDArray[np.float64] = subset.values + seSubset.values  #type:ignore

        # a log axis can't show values at or below zero
        if logY:
            lower = np.maximum(lower, 1e-1)

        # the shaded area between the two edges
        ax.fill_between(subset.index, lower, upper, color="#f4a261", alpha=0.4, linewidth=0, label=f"± 1 SE ({sims} sims)", zorder=1)  #type:ignore

        # the two border lines (top and bottom edge of the band)
        ax.plot(subset.index, lower, color="#c1440e", linewidth=2.0, alpha=0.2, zorder=2)  #type:ignore
        ax.plot(subset.index, upper, color="#c1440e", linewidth=2.0, alpha=0.2, zorder=2)  #type:ignore

    # the mean line, drawn on top
    ax.plot(subset.index, subset.values, color="#1d3557", linewidth=1.0, label="Mean", zorder=3)  #type:ignore

    ax.set_xlabel("Episode")  #type:ignore
    ax.set_ylabel(yLabel)  #type:ignore
    ax.set_title(graphTitle)  #type:ignore
    ax.ticklabel_format(style="plain", axis="x")
    ax.margins(x=0.02, y=0.05)
    ax.grid(alpha=0.3)
    if logY:
        ax.set_yscale("log")
    ax.legend(frameon=False)  #type:ignore

    fig.savefig(f"./figs/{filename}.pdf", bbox_inches="tight")  #type:ignore
    plt.show()  #type:ignore

def updateWeights(weights:np.ndarray, learningRate:float, discountRate:float, reward:int, bootstrappedReturn:float, actionValue:float, gradient:np.ndarray) -> None:
    """
    updates weights in place
    """

    weights[:] = weights + learningRate * (reward + discountRate * bootstrappedReturn - actionValue) * gradient

def makeCorrMatrix(matrix:pd.DataFrame):

    mask = np.triu(np.ones_like(matrix, dtype=bool))

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        mask=mask,
        cmap="coolwarm",
        vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f", annot_kws={"size": 9},
        square=True,
        linewidths=0.5, linecolor="white",
        cbar_kws={"shrink": 0.8, "label": "Pearson correlation"},
        ax=ax,
    )
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig("./figs/corr_matrix.pdf", bbox_inches="tight")
    plt.show()

def makeStateValueMatrix(matrix:np.ndarray, fileName:str, title:str):

    # values: 2D NumPy array of state values (rows x cols)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(matrix, annot=True, fmt=".0f", cmap="viridis", cbar_kws={"label": "Estimated value"}, ax=ax)
    ax.set_title(title)
    fig.savefig(f"./figs/{fileName}.pdf", bbox_inches="tight")
    plt.show()




# parallel training for MC

def _oneSim(func: Callable[..., Episode], episodes: int, optPolInt: int, params: dict[str, object]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    agent: Agent = deepcopy(params["agent"])  # type:ignore
    agent.resetQTable()

    if isinstance(agent, AgentDecayEp):
        agent.resetEpsilon()

    params["agent"] = agent

    return trainSingleAgent(func, episodes, optPolInt, params)


def trainMultipleParallel(func: Callable[..., Episode], episodes: int, sims: int, optPolInt: int, params: dict[str, object]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    - returns 2 2d arrays, each (sims x episodes)
    - first is steps per episode, second is total reward per episode
    """
    results = Parallel(n_jobs=-1, verbose=10)(
        delayed(_oneSim)(func, episodes, optPolInt, params) for _ in range(sims)
    )

    steps: np.ndarray = np.array([r[0] for r in results])      # type:ignore
    rewards: np.ndarray = np.array([r[1] for r in results])    # type:ignore
    opPolLength: np.ndarray = np.array([r[2] for r in results])    # type:ignore

    return steps, rewards, opPolLength