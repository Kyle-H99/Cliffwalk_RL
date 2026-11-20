from classes.Car import Car
from classes.BumperCar import BumperCar
from classes.Episode import Episode
from classes.CellAction import CellAction
from classes.globals import *
import pandas as pd
import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from collections.abc import Callable

def generateEpisodeSingleCar(car: Car) -> Episode:

    episode: Episode = Episode()
    car.restartCar()

    while True:

        action: CellAction = car.takeAction()

        car.updateVelocity(action)
        crashed: bool = car.moveCar()

        # get reward for arriving at new cell
        reward:int = car.getCurrentCell().getReward()

        # add episode
        episode.addEvent(action, reward)

        if crashed:
            car.restartCar()
            continue

        if car.isFinished():
            break

    return episode

def genEpisodeNewWorld(car:Car) -> Episode:
    episode: Episode = Episode()
    car.restartCar()

    while True:

        action: CellAction = car.takeAction()
        car.updateVelocity(action)
        crashed: bool = car.moveCar()

        # get reward for arriving at new cell
        reward:int = car.getCurrentCell().getReward()

        # add episode
        episode.addEvent(action, reward)

        # new conditions
        if car.getCurrentCell().type == CellType.RIGHT:
            car.updateVelocity(CellAction(1,0,0))

        if car.getCurrentCell().type == CellType.TELEPORT:
            car.setCurrentCell(car.grid.theGrid[7][8])

        if car.getCurrentCell().type == CellType.MUD:
            car.updateVelocity(CellAction(-1, -1,0))

        if crashed:
            car.restartCar()
            continue

        if car.isFinished():
            break

    return episode

def generateEpisodeTD(car:Car) -> Episode:

    episode: Episode = Episode()
    car.restartCar()

    while True:

        action: CellAction = car.takeAction()
        car.updateVelocity(action)
        crashed: bool = car.moveCar()

        # get reward for arriving at new cell
        reward:int = car.getCurrentCell().getReward()

        # add episode
        episode.addEvent(action, reward)

        episode.updateOneStepSarsa(finished=False)

        # new conditions
        if car.getCurrentCell().type == CellType.RIGHT:
            car.updateVelocity(CellAction(1,0,0))

        if car.getCurrentCell().type == CellType.TELEPORT:
            car.setCurrentCell(car.grid.theGrid[7][8])

        if car.getCurrentCell().type == CellType.MUD:
            car.updateVelocity(CellAction(-1, -1,0))

        if car.isFinished():
            episode.updateOneStepSarsa(finished=True)
            break


        if crashed:
            car.restartCar()
            continue

    return episode


def trainSingleCar(func:Callable[[Car], Episode], car: Car, loops: int) -> list[int]:

    stepsPerEpisode: list[int] = []
    for _ in range(loops):

        episode: Episode = func(car)
        stepsPerEpisode.append(len(episode))

        # update q table
        episode.updateQtables()


    return stepsPerEpisode


# trained car just follows argmaxes
# both cars restart if learner hits wall or collision
# both cases continue the episode, but for collisions, reward is -50
# once trained car hits finish, stays there
# learner must finish on different finishing cell, ie Grid must have >1 finish
def generateEpisodeMultiCar(trainedCar:Car, learningCar:BumperCar) -> Episode:

    episode: Episode = Episode()
    trainedCar.restartCar()
    learningCar.restartCar()

    while True:

        relHoriz, relVert = calcRelPosition(trainedCar.getCurrentCell(), learningCar.getCurrentCell())
        
        learnAction:CellAction = learningCar.takeAction(relHoriz, relVert)
        learningCar.updateVelocity(learnAction)
        hitBoundary: bool = learningCar.moveCar()
        reward:int = learningCar.getCurrentCell().getReward()

        # trained car stays parked once it finishes
        if not trainedCar.isFinished():
            trainAction: CellAction = trainedCar.getBestAction()
            trainedCar.updateVelocity(trainAction)
            trainedCar.moveCar()

        collision:bool = learningCar.getCurrentCell() == trainedCar.getCurrentCell()

        # need to manually check a crash, if both car's current cells equal eachother
        # a collision with othe car ends eipsode?? no for now
        if hitBoundary or collision:
            episode.addEvent(learnAction, -50 if collision else reward)
            trainedCar.restartCar()
            learningCar.restartCar()
            continue                     


        episode.addEvent(learnAction, reward)

        if learningCar.isFinished():
            break

    return episode


def trainMultiCar(func:Callable[[Car, BumperCar], Episode], trainedCar:Car, learningCar:BumperCar, loops:int) -> list[int]:
    stepsPerEpisode: list[int] = []

    for _ in range(loops):

        episode: Episode = func(trainedCar, learningCar)
        stepsPerEpisode.append(len(episode))

        # update q table
        episode.updateQtables()

    return stepsPerEpisode


def graphSeries(stepsPerEp: NDArray[np.float64], filename:str, graphTitle:str):
    data = pd.Series(stepsPerEp)

    plt.plot(data.index, data.values)
    plt.xlabel("Episode")
    plt.ylabel("Steps per Episode")
    plt.yscale("log")
    plt.title(graphTitle)
    plt.ticklabel_format(style="plain", axis="x")

    plt.savefig(f"./figs/{filename}.pdf", bbox_inches="tight")
    plt.show()
