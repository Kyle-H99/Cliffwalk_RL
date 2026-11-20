from classes.Cell import *
import numpy as np

# relative position is clipped at (-5, 5)
def calcRelPosition(trainedCarCurrCell:Cell, learningCarCurrCell:Cell) -> tuple[int, int]:

    diffHoriz:int = int(np.clip(learningCarCurrCell.col - trainedCarCurrCell.col, -5, 5))
    diffVert:int = int(np.clip(learningCarCurrCell.row - trainedCarCurrCell.row, -5, 5))

    return diffHoriz, diffVert