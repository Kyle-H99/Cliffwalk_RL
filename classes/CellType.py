from enum import Enum

class CellType(Enum):
    STARTING = 1
    SAFE = 2
    FINISH = 3
    CLIFF = 4
    OOB = 5
    BOUNDARY = 6