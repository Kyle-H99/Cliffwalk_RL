from enum import Enum

class CellType(Enum):
    STARTING = 1
    BOUNDARY = 2
    FINISH = 3
    TRACK = 4
    RIGHT = 5
    TELEPORT = 6
    MUD = 7