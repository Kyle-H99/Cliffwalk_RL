from .Cell import Cell
from .CellType import CellType

class CellFactory:

    @staticmethod
    def makeCell(label: str, row:int, col:int) -> Cell:

        # isStart, isBoundary, isFinish
        match(label):
            case "S":   return Cell(row, col, CellType.STARTING, label, -1)
            case "F":   return Cell(row, col, CellType.FINISH, label, -1)
            case ".":   return Cell(row, col, CellType.SAFE, label, -1)
            case "C":   return Cell(row, col, CellType.CLIFF, label, -100)
            case "OOB": return Cell(row, col, CellType.OOB, label, -1)
            case "#": return Cell(row, col, CellType.BOUNDARY, label, -1)
            case _: raise Exception()
