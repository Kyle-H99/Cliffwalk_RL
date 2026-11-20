from .Cell import Cell
from .CellEnum import CellType

class CellFactory:

    @staticmethod
    def makeCell(label: str, row:int, col:int) -> Cell:
        cell: Cell

        # isStart, isBoundary, isFinish
        match(label):
            case "S": cell = Cell(row, col, CellType.STARTING, label, -1)
            case "F": cell = Cell(row, col, CellType.FINISH, label, -1)
            case "#": cell = Cell(row, col, CellType.BOUNDARY, label, -1)
            case ".": cell = Cell(row, col, CellType.TRACK, label, -1)
            case "R": cell = Cell(row, col, CellType.RIGHT, label, -1)
            case "T": cell = Cell(row, col, CellType.TELEPORT, label, -1)
            case "M": cell = Cell(row, col, CellType.MUD, label, -1)
            case _: raise Exception()

        return cell