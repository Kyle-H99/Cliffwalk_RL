from .CellType import CellType


class Cell:
    def __init__(self, row: int, col: int, type: CellType, label:str, reward:int):
    # public
    
        self.type: CellType = type
        self.label: str = label
        self.pathLabel: str = self.label
        self.row: int = row
        self.col: int = col

        self.reward:int = reward

    # private


# public

    # setters
    def resetPathLabel(self) -> None:
        self.pathLabel = self.label

    def setPathLabel(self, label: str) -> None:
        self.pathLabel = label

    # getters
    def getReward(self) -> int:
        return self.reward

    def getCoords(self) -> tuple[int,int]:
        return (self.row, self.col)


    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Cell):
            return NotImplemented
        
        return self.row == other.row and self.col == other.col

    def __hash__(self) -> int:
        return hash((self.row, self.col))

    def __str__(self) -> str:
        return f"({self.row}, {self.col})"

