# define's a cell's action as the acceleration x and y, the current reward, and count
# uniquely identified by it's x, y, and parent cell it belongs to

class CellAction:
    def __init__(self, x:int, y:int) -> None:

        self.rowMove:int = x
        self.colMove:int = y
        self.estimatedReturn: float = 0.0
    
    def updateMC(self, theReturn: float, learningRate:float):

        # update action
        self.estimatedReturn: float  = self.estimatedReturn + learningRate * (theReturn -  self.estimatedReturn)

    def updateTD(self, reward:int, theReturn:float, learningRate:float, discountRate:float) -> None:
        
        self.estimatedReturn: float  = self.estimatedReturn + learningRate * (reward + discountRate * theReturn -  self.estimatedReturn)

    def getCoords(self) -> tuple[int, int]:
        return (self.rowMove, self.colMove)


    def __str__(self) -> str:
        return f"A: ({self.rowMove}, {self.colMove}), R: {self.estimatedReturn} "

