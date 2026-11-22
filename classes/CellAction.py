# define's a cell's action as the acceleration x and y, the current reward, and count
# uniquely identified by it's x, y, and parent cell it belongs to

class CellAction:
    def __init__(self, x:int, y:int) -> None:

        self.horizontal:int = x
        self.vertical:int = y
        self.estimatedReturn: float = 0.0
    
    def updateMC(self, reward: float, learningRate:float):

        # update action
        self.estimatedReturn: float  = self.estimatedReturn + learningRate * (reward -  self.estimatedReturn)

    def updateTD(self, reward:int, theReturn:float, learningRate:float, discountRate:float) -> None:
        
        self.estimatedReturn: float  = self.estimatedReturn + learningRate * (reward + discountRate * theReturn -  self.estimatedReturn)

    def getCoords(self) -> tuple[int, int]:
        return (self.horizontal, self.vertical)


    def __str__(self) -> str:
        return f"A: ({self.horizontal}, {self.vertical}), R: {self.estimatedReturn} "

