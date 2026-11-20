# define's a cell's action as the acceleration x and y, the current reward, and count
# uniquely identified by it's x, y, and parent cell it belongs to


class CellAction:
    def __init__(self, x:int, y:int, learningRate:float) -> None: # type: ignore
        self.horizontal: int = x
        self.vertical: int = y
        self.reward: float = 0.0
        self.count: int = 0 # for inc avg if wanted
        self.learningRate:float = learningRate
    
    def update(self, reward: int, ):
        # increment count
        self.count += 1

        # update action
        self.reward: float  = self.reward + self.learningRate * (reward -  self.reward)

    def updateTD(self, reward:int, theReturn:float, discount:float):
        self.reward = self.reward + self.learningRate * (reward + discount * theReturn - self.reward)

    def __str__(self) -> str:
        return f"A: ({self.horizontal}, {self.vertical}), R: {self.reward} "
