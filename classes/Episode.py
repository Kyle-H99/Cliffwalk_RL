from .CellAction import *

class Episode:
    def __init__(self, discountFactor:float, learningRate:float) -> None:

        self.actions: list[tuple[CellAction, int]] = []  
        self.discountFactor: float = discountFactor
        self.learningRate:float = learningRate

    def addEvent(self, action:CellAction, reward:int) -> None:
        self.actions.append((action, reward))
            
    # uses first visit MC
    def updateMC(self) -> None:


        firstVisits: list[bool] = self._getActionFirstVisits()

        theReturn:float = 0

        for t in range(len(self.actions) - 1, -1, -1):
            currAction, currReward = self.actions[t]

            # update return with this reward
            theReturn = theReturn * self.discountFactor + currReward

            # assign return to action if action not seen
            if firstVisits[t]:
                currAction.updateMC(theReturn, self.learningRate)

    # used for MC
    def _getActionFirstVisits(self) -> list[bool]:

        seen: set[CellAction] = set()
        bools: list[bool] = []

        for tup in self.actions:
            assert isinstance(tup[0], CellAction)
            action:CellAction = tup[0]

            if action not in seen:
                seen.add(action)
                bools.append(True)
            else:
                bools.append(False)

        return bools
               
    def __len__(self) -> int:
         return len(self.actions)  

    def __iter__(self):
        return iter(self.actions)

    # get the rewards
    def getSumOfRewards(self) -> int:
        return sum([action[1] for action in self.actions])