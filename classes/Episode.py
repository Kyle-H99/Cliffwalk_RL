from .CellAction import *

class Episode:
    def __init__(self, discountFactor:float = 1.0) -> None:

        self.actions: list[tuple[CellAction, int]] = []  
        self.discountFactor: float = discountFactor

    def addEvent(self, action:CellAction, reward:int) -> None:
        self.actions.append((action, reward))

    # does 1 step TD
    # if the action brought the car to the finish, call this with finished = True
        # then that action will get updated too, with return = 0
    def updateOneStepSarsa(self, finished:bool) -> None:

        if len(self.actions) == 1:
            updatingAction = self.actions[len(self.actions)-1][0]
            reward = self.actions[len(self.actions)-1][1]
            theReturn = 0

            updatingAction.updateTD(reward, theReturn, self.discountFactor)
            return

        # update 1 step away
        updatingAction: CellAction = self.actions[len(self.actions)-2][0]
        reward:int = self.actions[len(self.actions)-2][1]
        theReturn:float = self.actions[len(self.actions)-1][0].reward

        updatingAction.updateTD(reward, theReturn, self.discountFactor)

        # update last if finished
        if finished:
            updatingAction = self.actions[len(self.actions)-1][0]
            reward = self.actions[len(self.actions)-1][1]
            theReturn = 0

            updatingAction.updateTD(reward, theReturn, self.discountFactor)
            

    # uses first visit MC
    def updateQtables(self) -> None:

        firstVisits: list[bool] = self._getActionFirstVisits()

        theReturn:int = 0

        for t in range(len(self.actions) - 1, -1, -1):
            currAction:CellAction = self.actions[t][0]
            currReward:int = self.actions[t][1]

            # update return with this reward
            theReturn += currReward

            # assign return to action if action not seen
            if firstVisits[t]:
                currAction.update(theReturn)
            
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