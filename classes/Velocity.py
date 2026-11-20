from .CellAction import CellAction

# Velocities are hashed on horizontal and vertical movement, not memory location
# Velocities with equal horiz and vert are considered equal regardless of cell
class Velocity:
    
    def __init__(self, horizontal: int = 0, vertical:int = 0) -> None:
        self.horizontal: int = horizontal
        self.vertical: int = vertical

# public
    def update(self, acc: CellAction) -> "Velocity":
        horiz: int = self.horizontal + acc.horizontal
        vert: int = self.vertical + acc.vertical

        return Velocity(
            horiz if 0 <= horiz < 5 else self.horizontal,
            vert if 0 <= vert < 5 else self.vertical,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Velocity):
            return NotImplemented
        
        return self.horizontal == other.horizontal and self.vertical == other.vertical

    def __hash__(self) -> int:
        return hash((self.horizontal, self.vertical))

    def __str__(self) -> str:
        return f"V: ({self.horizontal, self.vertical})"