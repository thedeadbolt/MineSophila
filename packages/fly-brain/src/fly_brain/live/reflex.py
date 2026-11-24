"""An optional avoidance reflex on the brain's predicted clearance (ADR 0034).

It is the reactive teacher's rule applied to the clearance readout's prediction instead of the
true rays: forward speed scales with the room predicted straight ahead, and when the direction
the brain is turning toward is predicted blocked, the reflex turns to the nearest predicted free
ray, keeping one side until that direction is free again. A separate evaluation arm, not part of
the model.
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

OFFSETS_DEGREES = np.array([-80, -60, -40, -20, 0, 20, 40, 60, 80], dtype=np.float64)
MAX_BLOCKS = 6.0
_AHEAD = 4
# Degrees of heading per degree/tick of commanded turn, to read where the brain is turning to.
_TURN_LOOKAHEAD = 10.0


@dataclass
class AvoidanceReflex:
    max_turn_rate: float
    clear_blocks: float = 1.5
    slow_blocks: float = 2.0
    forward_index: int = 0
    turn_index: int = 1
    _side: int = field(default=0, init=False)

    def reset(self) -> None:
        self._side = 0

    def apply(
        self, actions: NDArray[np.float32], clearance: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Commands (teacher units) after the reflex, from predicted nearness (18,)."""
        out = np.asarray(actions, dtype=np.float32).copy()
        near = np.clip(np.asarray(clearance, dtype=np.float64), 0.0, 1.0)
        if near.shape != (18,):
            raise ValueError("the reflex needs 18 predicted nearness values")
        blocks = (1.0 - near) * MAX_BLOCKS
        free = np.minimum(blocks[:9], blocks[9:])
        admissible = free >= self.clear_blocks
        turn = float(out[self.turn_index])
        target = float(np.clip(turn * _TURN_LOOKAHEAD, OFFSETS_DEGREES[0], OFFSETS_DEGREES[-1]))
        goal_ray = int(np.argmin(np.abs(OFFSETS_DEGREES - target)))
        out[self.forward_index] = out[self.forward_index] * min(
            1.0, free[_AHEAD] / self.slow_blocks
        )
        if admissible[goal_ray]:
            self._side = 0
            return out
        candidates = np.flatnonzero(admissible)
        if candidates.size == 0:
            side = self._side or (1 if turn >= 0 else -1)
            self._side = side
            out[self.forward_index] = 0.0
            out[self.turn_index] = side * self.max_turn_rate
            return out
        offsets = OFFSETS_DEGREES[candidates]
        if self._side != 0:
            sided = candidates[(offsets - target) * self._side >= 0]
            if sided.size:
                candidates, offsets = sided, OFFSETS_DEGREES[sided]
        distance = np.abs(offsets - target)
        # Ties go right, as the reactive teacher's do.
        best = candidates[np.lexsort((-offsets, distance))[0]]
        offset = float(OFFSETS_DEGREES[best])
        side = 1 if offset - target >= 0 else -1
        self._side = self._side or side
        direction = 1.0 if offset >= 0 else -1.0
        out[self.turn_index] = direction * max(
            abs(turn), self.max_turn_rate * abs(offset) / OFFSETS_DEGREES[-1]
        )
        return out
