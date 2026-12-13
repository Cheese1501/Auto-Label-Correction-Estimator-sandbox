"""Call budget for an online batch (PROJECT_PLAN §6.5): stop calling Jev when the budget or the
maximum call rate of the batch is used up."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CallBudget:
    batch_size: int
    maximum_call_rate: float
    maximum_calls: int | None = None
    calls_made: int = 0

    @property
    def capacity(self) -> int:
        capacity = int(self.batch_size * self.maximum_call_rate)
        return capacity if self.maximum_calls is None else min(capacity, self.maximum_calls)

    def available(self) -> bool:
        return self.calls_made < self.capacity

    def spend(self) -> None:
        if not self.available():
            raise RuntimeError("call budget exhausted")
        self.calls_made += 1
