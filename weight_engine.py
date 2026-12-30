"""Dynamic routing weight matrix & hysteresis sleep/wake engine for Tri-Core AI."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

SCENARIOS: Tuple[str, ...] = (
    "logic_code",
    "fact_analysis",
    "creative_copy",
    "general",
)

CORES: Tuple[str, ...] = ("main", "sub_a", "sub_b")
SUB_CORES: Tuple[str, ...] = ("sub_a", "sub_b")

SLEEP_THRESHOLD: float = 30.0
WAKE_THRESHOLD: float = 40.0
DEFAULT_COOLDOWN_TURNS: int = 3
DEFAULT_ALPHA: float = 0.25
DEFAULT_GAMMA: float = 0.05

DEFAULT_WEIGHT_PRESETS: Dict[str, Dict[str, float]] = {
    "logic_code": {"main": 88.0, "sub_a": 72.0, "sub_b": 58.0},
    "fact_analysis": {"main": 84.0, "sub_a": 70.0, "sub_b": 66.0},
    "creative_copy": {"main": 80.0, "sub_a": 74.0, "sub_b": 62.0},
    "general": {"main": 82.0, "sub_a": 72.0, "sub_b": 60.0},
}


def _clip(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(value)))


def normalize_scenario(scenario: str) -> str:
    return scenario if scenario in SCENARIOS else "general"


@dataclass
class CoreWeightState:
    current_weight: float
    base_weight: float
    locked: bool = False
    sleeping: bool = False
    sleep_cooldown: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CoreWeightState":
        base_w = _clip(data.get("base_weight", 65.0))
        curr_w = _clip(data.get("current_weight", base_w))
        return cls(
            current_weight=round(curr_w, 2),
            base_weight=round(base_w, 2),
            locked=bool(data.get("locked", False)),
            sleeping=bool(data.get("sleeping", False)),
            sleep_cooldown=max(0, int(data.get("sleep_cooldown", 0))),
        )


class WeightEngine:
    """2D scenario x core dynamic routing weight engine with hysteresis sleep/wake."""

    def __init__(
        self,
        matrix: Optional[Dict[str, Dict[str, CoreWeightState]]] = None,
        last_scenario: Optional[str] = None,
        alpha: float = DEFAULT_ALPHA,
        gamma: float = DEFAULT_GAMMA,
        cooldown_turns: int = DEFAULT_COOLDOWN_TURNS,
    ) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.cooldown_turns = cooldown_turns
        self.last_scenario = last_scenario
        if matrix is not None:
            self.matrix = matrix
        else:
            self.matrix = self._build_default_matrix()

    @staticmethod
    def _build_default_matrix() -> Dict[str, Dict[str, CoreWeightState]]:
        matrix: Dict[str, Dict[str, CoreWeightState]] = {}
        for scenario in SCENARIOS:
            presets = DEFAULT_WEIGHT_PRESETS[scenario]
            matrix[scenario] = {
                core: CoreWeightState(
                    current_weight=presets[core],
                    base_weight=presets[core],
                    locked=False,
                    sleeping=False,
                    sleep_cooldown=0,
                )
                for core in CORES
            }
        return matrix

    @staticmethod
    def compute_incremental_score(
        blind_spot: float,
        accuracy: float,
        adoption: float,
    ) -> float:
        """3D anti-narcissism incremental score (0~100):
        S = 0.4 * blind_spot * 10 + 0.4 * accuracy * 10 + 0.2 * adoption * 10
        """
        b = _clip(blind_spot, 0.0, 10.0)
        a = _clip(accuracy, 0.0, 10.0)
        ad = _clip(adoption, 0.0, 10.0)
        score = 0.4 * b * 10.0 + 0.4 * a * 10.0 + 0.2 * ad * 10.0
        return round(_clip(score, 0.0, 100.0), 2)

    def get_state(self, scenario: str, core: str) -> CoreWeightState:
        sc = normalize_scenario(scenario)
        if core not in CORES:
            raise ValueError(f"Unsupported core: {core}")
        return self.matrix[sc][core]

    def _apply_hysteresis(self, core: str, state: CoreWeightState) -> None:
        if core == "main":
            state.sleeping = False
            state.sleep_cooldown = 0
            return
        if state.current_weight < SLEEP_THRESHOLD:
            state.sleeping = True
            if state.sleep_cooldown <= 0:
                state.sleep_cooldown = self.cooldown_turns
        elif state.current_weight >= WAKE_THRESHOLD:
            state.sleeping = False
            state.sleep_cooldown = 0

    def on_scenario_switch(self, scenario: str) -> List[str]:
        """Wake sleeping sub-cores in the target scenario when a scenario switch occurs."""
        sc = normalize_scenario(scenario)
        woken: List[str] = []
        if self.last_scenario is not None and self.last_scenario != sc:
            for core in SUB_CORES:
                state = self.matrix[sc][core]
                if state.sleeping:
                    state.sleeping = False
                    state.sleep_cooldown = 0
                    woken.append(core)
        self.last_scenario = sc
        return woken

    def tick_sleeping_cooldown(self, scenario: str, core: str) -> bool:
        """Advance cooldown for a skipped sleeping sub-core. Returns True if woken for next turn."""
        state = self.get_state(scenario, core)
        if not state.sleeping:
            return False
        state.sleep_cooldown = max(0, state.sleep_cooldown - 1)
        if state.sleep_cooldown == 0:
            state.sleeping = False
            return True
        return False

    def is_sleeping(self, scenario: str, core: str) -> bool:
        return self.get_state(scenario, core).sleeping

    def get_active_sub_cores(self, scenario: str) -> List[str]:
        sc = normalize_scenario(scenario)
        return [c for c in SUB_CORES if not self.matrix[sc][c].sleeping]

    def get_sleeping_sub_cores(self, scenario: str) -> List[str]:
        sc = normalize_scenario(scenario)
        return [c for c in SUB_CORES if self.matrix[sc][c].sleeping]

    def update_from_eval(
        self,
        scenario: str,
        core: str,
        blind_spot: float,
        accuracy: float,
        adoption: float,
        alpha: Optional[float] = None,
        gamma: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Apply anchor-regressed EMA update:
        W(t+1) = clip((1 - alpha - gamma) * W(t) + alpha * S(t) + gamma * W_base, 0, 100)
        """
        sc = normalize_scenario(scenario)
        state = self.get_state(sc, core)
        score = self.compute_incremental_score(blind_spot, accuracy, adoption)
        old_weight = state.current_weight

        if state.locked:
            return {
                "scenario": sc,
                "core": core,
                "old_weight": old_weight,
                "new_weight": old_weight,
                "score": score,
                "locked": True,
                "sleeping": state.sleeping,
            }

        a = self.alpha if alpha is None else alpha
        g = self.gamma if gamma is None else gamma
        new_weight = (
            (1.0 - a - g) * state.current_weight
            + a * score
            + g * state.base_weight
        )
        state.current_weight = round(_clip(new_weight, 0.0, 100.0), 2)
        self._apply_hysteresis(core, state)

        return {
            "scenario": sc,
            "core": core,
            "old_weight": old_weight,
            "new_weight": state.current_weight,
            "score": score,
            "locked": False,
            "sleeping": state.sleeping,
        }

    def set_user_weight(
        self,
        scenario: str,
        core: str,
        weight: float,
        locked: Optional[bool] = None,
    ) -> Dict[str, Any]:
        sc = normalize_scenario(scenario)
        state = self.get_state(sc, core)
        old_weight = state.current_weight
        state.current_weight = round(_clip(weight, 0.0, 100.0), 2)
        if locked is not None:
            state.locked = bool(locked)
        self._apply_hysteresis(core, state)
        return {
            "scenario": sc,
            "core": core,
            "old_weight": old_weight,
            "new_weight": state.current_weight,
            "locked": state.locked,
            "sleeping": state.sleeping,
        }

    def penalize(
        self,
        scenario: str,
        core: str,
        delta: float = 10.0,
    ) -> Dict[str, Any]:
        sc = normalize_scenario(scenario)
        state = self.get_state(sc, core)
        old_weight = state.current_weight
        if state.locked:
            return {
                "scenario": sc,
                "core": core,
                "old_weight": old_weight,
                "new_weight": old_weight,
                "delta": 0.0,
                "locked": True,
                "sleeping": state.sleeping,
            }
        state.current_weight = round(_clip(state.current_weight - abs(delta), 0.0, 100.0), 2)
        self._apply_hysteresis(core, state)
        return {
            "scenario": sc,
            "core": core,
            "old_weight": old_weight,
            "new_weight": state.current_weight,
            "delta": round(state.current_weight - old_weight, 2),
            "locked": False,
            "sleeping": state.sleeping,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "cooldown_turns": self.cooldown_turns,
            "last_scenario": self.last_scenario,
            "matrix": {
                sc: {core: state.to_dict() for core, state in cores.items()}
                for sc, cores in self.matrix.items()
            },
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WeightEngine":
        raw_matrix = data.get("matrix", {})
        matrix: Dict[str, Dict[str, CoreWeightState]] = {}
        for sc in SCENARIOS:
            presets = DEFAULT_WEIGHT_PRESETS[sc]
            sc_raw = raw_matrix.get(sc, {})
            matrix[sc] = {}
            for core in CORES:
                if core in sc_raw and isinstance(sc_raw[core], dict):
                    matrix[sc][core] = CoreWeightState.from_dict(sc_raw[core])
                else:
                    matrix[sc][core] = CoreWeightState(
                        current_weight=presets[core],
                        base_weight=presets[core],
                    )
        return cls(
            matrix=matrix,
            last_scenario=data.get("last_scenario"),
            alpha=float(data.get("alpha", DEFAULT_ALPHA)),
            gamma=float(data.get("gamma", DEFAULT_GAMMA)),
            cooldown_turns=int(data.get("cooldown_turns", DEFAULT_COOLDOWN_TURNS)),
        )

    @classmethod
    def from_json(cls, payload: str) -> "WeightEngine":
        if not payload:
            return cls()
        return cls.from_dict(json.loads(payload))
