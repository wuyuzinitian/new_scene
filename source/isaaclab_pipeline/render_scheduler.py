"""Wall-clock pacing and adaptive viewport scheduling for IsaacLab runs."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PacingDecision:
    deadline_s: float
    sleep_s: float
    lag_s: float
    rebased: bool
    dropped_lag_s: float


class RealtimePacer:
    """Keep physics near wall time while absorbing short render overruns."""

    def __init__(self, physics_dt_s, max_catchup_s=0.05, idle_rebase_s=0.08):
        self.physics_dt_s = float(physics_dt_s)
        self.max_catchup_s = float(max_catchup_s)
        self.idle_rebase_s = float(idle_rebase_s)
        self.deadline_s = None
        self.last_step_finished_s = None

    def schedule(self, step_started_s, step_finished_s):
        step_started_s = float(step_started_s)
        step_finished_s = float(step_finished_s)
        idle_gap_s = (
            0.0
            if self.last_step_finished_s is None
            else max(0.0, step_started_s - self.last_step_finished_s)
        )
        rebased = bool(
            self.deadline_s is None or idle_gap_s > self.idle_rebase_s
        )
        if rebased:
            self.deadline_s = step_started_s + self.physics_dt_s
        else:
            self.deadline_s += self.physics_dt_s

        lag_s = max(0.0, step_finished_s - self.deadline_s)
        dropped_lag_s = 0.0
        if lag_s > self.max_catchup_s:
            dropped_lag_s = lag_s - self.max_catchup_s
            self.deadline_s += dropped_lag_s
            lag_s = self.max_catchup_s
        sleep_s = max(0.0, self.deadline_s - step_finished_s)
        self.last_step_finished_s = step_finished_s + sleep_s
        return PacingDecision(
            deadline_s=self.deadline_s,
            sleep_s=sleep_s,
            lag_s=lag_s,
            rebased=rebased,
            dropped_lag_s=dropped_lag_s,
        )


class AdaptiveRenderScheduler:
    """Render at the highest sustainable rate inside a bounded GPU budget."""

    def __init__(
        self,
        physics_dt_s,
        target_hz=30.0,
        minimum_hz=15.0,
        adaptive=True,
        render_budget_fraction=0.70,
        ewma_alpha=0.20,
    ):
        self.physics_dt_s = float(physics_dt_s)
        self.target_hz = float(target_hz)
        self.minimum_hz = float(minimum_hz)
        self.adaptive = bool(adaptive)
        self.render_budget_fraction = float(render_budget_fraction)
        self.ewma_alpha = float(ewma_alpha)
        self.effective_hz = self.target_hz
        self.render_cost_ewma_s = None
        self.next_render_simulation_s = None
        self.render_count = 0
        self.skipped_due_count = 0
        self._recovery_samples = 0

    @property
    def effective_stride(self):
        return max(1, int(math.ceil(1.0 / (self.physics_dt_s * self.effective_hz))))

    def should_render(self, next_frame, requested=True):
        if not requested:
            return False
        simulation_s = float(next_frame) * self.physics_dt_s
        if self.next_render_simulation_s is None:
            self.next_render_simulation_s = simulation_s
        if simulation_s + self.physics_dt_s * 0.5 < self.next_render_simulation_s:
            self.skipped_due_count += 1
            return False
        interval_s = 1.0 / self.effective_hz
        self.next_render_simulation_s = max(
            self.next_render_simulation_s + interval_s,
            simulation_s + self.physics_dt_s,
        )
        return True

    def record_render_cost(self, wall_duration_s):
        wall_duration_s = max(0.0, float(wall_duration_s))
        self.render_count += 1
        if self.render_cost_ewma_s is None:
            self.render_cost_ewma_s = wall_duration_s
        else:
            self.render_cost_ewma_s = (
                self.ewma_alpha * wall_duration_s
                + (1.0 - self.ewma_alpha) * self.render_cost_ewma_s
            )
        if not self.adaptive:
            return self.effective_hz

        required_interval_s = max(
            1.0 / self.target_hz,
            self.render_cost_ewma_s / self.render_budget_fraction,
        )
        sustainable_hz = min(
            self.target_hz,
            max(self.minimum_hz, 1.0 / required_interval_s),
        )
        if sustainable_hz < self.effective_hz * 0.95:
            self.effective_hz = sustainable_hz
            self._recovery_samples = 0
        elif sustainable_hz > self.effective_hz * 1.10:
            self._recovery_samples += 1
            if self._recovery_samples >= 30:
                self.effective_hz = min(
                    sustainable_hz, self.effective_hz + 1.0
                )
                self._recovery_samples = 0
        else:
            self._recovery_samples = 0
        return self.effective_hz

    def snapshot(self):
        return {
            "target_hz": self.target_hz,
            "minimum_hz": self.minimum_hz,
            "effective_hz": self.effective_hz,
            "effective_stride": self.effective_stride,
            "adaptive": self.adaptive,
            "render_budget_fraction": self.render_budget_fraction,
            "render_cost_ewma_s": self.render_cost_ewma_s,
            "render_count": self.render_count,
            "skipped_due_count": self.skipped_due_count,
        }
