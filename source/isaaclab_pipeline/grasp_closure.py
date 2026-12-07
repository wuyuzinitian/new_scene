"""Low-disturbance contact probing before full gripper holding force."""
from dataclasses import dataclass
import math


@dataclass
class ClosureProbe:
    probe_force_n: float = 10.
    hold_force_n: float = 125.
    maximum_duration_s: float = .65
    ramp_duration_s: float = .10
    control_period_s: float = .01
    first_contact_s: float | None = None
    unilateral_contact_s: float | None = None
    bad_bilateral_s: float | None = None
    ramp_start_s: float | None = None
    stable_samples: int = 0
    invalid_samples: int = 0
    hold_samples: int = 0
    force_n: float = 10.
    phase: str = 'probe'
    done: bool = False
    accepted: bool = False
    reason: str = ''

    def __post_init__(self):
        values=(self.probe_force_n,self.hold_force_n,self.maximum_duration_s,self.ramp_duration_s,self.control_period_s)
        if not all(math.isfinite(value) for value in values) or not (
                0.<self.probe_force_n<=self.hold_force_n<=125. and
                self.maximum_duration_s>0. and self.ramp_duration_s>0. and self.control_period_s>0.):
            raise ValueError('Invalid bounded closure probe settings')
        self.force_n=self.probe_force_n

    @property
    def maximum_elapsed_s(self):
        # Three samples at full force plus one command/measurement interval.
        return self.maximum_duration_s+self.ramp_duration_s+4*self.control_period_s

    @property
    def active_deadline_s(self):
        if self.ramp_start_s is None:return self.maximum_duration_s
        return max(self.maximum_duration_s,
            self.ramp_start_s+self.ramp_duration_s+4*self.control_period_s)

    def observe(self,time_s,any_contact,bilateral,opposed):
        if self.done:
            return
        opposed=bool(opposed and bilateral)
        applied_force=self.force_n
        if any_contact and self.first_contact_s is None:
            self.first_contact_s=time_s
        if self.phase=='probe':
            if any_contact and not bilateral:
                if self.unilateral_contact_s is None:self.unilateral_contact_s=time_s
            else:
                self.unilateral_contact_s=None
            self.stable_samples=self.stable_samples+1 if opposed else 0
            if bilateral and not opposed:
                self.bad_bilateral_s=time_s if self.bad_bilateral_s is None else self.bad_bilateral_s
            else:
                self.bad_bilateral_s=None
            if self.stable_samples>=3:
                self.phase='ramp';self.ramp_start_s=time_s
            elif self.bad_bilateral_s is not None and time_s-self.bad_bilateral_s>=.06-1e-9:
                self.done=True;self.reason='Low-force contacts are not opposing'
            elif self.unilateral_contact_s is not None and time_s-self.unilateral_contact_s>=.12-1e-9:
                self.done=True;self.reason='Opposite jaw did not establish low-force contact'
        if self.phase in ('ramp','hold'):
            self.invalid_samples=0 if opposed else self.invalid_samples+1
            if self.invalid_samples>=3:
                self.done=True;self.reason='Opposing contact was lost during force ramp'
            fraction=min(1.,max(0.,(time_s-self.ramp_start_s)/self.ramp_duration_s))
            self.force_n=self.probe_force_n+fraction*(self.hold_force_n-self.probe_force_n)
            if fraction>=1.:
                self.phase='hold'
                self.hold_samples=self.hold_samples+1 if opposed and applied_force>=self.hold_force_n else 0
                if self.hold_samples>=3 and not self.done:
                    self.done=True;self.accepted=True;self.reason='Stable opposing contact at holding force'
        if time_s>=self.active_deadline_s-1e-9 and not self.done:
            self.done=True;self.reason='No stable opposed holding contact before closure timeout'
        if self.done and not self.accepted:
            self.force_n=self.probe_force_n;self.phase='rejected'
