"""Encoder-only obstruction detection; not a tactile or grasp-stability sensor."""
from dataclasses import dataclass,field
import math


def hand_closed_empty(angle_rad):
    return math.isfinite(angle_rad) and angle_rad >= .695


@dataclass
class EncoderClosure:
    initial_angle_rad: float
    deadline_s: float = .8
    minimum_motion_rad: float = .002
    history: list = field(default_factory=list)
    done: bool = False
    accepted: bool = False
    reason: str = ''

    def __post_init__(self):
        if not math.isfinite(self.initial_angle_rad) or not -.02<=self.initial_angle_rad<=.725 or not (
                math.isfinite(self.deadline_s) and self.deadline_s>0.) or not (
                math.isfinite(self.minimum_motion_rad) and self.minimum_motion_rad>=0.):
            raise ValueError('Expected finite encoder start and positive actuation deadline')

    def observe(self, time_s, angle_rad, velocity_rad_s):
        if self.done:return
        if not all(math.isfinite(x) for x in (time_s,angle_rad,velocity_rad_s)) or not -.02<=angle_rad<=.725:
            self.done=True;self.reason='Invalid gripper encoder state';return
        if hand_closed_empty(angle_rad):
            self.done=True;self.reason='Closed endpoint reached without an obstruction';return
        self.history.append((time_s,angle_rad))
        self.history=[row for row in self.history if row[0]>=time_s-.03-1e-9]
        moved=abs(angle_rad-self.initial_angle_rad)>=self.minimum_motion_rad
        span=time_s-self.history[0][0]
        if moved and span>=.03-1e-9:
            values=[row[1] for row in self.history]
            # Constraint-projected simulator velocity can disagree with encoder
            # displacement. Use the same position signal available on hardware.
            if max(values)-min(values)<=.002 and abs(values[-1]-values[0])/span<=.05:
                self.done=True;self.accepted=True
                self.reason='Encoder motion stopped before closed endpoint; obstruction only, not grasp proof'
        if time_s>=self.deadline_s and not self.done:
            self.done=True;self.reason='Gripper motion did not complete before actuation deadline'
