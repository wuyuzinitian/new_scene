"""Opt-in, simulation-only contact telemetry; never used by robot control."""

import json
import math
from pathlib import Path


class SimulationContactRecorder:
    def __init__(self, stage, environment_path, frame_and_stage):
        import carb.settings
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools, PhysxSchema, Usd, UsdPhysics

        self.frame_and_stage = frame_and_stage
        self.path_from_id = PhysicsSchemaTools.intToSdfPath
        self.rows = []
        self.dropped = 0
        self.settings = carb.settings.get_settings()
        self.previous_disable_processing = self.settings.get("/physics/disableContactProcessing")
        self.settings.set_bool("/physics/disableContactProcessing", False)
        self.reporter_paths = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath(environment_path)):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
                self.reporter_paths.append(str(prim.GetPath()))
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(
            self._on_contacts
        )

    def _on_contacts(self, headers, data):
        frame, stage = self.frame_and_stage()
        if stage == "idle":
            return
        for header in headers:
            count = int(header.num_contact_data)
            if count == 0:
                continue
            actors = [str(self.path_from_id(header.actor0)), str(self.path_from_id(header.actor1))]
            if not any("/Robot/" in actor for actor in actors) and not stage.startswith(
                ("lift", "predrop", "transport")
            ):
                continue
            if len(self.rows) >= 100000:
                self.dropped += 1
                continue
            contacts = [data[i] for i in range(header.contact_data_offset, header.contact_data_offset + count)]
            impulses = [math.sqrt(sum(float(v) ** 2 for v in point.impulse)) for point in contacts]
            peak = max(range(count), key=impulses.__getitem__)
            self.rows.append({
                "frame": int(frame), "stage": stage, "actors": actors,
                "colliders": [str(self.path_from_id(header.collider0)), str(self.path_from_id(header.collider1))],
                "impulse_sum_ns": sum(impulses),
                "peak_position_w_m": [float(v) for v in contacts[peak].position],
                "minimum_separation_m": min(float(point.separation) for point in contacts),
            })

    def save_cycle(self, directory):
        Path(directory, "contact_diagnostics.json").write_text(
            json.dumps({"diagnostic_only": True, "reporter_paths": self.reporter_paths,
                        "dropped_records": self.dropped, "contacts": self.rows}),
            encoding="utf-8",
        )
        self.rows = []
        self.dropped = 0

    def close(self):
        self.subscription = None
        self.settings.set_bool("/physics/disableContactProcessing", bool(self.previous_disable_processing))
