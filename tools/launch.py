"""Run the frozen P1 simulation preset with a reproducible inference seed."""
import os

from isaaclab_pipeline.grasp_worker_client import GraspWorker
from p1_migration.preview import main
from p1_migration.route_probe import FIXED_PARCEL_LOAD_GAP_M

assert FIXED_PARCEL_LOAD_GAP_M == .001
original_request = GraspWorker.request


def seeded_request(self, request, retry=True):
    return original_request(self, dict(request, seed=int(os.environ["P1_TEST_SEED"])), retry=retry)


if __name__ == "__main__":
    GraspWorker.request = seeded_request
    main()
