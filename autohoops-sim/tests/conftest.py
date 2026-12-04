import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="session")
def sim():
    from simulation.sim import Simulation
    return Simulation()
