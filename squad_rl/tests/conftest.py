import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@pytest.fixture(scope="session")
def parts():
    from squad_rl.build import build
    from squad_rl.config import make
    torch.manual_seed(0)
    cfg = make()
    return cfg, *build(cfg, mini=2, mega=2, seed=5)
