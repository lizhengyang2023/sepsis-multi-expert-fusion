from __future__ import annotations

from enum import Enum


class ExpertId(str, Enum):
    TREE = "tree"
    CHAMPION = "champion"
    COMP_OBS = "comp_obs"
