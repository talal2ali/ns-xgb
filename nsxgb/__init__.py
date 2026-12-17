"""NS-XGB: XGBoost with neighbour fraud scores as features."""
from .features import summarise_scores
from .graph import build_links
from .model import NSXGB
from .stage1 import fit_stage1, score_links

__version__ = "1.0.0"
__all__ = ["NSXGB", "build_links", "fit_stage1", "score_links", "summarise_scores"]
