"""One experiment configuration, its scikit-learn pipeline, and the log fields that identify it."""
import json
from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_regression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from features import DIAGNOSTICS, STATISTICS, feature_columns
from models import MODEL_NAMES, PARAMS, make_model

SCALERS = {"minmax": MinMaxScaler, "standard": StandardScaler}
SELECTORS = ("f_regression", "rf_importance")
SEED = 42
BASE_SPLIT = "GroupKFold(5)"


def shuffled_split(repeat):
    return f"GroupKFold(5, shuffled, {repeat})"


@dataclass(frozen=True)
class Config:
    """Everything that can differ between two runs, except the seed and the folds. Model parameters are fixed."""
    model: str                      # "LR", "RF" or "GB"
    window: int = 0                 # N, 0 for raw features only
    statistics: tuple = ()          # of features.STATISTICS (or DIAGNOSTICS), in any order
    cycle: bool = False
    selector: str = ""
    k: int = 0
    pca: float = 0.0                # share of variance to keep, 0 for no PCA
    scaler: str = "minmax"

    def __post_init__(self):
        ordered = tuple(s for s in STATISTICS + DIAGNOSTICS if s in self.statistics)
        if len(ordered) != len(self.statistics):
            raise ValueError(f"unknown or repeated statistics: {self.statistics}")
        object.__setattr__(self, "statistics", ordered)
        if self.model not in MODEL_NAMES or self.scaler not in SCALERS:
            raise ValueError(f"unknown model or scaler: {self.model}, {self.scaler}")
        if bool(self.window) != bool(self.statistics):
            raise ValueError("a window and its statistics come together")
        if bool(self.selector) != bool(self.k) or (self.selector and self.selector not in SELECTORS):
            raise ValueError("a selector needs a name and a number of features")
        if self.pca and (self.scaler != "standard" or not 0 < self.pca < 1):
            raise ValueError("PCA needs standardized features and a share of variance between 0 and 1")
        if self.selector and self.pca:
            raise ValueError("selection and PCA are compared separately")

    @property
    def columns(self):
        return feature_columns(self.statistics, self.cycle)

    @property
    def uses_diagnostics(self):
        return bool(set(self.statistics) & set(DIAGNOSTICS))

    @property
    def feature_set(self):
        """Log field: the statistics and whether `cycle` is in."""
        return " + ".join(["raw", *self.statistics, *(["cycle"] if self.cycle else [])])

    @property
    def params(self):
        """Log field: the model parameters and every other choice of the pipeline."""
        choices = {"scaler": self.scaler}
        if self.selector:
            choices.update(selector=self.selector, k=self.k)
        if self.pca:
            choices.update(pca=self.pca)
        return json.dumps({**PARAMS[self.model], **choices})

    @property
    def label(self):
        """Short text for messages and tables."""
        extra = f" | {self.selector} top {self.k}" if self.selector else f" | PCA {self.pca:.0%}" if self.pca else ""
        extra += " | standard scaler" if self.scaler != "minmax" and not self.pca else ""
        window = f" N={self.window}" if self.window else ""
        return f"{self.model}{window} {self.feature_set}{extra}"

    def make_pipeline(self, seed=SEED):
        """Scaler, selector, PCA and model in one unfitted pipeline, so no step can see anything but the fit rows."""
        steps = [("scaler", SCALERS[self.scaler]())]
        if self.selector == "f_regression":
            steps.append(("selector", SelectKBest(f_regression, k=self.k)))
        elif self.selector == "rf_importance":
            steps.append(("selector", SelectFromModel(make_model("RF", seed), max_features=self.k, threshold=-np.inf)))
        if self.pca:
            steps.append(("pca", PCA(n_components=self.pca, svd_solver="full")))
        return Pipeline(steps + [("model", make_model(self.model, seed))])


@dataclass(frozen=True)
class Job:
    """A configuration with its seed and its fold assignment: one row of the log."""
    config: Config
    seed: int = field(default=SEED)
    split: str = field(default=BASE_SPLIT)

    def log_fields(self):
        c = self.config
        return {"model": MODEL_NAMES[c.model], "feature_set": c.feature_set, "window_N": c.window or "",
                "params": c.params, "seed": self.seed, "cv_split": self.split}

    @property
    def label(self):
        return (self.config.label + (f" | seed {self.seed}" if self.seed != SEED else "")
                + (f" | {self.split}" if self.split != BASE_SPLIT else ""))
