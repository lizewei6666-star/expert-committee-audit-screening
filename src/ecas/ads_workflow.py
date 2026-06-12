# -*- coding: utf-8 -*-
"""
ADS crash injury severity reproduction workflow for ECAS.

The generic ECAS utilities are defined in :mod:`ecas.core`. This module keeps
the manuscript's ADS-specific preprocessing, candidate generation, expert
committee, evidence ablation, and final test comparison. Manuscript-only post
hoc analyses such as SHAP, PDP plotting, neighborhood-support figures, and
supplementary visualization routines are intentionally excluded.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
TABPFN_LOCAL_CKPT = os.environ.get("ECAS_TABPFN_CHECKPOINT", "")
import gc
import json
import math
import time
import warnings
from dataclasses import dataclass
from itertools import product
from datetime import datetime

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, recall_score,
    confusion_matrix, classification_report, cohen_kappa_score, matthews_corrcoef
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.neighbors import NearestNeighbors

try:
    from scipy.stats import rankdata
    _HAS_SCIPY = True
except Exception:
    rankdata = None
    _HAS_SCIPY = False

try:
    from imblearn.over_sampling import SMOTE, ADASYN
    _HAS_IMBLEARN = True
except Exception:
    _HAS_IMBLEARN = False

try:
    from ctgan import CTGAN, TVAE
    _HAS_CTGAN = True
except Exception:
    _HAS_CTGAN = False

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

try:
    from catboost import CatBoostClassifier
    _HAS_CATBOOST = True
except Exception:
    _HAS_CATBOOST = False

try:
    from lightgbm import LGBMClassifier
    _HAS_LGBM = True
except Exception:
    _HAS_LGBM = False

try:
    from tabpfn import TabPFNClassifier
    _HAS_TABPFN = True
except Exception:
    _HAS_TABPFN = False

try:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from nflows.flows.base import Flow
    from nflows.distributions.normal import StandardNormal
    from nflows.transforms.base import CompositeTransform
    from nflows.transforms.permutations import RandomPermutation
    from nflows.transforms.autoregressive import MaskedPiecewiseRationalQuadraticAutoregressiveTransform
    _HAS_NF = True
except Exception:
    _HAS_NF = False



# ======================================================================================
# 0) Global config
# ======================================================================================
EXCEL_PATH = os.environ.get("ECAS_EXCEL_PATH", "")
BASE_OUTPUT_DIR = os.environ.get("ECAS_OUTPUT_DIR", os.path.abspath("outputs"))
RUN_TAG = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, f"run_{RUN_TAG}")
TARGET_COL = "Injury_3Class"
TARGET_MAP = {
    "No_Injury": 0,
    "Minor_Injury": 1,
    "ModeratePlus_Injury": 2,
}
TARGET_NAMES = {0: "No_Injury", 1: "Minor_Injury", 2: "ModeratePlus_Injury"}

RANDOM_SEED = 42
SEEDS = [42, 52, 62, 72, 82]
ENABLE_MULTI_SEED = True

TEST_SIZE = 0.30          # outer train/test = 7:3
INNER_VAL_SIZE = 0.30     # inner train/val   = 7:3

MODEL_N_JOBS = 1
MODEL_THREAD_COUNT = 1
FORCE_GAN_CPU = True
EPS = 1e-12

# severe class = class 2
MINORITY_FOCUS_CLASS = 2

BASE_SAMPLING_METHODS = ["smote", "nf", "adasyn", "ctgan", "tvae"]
BASE_FINAL_CANDIDATE_MODEL_NAMES = ["rf", "et", "hgb", "lr", "xgb", "catboost", "lgbm", "tabpfn"]

# committee pool
BASE_TEACHER_MODEL_NAMES = ["lr", "rf", "xgb", "tabpfn"]
N_TEACHER_FOLDS = 5
TEACHER_SUBSAMPLE = None

# audit density
KNN_K = 15
KNN_PCTL_LO = 5
KNN_PCTL_HI = 95

WORKFLOW_NAME = "ads_threeclass_ecas"
VERBOSE_PROGRESS = True

USE_HOUR_GROUP_FOR_MODELING = True
HOUR_GROUP_ORDER = ["EarlyMorning", "Morning", "Afternoon", "Evening"]


# ======================================================================================
# 1) Utilities
# ======================================================================================
def set_global_seed(seed: int):
    np.random.seed(seed)
    try:
        import random
        random.seed(seed)
    except Exception:
        pass
    if _HAS_NF:
        try:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
            try:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            except Exception:
                pass
        except Exception:
            pass


def cprint(msg=""):
    print(msg, flush=True)


def log_progress(msg=""):
    if VERBOSE_PROGRESS:
        print(msg, flush=True)


def _json_dump(obj, path):
    def _default(o):
        try:
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, (np.float16, np.float32, np.float64)):
                return float(o)
            if isinstance(o, (np.int8, np.int16, np.int32, np.int64)):
                return int(o)
            if isinstance(o, (np.bool_,)):
                return bool(o)
        except Exception:
            pass
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_default)


# ======================================================================================
# 2) Label-encoded wrapper for fragile estimators
# ======================================================================================
class LabelEncodedClassifierWrapper:
    def __init__(self, estimator):
        self.estimator = estimator
        self.classes_ = None
        self._class_to_idx = None

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        self.classes_ = np.array(sorted(np.unique(y)), dtype=int)
        self._class_to_idx = {int(c): i for i, c in enumerate(self.classes_)}
        y_enc = np.array([self._class_to_idx[int(v)] for v in y], dtype=int)
        self.estimator.fit(X, y_enc)
        return self

    def predict_proba(self, X):
        p = np.asarray(self.estimator.predict_proba(X), dtype=float)
        if p.ndim == 1:
            p = p.reshape(-1, 1)
        return p

    def predict(self, X):
        pred_enc = np.asarray(self.estimator.predict(X)).astype(int)
        pred_enc = np.clip(pred_enc, 0, len(self.classes_) - 1)
        return self.classes_[pred_enc]

    def __getattr__(self, name):
        return getattr(self.estimator, name)


# ======================================================================================
# 3) Model factory
# ======================================================================================
def _available_model(model_name: str):
    m = str(model_name).lower()
    mapping = {
        "rf": True,
        "et": True,
        "hgb": True,
        "lr": True,
        "xgb": _HAS_XGB,
        "catboost": _HAS_CATBOOST,
        "lgbm": _HAS_LGBM,
        "tabpfn": _HAS_TABPFN and bool(TABPFN_LOCAL_CKPT) and os.path.exists(TABPFN_LOCAL_CKPT),
    }
    return mapping.get(m, False)


def model_display_name(model_name: str):
    mp = {
        "rf": "RandomForest",
        "et": "ExtraTrees",
        "hgb": "HistGB",
        "lr": "LogisticRegression",
        "xgb": "XGBoost",
        "catboost": "CatBoost",
        "lgbm": "LightGBM",
        "tabpfn": "TabPFN",
    }
    return mp.get(model_name, model_name)


def get_sampling_methods():
    methods = []
    for m in BASE_SAMPLING_METHODS:
        if m in {"smote", "adasyn"} and not _HAS_IMBLEARN:
            continue
        if m in {"ctgan", "tvae"} and not _HAS_CTGAN:
            continue
        if m == "nf" and not _HAS_NF:
            continue
        methods.append(m)
    return methods


def get_final_candidate_model_names():
    return [m for m in BASE_FINAL_CANDIDATE_MODEL_NAMES if _available_model(m)]


def model_family(model_name: str):
    m = str(model_name).lower()
    if m in {"lr"}:
        return "linear"
    if m in {"rf", "et"}:
        return "bag"
    if m in {"hgb", "xgb", "lgbm", "catboost"}:
        return "boost"
    if m in {"tabpfn"}:
        return "foundation"
    return "other"


def get_base_expert_model_names():
    return [m for m in BASE_TEACHER_MODEL_NAMES if _available_model(m)]


def get_active_expert_model_names(backbone_model_name: str):
    base_pool = get_base_expert_model_names()
    fam = model_family(backbone_model_name)
    family_rep = {
        "linear": "lr",
        "bag": "rf",
        "boost": "xgb",
        "foundation": "tabpfn",
    }.get(fam, None)
    if family_rep is not None and family_rep in base_pool:
        active = [m for m in base_pool if m != family_rep]
        if len(active) > 0:
            return active
    return base_pool


def build_classifier(model_name="rf", seed=42):
    m = str(model_name).lower()

    if m == "rf":
        return RandomForestClassifier(
            n_estimators=600,
            random_state=seed,
            n_jobs=MODEL_N_JOBS,
            min_samples_leaf=2,
        )

    if m == "et":
        return ExtraTreesClassifier(
            n_estimators=800,
            random_state=seed,
            n_jobs=MODEL_N_JOBS,
            min_samples_leaf=2,
        )

    if m == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            max_depth=None,
            random_state=seed,
        )

    if m == "lr":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=3000,
                solver="lbfgs",
                random_state=seed,
            ))
        ])

    if m == "xgb":
        if not _HAS_XGB:
            raise ImportError("XGBoost not available.")
        base = XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.90,
            colsample_bytree=0.90,
            objective="multi:softprob",
            eval_metric="mlogloss",
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=MODEL_N_JOBS,
            tree_method="hist",
        )
        return LabelEncodedClassifierWrapper(base)

    if m == "catboost":
        if not _HAS_CATBOOST:
            raise ImportError("CatBoost not available.")
        return CatBoostClassifier(
            thread_count=MODEL_THREAD_COUNT,
            iterations=500,
            depth=6,
            learning_rate=0.05,
            loss_function="MultiClass",
            eval_metric="MultiClass",
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
        )

    if m == "lgbm":
        if not _HAS_LGBM:
            raise ImportError("LightGBM not available.")
        return LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.90,
            colsample_bytree=0.90,
            objective="multiclass",
            random_state=seed,
            n_jobs=MODEL_N_JOBS,
            verbosity=-1,
        )

    if m == "tabpfn":
        if not _HAS_TABPFN:
            raise ImportError("TabPFN not available.")

        if not os.path.exists(TABPFN_LOCAL_CKPT):
            raise FileNotFoundError(f"TabPFN checkpoint not found: {TABPFN_LOCAL_CKPT}")

        device = "cuda" if (torch.cuda.is_available() if _HAS_NF else False) else "cpu"

        try:
            base = TabPFNClassifier(
                model_path=TABPFN_LOCAL_CKPT,
                device=device
            )
        except TypeError:
            # Compatibility fallback for TabPFN versions with different signatures.
            base = TabPFNClassifier(
                model_path=TABPFN_LOCAL_CKPT
            )

        return LabelEncodedClassifierWrapper(base)


# ======================================================================================
# 4) Data preparation
# ======================================================================================
def map_hour_to_group(hour):
    hour = int(hour)
    if 0 <= hour <= 5:
        return "EarlyMorning"
    if 6 <= hour <= 11:
        return "Morning"
    if 12 <= hour <= 17:
        return "Afternoon"
    if 18 <= hour <= 23:
        return "Evening"
    return np.nan


def load_ads_final_table(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_excel(path)

    expected_cols = [
        "Incident_Month", "Is_Weekend", "Incident_Hour",
        "RoadwayType_Group", "RoadSurface_Group", "RoadCondition_Group",
        "Lighting_Group", "Weather_Group", "CrashWith_Group",
        "CPMovement_Group", "SVMovement_Group",
        "Mileage_Group", "VehicleAge_Group", "PostedSpeedLimit_Group",
        TARGET_COL,
    ]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    df[TARGET_COL] = df[TARGET_COL].map(TARGET_MAP)
    df = df.loc[df[TARGET_COL].notna()].copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    for c in ["Incident_Month", "Is_Weekend", "Incident_Hour"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.dropna(subset=["Incident_Month", "Is_Weekend", "Incident_Hour"], inplace=True)
    df["Incident_Month"] = df["Incident_Month"].astype(int)
    df["Is_Weekend"] = df["Is_Weekend"].astype(int)
    df["Incident_Hour"] = df["Incident_Hour"].astype(int)

    if USE_HOUR_GROUP_FOR_MODELING:
        df["Incident_Hour_Group"] = df["Incident_Hour"].apply(map_hour_to_group)
        df.dropna(subset=["Incident_Hour_Group"], inplace=True)
        df.drop(columns=["Incident_Hour"], inplace=True)

    cat_exclude = ["Incident_Month", "Is_Weekend", TARGET_COL]
    if not USE_HOUR_GROUP_FOR_MODELING and "Incident_Hour" in df.columns:
        cat_exclude.append("Incident_Hour")

    cat_cols = [c for c in df.columns if c not in cat_exclude]
    for c in cat_cols:
        df[c] = df[c].astype(str).str.strip()

    feature_cols = [c for c in df.columns if c != TARGET_COL]
    df = df[feature_cols + [TARGET_COL]].reset_index(drop=True)
    return df


def fit_ordinal_encoder(train_df: pd.DataFrame, feature_cols: list, cat_cols: list):
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if len(cat_cols) > 0:
        enc.fit(train_df[cat_cols])
    return enc


def transform_features(df: pd.DataFrame, feature_cols: list, cat_cols: list, num_cols: list, encoder):
    out_num = df[num_cols].astype(np.float32).values if len(num_cols) > 0 else np.zeros((len(df), 0), dtype=np.float32)
    if len(cat_cols) > 0:
        out_cat = encoder.transform(df[cat_cols]).astype(np.float32)
    else:
        out_cat = np.zeros((len(df), 0), dtype=np.float32)
    return np.concatenate([out_num, out_cat], axis=1).astype(np.float32)


def get_feature_schema(df: pd.DataFrame):
    feature_cols = [c for c in df.columns if c != TARGET_COL]
    if USE_HOUR_GROUP_FOR_MODELING:
        num_cols = ["Incident_Month", "Is_Weekend"]
    else:
        num_cols = ["Incident_Month", "Is_Weekend", "Incident_Hour"]
    cat_cols = [c for c in feature_cols if c not in num_cols]
    return feature_cols, num_cols, cat_cols


def split_outer_train_test(df: pd.DataFrame, seed: int):
    return train_test_split(
        df, test_size=TEST_SIZE, random_state=seed,
        stratify=df[TARGET_COL].values.astype(int)
    )


def split_inner_train_val(train_df: pd.DataFrame, seed: int):
    return train_test_split(
        train_df, test_size=INNER_VAL_SIZE, random_state=seed + 2024,
        stratify=train_df[TARGET_COL].values.astype(int)
    )


def prepare_outer_seed_data(seed):
    set_global_seed(seed)
    df = load_ads_final_table(EXCEL_PATH)
    train_df, test_df = split_outer_train_test(df, seed)
    feature_cols, num_cols, cat_cols = get_feature_schema(df)
    return train_df.copy(), test_df.copy(), feature_cols, num_cols, cat_cols, {"split_mode": "random_7_3"}


def prepare_encoded_xy(train_df: pd.DataFrame, eval_df: pd.DataFrame, feature_cols, num_cols, cat_cols):
    enc = fit_ordinal_encoder(train_df, feature_cols, cat_cols)
    X_train = transform_features(train_df, feature_cols, cat_cols, num_cols, enc)
    X_eval = transform_features(eval_df, feature_cols, cat_cols, num_cols, enc)
    y_train = train_df[TARGET_COL].values.astype(int)
    y_eval = eval_df[TARGET_COL].values.astype(int)
    return X_train, y_train, X_eval, y_eval, enc


def extract_xy_with_encoder(df: pd.DataFrame, feature_cols, num_cols, cat_cols, enc):
    X = transform_features(df, feature_cols, cat_cols, num_cols, enc)
    y = df[TARGET_COL].values.astype(int)
    return X, y


# ======================================================================================
# 5) adaptive targets / pool
# ======================================================================================
def count_by_class(y):
    return pd.Series(y).value_counts().sort_index().to_dict()


def adaptive_final_targets(counts: dict):
    counts = {int(k): int(v) for k, v in counts.items()}
    maj_cls = max(counts, key=counts.get)
    maj_n = int(counts[maj_cls])
    targets = {int(maj_cls): int(maj_n)}
    for c, n_c in counts.items():
        c = int(c)
        n_c = int(n_c)
        if c == int(maj_cls):
            continue
        tgt = int(math.ceil(math.sqrt(max(n_c, 1) * max(maj_n, 1))))
        tgt = max(tgt, n_c)
        tgt = min(tgt, maj_n)
        targets[c] = int(tgt)
    return targets, int(maj_cls), int(maj_n)


def adaptive_pool_targets(final_targets: dict, maj_cls: int, maj_n: int):
    pool_targets = {int(maj_cls): int(maj_n)}
    for c, final_tgt in final_targets.items():
        c = int(c)
        final_tgt = int(final_tgt)
        if c == int(maj_cls):
            continue
        pool_tgt = int(math.ceil(math.sqrt(max(final_tgt, 1) * max(maj_n, 1))))
        pool_tgt = max(pool_tgt, final_tgt)
        pool_tgt = min(pool_tgt, maj_n)
        pool_targets[c] = int(pool_tgt)
    return pool_targets


def need_from_targets(base_counts: dict, final_targets: dict):
    return {
        int(c): max(0, int(final_targets.get(int(c), 0)) - int(base_counts.get(int(c), 0)))
        for c in final_targets
    }


# ======================================================================================
# 6) resampling
# ======================================================================================
def _build_sampling_strategy(current_counts: dict, target_counts: dict):
    strategy = {}
    for c, tgt in target_counts.items():
        cur = int(current_counts.get(int(c), 0))
        if int(tgt) > cur:
            strategy[int(c)] = int(tgt)
    return strategy


def oversample_imblearn(method: str, X_real, y_real, target_counts: dict, seed=42):
    method = method.lower()
    cur_counts = count_by_class(y_real)
    strategy = _build_sampling_strategy(cur_counts, target_counts)
    if len(strategy) == 0 or (not _HAS_IMBLEARN):
        return X_real.copy(), y_real.copy().astype(int), np.zeros(len(y_real), dtype=bool)

    min_needed = 6
    for c in strategy.keys():
        if int(cur_counts.get(int(c), 0)) < min_needed:
            return X_real.copy(), y_real.copy().astype(int), np.zeros(len(y_real), dtype=bool)

    try:
        if method == "smote":
            sampler = SMOTE(sampling_strategy=strategy, k_neighbors=5, random_state=seed)
        elif method == "adasyn":
            sampler = ADASYN(sampling_strategy=strategy, n_neighbors=5, random_state=seed)
        else:
            raise ValueError(f"Unknown method: {method}")
        Xo, yo = sampler.fit_resample(X_real, y_real)
        is_syn = np.zeros(len(yo), dtype=bool)
        is_syn[len(y_real):] = True
        return Xo.astype(np.float32), yo.astype(int), is_syn
    except Exception:
        return X_real.copy(), y_real.copy().astype(int), np.zeros(len(y_real), dtype=bool)


def _safe_ctgan_fit_table(df_feat: pd.DataFrame) -> pd.DataFrame:
    X = df_feat.copy()
    for c in X.columns:
        dt = str(X[c].dtype)
        if dt.startswith("Int"):
            X[c] = X[c].astype("float64")
        elif dt == "boolean":
            X[c] = X[c].astype("int64")
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.dropna(axis=0, inplace=True)
    return X


def _ctgan_discrete_columns(df_feat: pd.DataFrame):
    disc_feats = []
    for c in df_feat.columns:
        s = df_feat[c]
        if pd.api.types.is_integer_dtype(s) and s.nunique() <= 100:
            disc_feats.append(c)
        if pd.api.types.is_numeric_dtype(s) and s.nunique() <= 5 and c not in disc_feats:
            disc_feats.append(c)
    return disc_feats


def ctgan_generate_exact(train_df_real, feature_names, gen_by_class: dict, epochs_base=80, seed=42):
    if not _HAS_CTGAN:
        raise ImportError("ctgan/rdt not installed.")
    X_list, y_list = [], []
    rs = np.random.RandomState(seed)

    for cls, need in gen_by_class.items():
        need = int(need)
        if need <= 0:
            continue
        df_sub = train_df_real.loc[train_df_real[TARGET_COL] == int(cls)].copy()

        if len(df_sub) < 20:
            idx = rs.choice(len(df_sub), size=need, replace=True)
            synth_df = df_sub.iloc[idx][feature_names].copy()
            X_list.append(synth_df)
            y_list.append(np.full(need, int(cls), dtype=int))
            continue

        epochs = int(max(epochs_base, 120 if int(cls) == 2 else 80))
        X_fit = _safe_ctgan_fit_table(df_sub[feature_names])
        if len(X_fit) < 20:
            idx = rs.choice(len(df_sub), size=need, replace=True)
            synth_df = df_sub.iloc[idx][feature_names].copy()
            X_list.append(synth_df)
            y_list.append(np.full(need, int(cls), dtype=int))
            continue

        disc_cols = _ctgan_discrete_columns(X_fit)
        bs = min(64, len(X_fit))
        if bs % 2 != 0:
            bs -= 1
        if bs < 2:
            bs = 2

        try:
            model = CTGAN(
                enable_gpu=(not FORCE_GAN_CPU),
                epochs=epochs,
                batch_size=bs,
                pac=1,
                verbose=False
            )
        except TypeError:
            model = CTGAN(
                cuda=(not FORCE_GAN_CPU),
                epochs=epochs,
                batch_size=bs,
                pac=1,
                verbose=False
            )
        model.fit(X_fit, discrete_columns=[c for c in disc_cols if c in X_fit.columns])

        synth = model.sample(need)
        for c in feature_names:
            if c not in synth.columns:
                synth[c] = 0
        synth = synth[feature_names].copy().replace([np.inf, -np.inf], np.nan).fillna(0)
        synth = synth.round().astype(np.float32)
        X_list.append(synth)
        y_list.append(np.full(len(synth), int(cls), dtype=int))

    if len(X_list) == 0:
        return np.zeros((0, len(feature_names))), np.zeros((0,), dtype=int), np.zeros((0,), dtype=bool)

    X_gen_df = pd.concat(X_list, axis=0, ignore_index=True)
    y_gen = np.concatenate(y_list, axis=0).astype(int)
    is_synth = np.ones(len(y_gen), dtype=bool)
    return X_gen_df.values.astype(np.float32), y_gen, is_synth


def ctgan_oversampling_to_targets(train_df_real, feature_names, target_counts, epochs_base=80, seed=42):
    cur_counts = train_df_real[TARGET_COL].value_counts().to_dict()
    gen_by_class = {
        int(cls): int(tgt) - int(cur_counts.get(int(cls), 0))
        for cls, tgt in target_counts.items()
        if int(tgt) > int(cur_counts.get(int(cls), 0))
    }
    X_gen, y_gen, is_syn_gen = ctgan_generate_exact(train_df_real, feature_names, gen_by_class, epochs_base=epochs_base, seed=seed)
    X_real = train_df_real[feature_names].values.astype(np.float32)
    y_real = train_df_real[TARGET_COL].astype(int).values
    if len(y_gen) == 0:
        return X_real.copy(), y_real.copy(), np.zeros(len(y_real), dtype=bool)
    X_over = np.concatenate([X_real, X_gen], axis=0)
    y_over = np.concatenate([y_real, y_gen], axis=0)
    is_synth = np.concatenate([np.zeros(len(y_real), dtype=bool), is_syn_gen], axis=0)
    return X_over, y_over, is_synth


def tvae_generate_exact(train_df_real, feature_names, gen_by_class: dict, epochs_base=120, seed=42):
    if not _HAS_CTGAN:
        raise ImportError("ctgan/rdt not installed.")
    X_list, y_list = [], []
    rs = np.random.RandomState(seed)

    for cls, need in gen_by_class.items():
        need = int(need)
        if need <= 0:
            continue
        df_sub = train_df_real.loc[train_df_real[TARGET_COL] == int(cls)].copy()

        if len(df_sub) < 20:
            idx = rs.choice(len(df_sub), size=need, replace=True)
            synth_df = df_sub.iloc[idx][feature_names].copy()
            X_list.append(synth_df)
            y_list.append(np.full(need, int(cls), dtype=int))
            continue

        epochs = int(max(epochs_base, 180 if int(cls) == 2 else 120))
        X_fit = _safe_ctgan_fit_table(df_sub[feature_names])
        if len(X_fit) < 20:
            idx = rs.choice(len(df_sub), size=need, replace=True)
            synth_df = df_sub.iloc[idx][feature_names].copy()
            X_list.append(synth_df)
            y_list.append(np.full(need, int(cls), dtype=int))
            continue

        disc_cols = _ctgan_discrete_columns(X_fit)
        model = TVAE(cuda=(not FORCE_GAN_CPU), epochs=epochs)
        model.fit(X_fit, discrete_columns=[c for c in disc_cols if c in X_fit.columns])

        synth = model.sample(need)
        for c in feature_names:
            if c not in synth.columns:
                synth[c] = 0
        synth = synth[feature_names].copy().replace([np.inf, -np.inf], np.nan).fillna(0)
        synth = synth.round().astype(np.float32)
        X_list.append(synth)
        y_list.append(np.full(len(synth), int(cls), dtype=int))

    if len(X_list) == 0:
        return np.zeros((0, len(feature_names))), np.zeros((0,), dtype=int), np.zeros((0,), dtype=bool)

    X_gen_df = pd.concat(X_list, axis=0, ignore_index=True)
    y_gen = np.concatenate(y_list, axis=0).astype(int)
    is_synth = np.ones(len(y_gen), dtype=bool)
    return X_gen_df.values.astype(np.float32), y_gen, is_synth


def tvae_oversampling_to_targets(train_df_real, feature_names, target_counts, epochs_base=120, seed=42):
    cur_counts = train_df_real[TARGET_COL].value_counts().to_dict()
    gen_by_class = {
        int(cls): int(tgt) - int(cur_counts.get(int(cls), 0))
        for cls, tgt in target_counts.items()
        if int(tgt) > int(cur_counts.get(int(cls), 0))
    }
    X_gen, y_gen, is_syn_gen = tvae_generate_exact(train_df_real, feature_names, gen_by_class, epochs_base=epochs_base, seed=seed)
    X_real = train_df_real[feature_names].values.astype(np.float32)
    y_real = train_df_real[TARGET_COL].astype(int).values
    if len(y_gen) == 0:
        return X_real.copy(), y_real.copy(), np.zeros(len(y_real), dtype=bool)
    X_over = np.concatenate([X_real, X_gen], axis=0)
    y_over = np.concatenate([y_real, y_gen], axis=0)
    is_synth = np.concatenate([np.zeros(len(y_real), dtype=bool), is_syn_gen], axis=0)
    return X_over, y_over, is_synth


def _nf_build_flow(dim: int, hidden_features: int = 128, n_transforms: int = 5, n_bins: int = 8):
    transforms = []
    for _ in range(n_transforms):
        transforms.append(RandomPermutation(features=dim))
        transforms.append(
            MaskedPiecewiseRationalQuadraticAutoregressiveTransform(
                features=dim,
                hidden_features=hidden_features,
                num_bins=n_bins,
                tails="linear",
                tail_bound=3.0,
                num_blocks=2,
                use_residual_blocks=True,
                random_mask=False,
                dropout_probability=0.0,
                activation=torch.relu,
            )
        )
    transform = CompositeTransform(transforms)
    base = StandardNormal([dim])
    return Flow(transform, base)


def _nf_postprocess_samples(synth: np.ndarray, ref_df: pd.DataFrame, feature_names: list):
    X = synth.copy()
    mins = ref_df[feature_names].min(axis=0).values
    maxs = ref_df[feature_names].max(axis=0).values
    X = np.clip(X, mins, maxs)
    X = np.rint(X)
    X = np.clip(X, mins, maxs)
    return X.astype(np.float32)


def nf_generate_exact(train_df_real: pd.DataFrame, feature_names: list, gen_by_class: dict,
                      epochs_base: int = 220, batch_size: int = 256, lr: float = 1e-3,
                      hidden_features: int = 128, n_transforms: int = 5, n_bins: int = 8,
                      seed: int = 42):
    if not _HAS_NF:
        raise ImportError("nflows/torch not installed.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rs = np.random.RandomState(seed)
    X_list, y_list = [], []

    for cls, need in gen_by_class.items():
        need = int(need)
        if need <= 0:
            continue
        df_sub = train_df_real.loc[train_df_real[TARGET_COL] == int(cls)].copy()
        if len(df_sub) < 30:
            idx = rs.choice(len(df_sub), size=need, replace=True)
            synth_df = df_sub.iloc[idx][feature_names].copy()
            X_list.append(synth_df)
            y_list.append(np.full(need, int(cls), dtype=int))
            continue

        X_fit_np = df_sub[feature_names].values.astype(np.float32)
        mu = X_fit_np.mean(axis=0, keepdims=True)
        sd = X_fit_np.std(axis=0, keepdims=True) + 1e-6
        Xz = (X_fit_np - mu) / sd
        dim = Xz.shape[1]

        flow = _nf_build_flow(dim=dim, hidden_features=hidden_features, n_transforms=n_transforms, n_bins=n_bins).to(device)
        ds = TensorDataset(torch.from_numpy(Xz))
        dl = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True, drop_last=False)
        opt = torch.optim.Adam(flow.parameters(), lr=lr)

        epochs = int(max(epochs_base, 300 if int(cls) == 2 else 220))
        flow.train()
        for _ in range(epochs):
            for (xb,) in dl:
                xb = xb.to(device)
                loss = -flow.log_prob(inputs=xb).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        flow.eval()
        with torch.no_grad():
            z_samp = flow.sample(need).cpu().numpy().astype(np.float32)

        X_samp = (z_samp * sd + mu).astype(np.float32)
        X_samp = _nf_postprocess_samples(X_samp, df_sub, feature_names)
        X_list.append(pd.DataFrame(X_samp, columns=feature_names))
        y_list.append(np.full(need, int(cls), dtype=int))

    if len(X_list) == 0:
        return np.zeros((0, len(feature_names))), np.zeros((0,), dtype=int), np.zeros((0,), dtype=bool)

    X_gen_df = pd.concat(X_list, axis=0, ignore_index=True)
    y_gen = np.concatenate(y_list, axis=0).astype(int)
    is_synth = np.ones(len(y_gen), dtype=bool)
    return X_gen_df.values.astype(np.float32), y_gen, is_synth


def nf_oversampling_to_targets(train_df_real, feature_names, target_counts, epochs_base=220, seed=42):
    cur_counts = train_df_real[TARGET_COL].value_counts().to_dict()
    gen_by_class = {
        int(cls): int(tgt) - int(cur_counts.get(int(cls), 0))
        for cls, tgt in target_counts.items()
        if int(tgt) > int(cur_counts.get(int(cls), 0))
    }
    X_gen, y_gen, is_syn_gen = nf_generate_exact(train_df_real, feature_names, gen_by_class, epochs_base=epochs_base, seed=seed)
    X_real = train_df_real[feature_names].values.astype(np.float32)
    y_real = train_df_real[TARGET_COL].astype(int).values
    if len(y_gen) == 0:
        return X_real.copy(), y_real.copy(), np.zeros(len(y_real), dtype=bool)
    X_over = np.concatenate([X_real, X_gen], axis=0)
    y_over = np.concatenate([y_real, y_gen], axis=0)
    is_synth = np.concatenate([np.zeros(len(y_real), dtype=bool), is_syn_gen], axis=0)
    return X_over, y_over, is_synth


def build_resampled_dataset(method: str, train_df_real: pd.DataFrame, feature_names: list, target_counts: dict, seed=42):
    method = str(method).lower()
    X_real = train_df_real[feature_names].values.astype(np.float32)
    y_real = train_df_real[TARGET_COL].astype(int).values

    if method == "smote":
        return oversample_imblearn("smote", X_real, y_real, target_counts, seed=seed)
    if method == "adasyn":
        return oversample_imblearn("adasyn", X_real, y_real, target_counts, seed=seed)
    if method == "ctgan":
        return ctgan_oversampling_to_targets(train_df_real, feature_names, target_counts, seed=seed)
    if method == "tvae":
        return tvae_oversampling_to_targets(train_df_real, feature_names, target_counts, seed=seed)
    if method == "nf":
        return nf_oversampling_to_targets(train_df_real, feature_names, target_counts, seed=seed)
    raise ValueError(f"Unknown sampling method: {method}")


# ======================================================================================
# 7) expert committee + audit features
# ======================================================================================
def train_expert_committee_real_only(X_real, y_real, model_names, n_splits=5, subsample=None, seed=42):
    if len(model_names) == 0:
        raise RuntimeError("No expert model available.")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    experts = []
    idx_all = np.arange(len(y_real))

    for fold, (tr_idx, _) in enumerate(skf.split(idx_all, y_real), 1):
        tr_idx2 = tr_idx
        if subsample is not None and len(tr_idx2) > subsample:
            rs = np.random.RandomState(seed + fold)
            tr_idx2 = rs.choice(tr_idx2, size=subsample, replace=False)

        for mi, model_name in enumerate(model_names):
            try:
                log_progress(f"[TEACHER][seed={seed}] fold={fold}/{n_splits} | model={model_display_name(model_name)} | n_train={len(tr_idx2)}")
                clf = build_classifier(model_name=model_name, seed=seed + 100 * fold + mi)
                clf.fit(X_real[tr_idx2], y_real[tr_idx2])
                experts.append({"fold": fold, "model_name": model_name, "clf": clf})
            except Exception as e:
                cprint(f"[WARN] skip expert {model_display_name(model_name)} due to: {e}")

    if len(experts) == 0:
        raise RuntimeError("All expert models failed.")
    return experts


def _union_sorted_classes_from_models(models):
    cls_all = []
    for item in models:
        clf = item["clf"] if isinstance(item, dict) else item
        try:
            cls_all.extend(list(np.asarray(clf.classes_).astype(int)))
        except Exception:
            continue
    return np.array(sorted(set(cls_all)), dtype=int)


def ensemble_predict_proba(models, X):
    if len(models) == 0:
        return np.zeros((len(X), 0), dtype=float), np.array([], dtype=int)

    classes_ref = _union_sorted_classes_from_models(models)
    if len(classes_ref) == 0:
        return np.zeros((len(X), 0), dtype=float), classes_ref

    C = len(classes_ref)
    probs = np.zeros((X.shape[0], C), dtype=float)
    n_ok = 0

    for item in models:
        clf = item["clf"] if isinstance(item, dict) else item
        try:
            p = np.asarray(clf.predict_proba(X), dtype=float)
            cls = np.asarray(clf.classes_).astype(int)
        except Exception:
            continue

        aligned = np.zeros((X.shape[0], C), dtype=float)
        for j, c in enumerate(classes_ref):
            if c in cls:
                aligned[:, j] = p[:, np.where(cls == c)[0][0]]
        probs += aligned
        n_ok += 1

    if n_ok == 0:
        return np.zeros((X.shape[0], C), dtype=float), classes_ref

    probs /= n_ok
    return probs, classes_ref


def expert_target_support(models, X, y_target):
    if len(models) == 0 or X.shape[0] == 0:
        return np.zeros((X.shape[0],), dtype=float)

    y_target = np.asarray(y_target).astype(int)
    preds = []

    for item in models:
        clf = item["clf"] if isinstance(item, dict) else item
        try:
            pred = np.asarray(clf.predict(X)).astype(int).ravel()
            if pred.shape[0] == X.shape[0]:
                preds.append(pred)
        except Exception:
            try:
                proba = np.asarray(clf.predict_proba(X), dtype=float)
                cls = np.asarray(clf.classes_).astype(int)
                pred = cls[np.argmax(proba, axis=1)]
                preds.append(pred.astype(int))
            except Exception:
                continue

    if len(preds) == 0:
        return np.zeros((X.shape[0],), dtype=float)

    preds = np.vstack(preds)
    return np.mean(preds == y_target[None, :], axis=0).astype(float)


def knn_density_score_real_ref(X_real_ref, X_query, k=15, pctl_lo=5, pctl_hi=95):
    if X_query.shape[0] == 0:
        return np.zeros((0,), dtype=float)
    if X_real_ref.shape[0] == 0:
        return np.zeros((len(X_query),), dtype=float)

    k = int(max(2, min(k, len(X_real_ref))))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(X_real_ref)
    dists, _ = nn.kneighbors(X_query, n_neighbors=k, return_distance=True)
    dmean = dists.mean(axis=1)

    lo = np.percentile(dmean, pctl_lo)
    hi = np.percentile(dmean, pctl_hi)
    denom = max(hi - lo, EPS)
    norm = np.clip((dmean - lo) / denom, 0.0, 1.0)
    dens = 1.0 - norm
    return dens.astype(float)


def classwise_density_scores(X_real, y_real, X_query, y_query):
    y_real = np.asarray(y_real).astype(int)
    y_query = np.asarray(y_query).astype(int)
    out = np.zeros((len(y_query),), dtype=float)

    for c in np.unique(y_query):
        idx_q = np.where(y_query == int(c))[0]
        idx_r = np.where(y_real == int(c))[0]
        X_ref = X_real[idx_r] if len(idx_r) >= 5 else X_real
        out[idx_q] = knn_density_score_real_ref(
            X_ref, X_query[idx_q], k=KNN_K, pctl_lo=KNN_PCTL_LO, pctl_hi=KNN_PCTL_HI
        )
    return out


def _percentile_rank(values):
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return x
    if np.allclose(x, x[0]):
        return np.full_like(x, 0.5, dtype=float)
    if _HAS_SCIPY and rankdata is not None:
        return (rankdata(x, method="average") - 1.0) / max(len(x) - 1, 1)
    s = pd.Series(x)
    return (s.rank(method="average", pct=True).values - 1.0 / len(x)) / max(1.0 - 1.0 / len(x), EPS)


def precompute_pool_audit_table(X_pool, y_pool, is_synth, X_real, y_real, experts, seed=42):
    synth_idx = np.where(is_synth)[0]
    if len(synth_idx) == 0:
        return pd.DataFrame(columns=[
            "pool_idx", "cls", "conf", "margin", "cons", "dens",
            "rank_conf", "rank_margin", "rank_cons", "rank_dens"
        ])

    log_progress(f"[EVIDENCE PRECOMPUTE][seed={seed}] start | n_synth_pool={len(synth_idx)}")
    Xs = X_pool[synth_idx]
    ys = y_pool[synth_idx].astype(int)

    log_progress(f"[EVIDENCE PRECOMPUTE][seed={seed}] ensemble_predict_proba ...")
    probs, classes = ensemble_predict_proba(experts, Xs)
    cls_to_col = {int(c): i for i, c in enumerate(classes.astype(int))}

    conf = np.zeros(len(synth_idx), dtype=float)
    margin = np.zeros(len(synth_idx), dtype=float)
    for i in range(len(synth_idx)):
        col = cls_to_col.get(int(ys[i]), None)
        if col is None or probs.shape[1] == 0:
            conf[i] = 0.0
            margin[i] = -1.0
        else:
            p_true = probs[i, col]
            p_other = np.max(np.delete(probs[i], col)) if probs.shape[1] > 1 else 0.0
            conf[i] = float(p_true)
            margin[i] = float(p_true - p_other)

    log_progress(f"[EVIDENCE PRECOMPUTE][seed={seed}] expert_target_support ...")
    cons = expert_target_support(experts, Xs, ys)

    log_progress(f"[EVIDENCE PRECOMPUTE][seed={seed}] classwise_density_scores ...")
    dens = classwise_density_scores(X_real, y_real, Xs, ys)

    details = pd.DataFrame({
        "pool_idx": synth_idx,
        "cls": ys,
        "conf": conf,
        "margin": margin,
        "cons": cons,
        "dens": dens,
    })

    details["rank_conf"] = 0.0
    details["rank_margin"] = 0.0
    details["rank_cons"] = 0.0
    details["rank_dens"] = 0.0

    for cls in sorted(details["cls"].unique().tolist()):
        mask = details["cls"].values == int(cls)
        details.loc[mask, "rank_conf"] = _percentile_rank(details.loc[mask, "conf"].values)
        details.loc[mask, "rank_margin"] = _percentile_rank(details.loc[mask, "margin"].values)
        details.loc[mask, "rank_cons"] = _percentile_rank(details.loc[mask, "cons"].values)
        details.loc[mask, "rank_dens"] = _percentile_rank(details.loc[mask, "dens"].values)

    log_progress(f"[EVIDENCE PRECOMPUTE][seed={seed}] done.")
    return details


# ======================================================================================
# 8) weight-free multi-audit selection
# ======================================================================================
@dataclass
class AuditSpec:
    name: str
    use_conf: bool
    use_margin: bool
    use_cons: bool
    use_dens: bool


def generate_audit_specs():
    specs = []
    for use_conf, use_margin, use_cons, use_dens in product([False, True], repeat=4):
        base = f"ecas_c{int(use_conf)}m{int(use_margin)}s{int(use_cons)}d{int(use_dens)}"
        if use_conf and use_margin and use_cons and use_dens:
            name = f"{base}_full"
        elif (not use_conf) and (not use_margin) and (not use_cons) and (not use_dens):
            name = f"{base}_all_off"
        else:
            name = base
        specs.append(AuditSpec(name, bool(use_conf), bool(use_margin), bool(use_cons), bool(use_dens)))
    return specs


def _pareto_front_indices(mat):
    n = mat.shape[0]
    if n == 0:
        return np.array([], dtype=int)
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        if dominated[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if np.all(mat[j] >= mat[i] - 1e-12) and np.any(mat[j] > mat[i] + 1e-12):
                dominated[i] = True
                break
    return np.where(~dominated)[0]


def _rank_by_pareto_then_mean(rank_mat):
    remaining = np.arange(rank_mat.shape[0], dtype=int)
    ordered = []
    layer_id = np.zeros(rank_mat.shape[0], dtype=int)
    cur_layer = 1

    while len(remaining) > 0:
        front_local = _pareto_front_indices(rank_mat[remaining])
        front_global = remaining[front_local]
        mean_rank = rank_mat[front_global].mean(axis=1)
        front_global = front_global[np.argsort(-mean_rank)]
        ordered.extend(front_global.tolist())
        layer_id[front_global] = cur_layer
        remaining = np.setdiff1d(remaining, front_global, assume_unique=False)
        cur_layer += 1

    return np.array(ordered, dtype=int), layer_id


def select_synth_by_audit_from_table(detail_df, base_counts, final_targets, spec: AuditSpec, seed=42):
    need_by_class = need_from_targets(base_counts, final_targets)
    if detail_df is None or detail_df.empty:
        return np.array([], dtype=int), pd.DataFrame()

    rs = np.random.RandomState(seed)
    keep_global = []

    for cls, need in need_by_class.items():
        cls = int(cls)
        need = int(need)
        if need <= 0:
            continue

        sub = detail_df.loc[detail_df["cls"].astype(int) == cls].copy().reset_index(drop=True)
        if len(sub) == 0:
            continue

        if not any([spec.use_conf, spec.use_margin, spec.use_cons, spec.use_dens]):
            take = min(need, len(sub))
            picked_rows = rs.choice(np.arange(len(sub)), size=take, replace=False)
            keep_global.append(sub.iloc[picked_rows]["pool_idx"].values.astype(int))
            continue

        rank_cols = []
        if spec.use_conf:
            rank_cols.append("rank_conf")
        if spec.use_margin:
            rank_cols.append("rank_margin")
        if spec.use_cons:
            rank_cols.append("rank_cons")
        if spec.use_dens:
            rank_cols.append("rank_dens")

        rank_mat = sub[rank_cols].values.astype(float)
        ordered_rows, layer_id = _rank_by_pareto_then_mean(rank_mat)
        sub["pareto_layer"] = layer_id
        sub["rank_mean"] = rank_mat.mean(axis=1)

        selected_rows = ordered_rows[:min(need, len(ordered_rows))]
        keep_global.append(sub.iloc[selected_rows]["pool_idx"].values.astype(int))

    if len(keep_global) == 0:
        keep_idx = np.array([], dtype=int)
    else:
        keep_idx = np.concatenate(keep_global).astype(int)

    return keep_idx, detail_df


# ======================================================================================
# 9) evaluation
# ======================================================================================
def severe_recall(y_true, y_pred, severe_class=MINORITY_FOCUS_CLASS):
    if np.any(y_true == severe_class):
        return float(recall_score(y_true, y_pred, labels=[severe_class], average=None, zero_division=0)[0])
    return 0.0


def fit_fixed_model(model_name, X_fit, y_fit, seed):
    clf = build_classifier(model_name=model_name, seed=int(seed) + 999)
    clf.fit(X_fit, y_fit)
    return clf


def evaluate_fixed_model(model_name, X_fit, y_fit, X_eval, y_eval, seed):
    clf = build_classifier(model_name=model_name, seed=int(seed) + 999)
    clf.fit(X_fit, y_fit)
    y_pred = np.asarray(clf.predict(X_eval)).astype(int)

    return {
        "selected_model_name": str(model_name),
        "acc": float(accuracy_score(y_eval, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_eval, y_pred)),
        "macro_f1": float(f1_score(y_eval, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_eval, y_pred, average="macro", zero_division=0)),
        "severe_recall": float(severe_recall(y_eval, y_pred, MINORITY_FOCUS_CLASS)),
        "w_f1": float(f1_score(y_eval, y_pred, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_eval, y_pred)),
        "mcc": float(matthews_corrcoef(y_eval, y_pred)),
        "confusion_matrix": confusion_matrix(y_eval, y_pred),
        "classification_report": classification_report(y_eval, y_pred, digits=4, zero_division=0),
    }


def _safe_se(std_value, n_value):
    n = int(n_value) if not pd.isna(n_value) else 0
    if n <= 1:
        return 0.0
    return float(std_value) / np.sqrt(float(n))


def summarize_mean_std_with_counts(df, group_cols, metric_cols):
    if df.empty:
        return pd.DataFrame()
    agg_map = {"n_rep": (metric_cols[0], "count")}
    for c in metric_cols:
        agg_map[f"mean_{c}"] = (c, "mean")
        agg_map[f"std_{c}"] = (c, "std")
    out = df.groupby(group_cols, as_index=False).agg(**agg_map)
    for c in out.columns:
        if c.startswith("std_"):
            out[c] = out[c].fillna(0.0)
    for c in metric_cols:
        out[f"se_{c}"] = [_safe_se(stdv, nv) for stdv, nv in zip(out[f"std_{c}"], out["n_rep"])]
    return out


def apply_one_se_backbone_selection(df_rank):
    if df_rank.empty:
        return df_rank, None
    df = df_rank.copy()
    best_idx = df["mean_val_balacc"].astype(float).idxmax()
    best_bal = float(df.loc[best_idx, "mean_val_balacc"])
    best_se = float(df.loc[best_idx, "se_val_balacc"])
    cutoff = best_bal - best_se

    df["within_one_se_balacc"] = (df["mean_val_balacc"].astype(float) >= cutoff - 1e-12).astype(int)
    df["is_selected_by_one_se"] = 0

    cand = df[df["within_one_se_balacc"] == 1].copy()
    if cand.empty:
        cand = df.copy()

    cand = cand.sort_values(
        ["mean_val_acc", "mean_val_macro_f1", "mean_val_macro_recall", "mean_val_balacc", "std_val_balacc"],
        ascending=[False, False, False, False, True]
    ).reset_index(drop=True)

    selected = cand.iloc[0].to_dict()
    mask = (
        (df["method"].astype(str) == str(selected["method"])) &
        (df["selected_model_name"].astype(str) == str(selected["selected_model_name"]))
    )
    df.loc[mask, "is_selected_by_one_se"] = 1
    df["one_se_balacc_best"] = best_bal
    df["one_se_balacc_se_best"] = best_se
    df["one_se_balacc_cutoff"] = cutoff

    df = df.sort_values(
        ["is_selected_by_one_se", "within_one_se_balacc", "mean_val_balacc", "mean_val_acc", "mean_val_macro_f1"],
        ascending=[False, False, False, False, False]
    ).reset_index(drop=True)
    return df, df[df["is_selected_by_one_se"] == 1].iloc[0].to_dict()


def apply_one_se_audit_selection(df_rank):
    if df_rank.empty:
        return df_rank, None

    df = df_rank.copy()
    df["audit_module_count"] = df[["use_conf", "use_margin", "use_cons", "use_dens"]].sum(axis=1)
    best_idx = df["mean_val_balacc"].astype(float).idxmax()
    best_bal = float(df.loc[best_idx, "mean_val_balacc"])
    best_se = float(df.loc[best_idx, "se_val_balacc"])
    cutoff = best_bal - best_se

    df["within_one_se_balacc"] = (df["mean_val_balacc"].astype(float) >= cutoff - 1e-12).astype(int)
    df["is_selected_by_one_se"] = 0

    cand = df[df["within_one_se_balacc"] == 1].copy()
    if cand.empty:
        cand = df.copy()

    cand = cand.sort_values(
        ["mean_val_acc", "mean_val_macro_f1", "mean_val_macro_recall", "mean_val_balacc", "std_val_balacc", "audit_name"],
        ascending=[False, False, False, False, True, True]
    ).reset_index(drop=True)

    selected = cand.iloc[0].to_dict()
    df.loc[df["audit_name"].astype(str) == str(selected["audit_name"]), "is_selected_by_one_se"] = 1
    df["one_se_balacc_best"] = best_bal
    df["one_se_balacc_se_best"] = best_se
    df["one_se_balacc_cutoff"] = cutoff

    df = df.sort_values(
        ["is_selected_by_one_se", "within_one_se_balacc", "mean_val_balacc", "mean_val_acc", "mean_val_macro_f1", "audit_name"],
        ascending=[False, False, False, False, False, True]
    ).reset_index(drop=True)
    return df, df[df["is_selected_by_one_se"] == 1].iloc[0].to_dict()


# ======================================================================================
# 10) workflow step 1: no-audit backbone selection
# ======================================================================================
def run_backbone_selection_suite(seeds=None):
    if seeds is None:
        seeds = SEEDS if ENABLE_MULTI_SEED else [RANDOM_SEED]

    rows = []
    methods = get_sampling_methods()
    models = get_final_candidate_model_names()

    cprint("\n" + "#" * 120)
    cprint("STEP 1: NO-AUDIT BACKBONE SELECTION ON INNER VALIDATION")
    cprint("#" * 120)
    cprint(f"candidate methods = {methods}")
    cprint(f"candidate models  = {[model_display_name(m) for m in models]}")

    for seed in seeds:
        train_df, _, feature_cols, num_cols, cat_cols, _ = prepare_outer_seed_data(seed)
        subtrain_df, val_df = split_inner_train_val(train_df, seed)

        X_sub, y_sub, X_val, y_val, enc = prepare_encoded_xy(subtrain_df, val_df, feature_cols, num_cols, cat_cols)
        fit_subtrain_df = subtrain_df.copy()
        fit_subtrain_df[feature_cols] = X_sub
        fit_val_df = val_df.copy()
        fit_val_df[feature_cols] = X_val

        base_counts = fit_subtrain_df[TARGET_COL].value_counts().to_dict()
        final_targets, maj_cls, maj_n = adaptive_final_targets(base_counts)
        cprint(f"[BACKBONE][seed={seed}] majority={maj_cls} ({maj_n}) | final_targets={final_targets}")

        for method in methods:
            try:
                log_progress(f"[BACKBONE][seed={seed}] build_resampled_dataset | method={method}")
                X_fit, y_fit, _ = build_resampled_dataset(method, fit_subtrain_df, feature_cols, final_targets, seed=seed)
            except Exception as e:
                cprint(f"[WARN] backbone build failed | seed={seed} method={method}: {e}")
                continue

            for model_name in models:
                try:
                    log_progress(f"[BACKBONE][seed={seed}] eval | method={method} | model={model_display_name(model_name)}")
                    res = evaluate_fixed_model(model_name, X_fit, y_fit, X_val, y_val, seed)
                    rows.append({
                        "seed": int(seed),
                        "method": str(method),
                        "selected_model_name": str(model_name),
                        "val_acc": float(res["acc"]),
                        "val_balacc": float(res["bal_acc"]),
                        "val_macro_f1": float(res["macro_f1"]),
                        "val_macro_recall": float(res["macro_recall"]),
                        "val_severe_recall": float(res["severe_recall"]),
                        "val_w_f1": float(res["w_f1"]),
                        "val_kappa": float(res["kappa"]),
                        "val_mcc": float(res["mcc"]),
                    })
                except Exception as e:
                    cprint(f"[WARN] backbone eval failed | seed={seed} method={method} model={model_name}: {e}")
        gc.collect()

    df_raw = pd.DataFrame(rows)
    metric_cols = ["val_acc", "val_balacc", "val_macro_f1", "val_macro_recall", "val_severe_recall", "val_w_f1", "val_kappa", "val_mcc"]
    df_rank = summarize_mean_std_with_counts(df_raw, ["method", "selected_model_name"], metric_cols)
    df_rank, best = apply_one_se_backbone_selection(df_rank)

    raw_path = os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_backbone_raw.csv")
    rank_path = os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_backbone_rank.csv")
    df_raw.to_csv(raw_path, index=False, encoding="utf-8-sig")
    df_rank.to_csv(rank_path, index=False, encoding="utf-8-sig")
    _json_dump({
        "selection_rule": "one_standard_error_on_BalAcc_then_Acc_then_MacroF1_then_MacroRecall_then_lower_variance",
        "best": best,
        "raw_csv": raw_path,
        "rank_csv": rank_path,
    }, os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_backbone_meta.json"))

    if best is not None:
        cprint(f"[BACKBONE][SELECTED] method={best['method']} | model={model_display_name(best['selected_model_name'])} | BalAcc={best['mean_val_balacc']:.4f} | cutoff={best['one_se_balacc_cutoff']:.4f}")
    return df_raw, df_rank, best


# ======================================================================================
# 10b) direct final prediction with selected no-audit backbone/method
# ======================================================================================
def run_selected_backbone_direct_test(base_method, base_model, seeds=None):
    if seeds is None:
        seeds = SEEDS if ENABLE_MULTI_SEED else [RANDOM_SEED]

    rows = []
    cprint("\n" + "#" * 120)
    cprint("STEP 1B: DIRECT FINAL PREDICTION WITH SELECTED NO-AUDIT BACKBONE")
    cprint("#" * 120)
    cprint(f"selected backbone: method={base_method} | model={model_display_name(base_model)}")

    for seed in seeds:
        cprint(f"\n[DIRECT TEST][seed={seed}] start")
        train_df, test_df, feature_cols, num_cols, cat_cols, _ = prepare_outer_seed_data(seed)
        X_train, y_train, X_test, y_test, enc = prepare_encoded_xy(train_df, test_df, feature_cols, num_cols, cat_cols)

        fit_train_df = train_df.copy()
        fit_train_df[feature_cols] = X_train

        base_counts = fit_train_df[TARGET_COL].value_counts().to_dict()
        final_targets, _, _ = adaptive_final_targets(base_counts)

        try:
            log_progress(f"[DIRECT TEST][seed={seed}] build_resampled_dataset | method={base_method}")
            X_fit, y_fit, _ = build_resampled_dataset(base_method, fit_train_df, feature_cols, final_targets, seed=seed)
            res = evaluate_fixed_model(base_model, X_fit, y_fit, X_test, y_test, seed)
            rows.append({
                "seed": int(seed),
                "method": str(base_method),
                "selected_model_name": str(base_model),
                "test_acc": float(res["acc"]),
                "test_balacc": float(res["bal_acc"]),
                "test_macro_f1": float(res["macro_f1"]),
                "test_macro_recall": float(res["macro_recall"]),
                "test_severe_recall": float(res["severe_recall"]),
                "test_w_f1": float(res["w_f1"]),
                "test_kappa": float(res["kappa"]),
                "test_mcc": float(res["mcc"]),
            })
        except Exception as e:
            cprint(f"[WARN] direct final test failed | seed={seed}: {e}")

    df_raw = pd.DataFrame(rows)
    metric_cols = ["test_acc", "test_balacc", "test_macro_f1", "test_macro_recall", "test_severe_recall", "test_w_f1", "test_kappa", "test_mcc"]
    df_rank = summarize_mean_std_with_counts(df_raw, ["method", "selected_model_name"], metric_cols)

    raw_path = os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_direct_backbone_test_raw.csv")
    rank_path = os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_direct_backbone_test_rank.csv")
    df_raw.to_csv(raw_path, index=False, encoding="utf-8-sig")
    df_rank.to_csv(rank_path, index=False, encoding="utf-8-sig")
    return df_raw, df_rank


# ======================================================================================
# 11) workflow step 2: four-audit ablation on fixed backbone
# ======================================================================================
def run_audit_selection_suite(base_method, base_model, seeds=None):
    if seeds is None:
        seeds = SEEDS if ENABLE_MULTI_SEED else [RANDOM_SEED]

    rows = []
    specs = generate_audit_specs()

    cprint("\n" + "#" * 120)
    cprint("STEP 2: ECAS EVIDENCE ABLATION ON FIXED BACKBONE")
    cprint("#" * 120)
    active_expert_names = get_active_expert_model_names(base_model)
    cprint(f"fixed backbone: method={base_method} | model={model_display_name(base_model)}")
    cprint(f"active experts: {[model_display_name(m) for m in active_expert_names]}")

    for seed in seeds:
        cprint(f"\n[ECAS][seed={seed}] start")
        train_df, _, feature_cols, num_cols, cat_cols, _ = prepare_outer_seed_data(seed)
        subtrain_df, val_df = split_inner_train_val(train_df, seed)

        X_sub, y_sub, X_val, y_val, enc = prepare_encoded_xy(subtrain_df, val_df, feature_cols, num_cols, cat_cols)
        fit_subtrain_df = subtrain_df.copy()
        fit_subtrain_df[feature_cols] = X_sub

        base_counts = fit_subtrain_df[TARGET_COL].value_counts().to_dict()
        final_targets, maj_cls, maj_n = adaptive_final_targets(base_counts)
        pool_targets = adaptive_pool_targets(final_targets, maj_cls, maj_n)

        log_progress(f"[ECAS][seed={seed}] train experts ...")
        experts = train_expert_committee_real_only(
            X_sub, y_sub, active_expert_names,
            n_splits=N_TEACHER_FOLDS, subsample=TEACHER_SUBSAMPLE, seed=seed
        )

        try:
            log_progress(f"[ECAS][seed={seed}] build shared pool ...")
            X_pool, y_pool, is_synth = build_resampled_dataset(base_method, fit_subtrain_df, feature_cols, pool_targets, seed=seed)
        except Exception as e:
            cprint(f"[WARN] audit pool build failed | seed={seed}: {e}")
            continue

        X_real = X_sub
        y_real = y_sub
        detail_df = precompute_pool_audit_table(X_pool, y_pool, is_synth, X_real, y_real, experts, seed=seed)

        for spec in specs:
            try:
                log_progress(f"[ECAS][seed={seed}] spec={spec.name}")
                keep_idx, _ = select_synth_by_audit_from_table(detail_df, base_counts, final_targets, spec, seed=seed)
                if len(keep_idx) > 0:
                    X_fit = np.concatenate([X_real, X_pool[keep_idx]], axis=0).astype(np.float32)
                    y_fit = np.concatenate([y_real, y_pool[keep_idx].astype(int)], axis=0)
                else:
                    X_fit = X_real.copy()
                    y_fit = y_real.copy()

                res = evaluate_fixed_model(base_model, X_fit, y_fit, X_val, y_val, seed)
                rows.append({
                    "seed": int(seed),
                    "audit_name": spec.name,
                    "use_conf": int(spec.use_conf),
                    "use_margin": int(spec.use_margin),
                    "use_cons": int(spec.use_cons),
                    "use_dens": int(spec.use_dens),
                    "method": str(base_method),
                    "selected_model_name": str(base_model),
                    "val_acc": float(res["acc"]),
                    "val_balacc": float(res["bal_acc"]),
                    "val_macro_f1": float(res["macro_f1"]),
                    "val_macro_recall": float(res["macro_recall"]),
                    "val_severe_recall": float(res["severe_recall"]),
                    "val_w_f1": float(res["w_f1"]),
                    "val_kappa": float(res["kappa"]),
                    "val_mcc": float(res["mcc"]),
                })
            except Exception as e:
                cprint(f"[WARN] audit eval failed | seed={seed} audit={spec.name}: {e}")

        gc.collect()

    df_raw = pd.DataFrame(rows)
    metric_cols = ["val_acc", "val_balacc", "val_macro_f1", "val_macro_recall", "val_severe_recall", "val_w_f1", "val_kappa", "val_mcc"]
    df_rank = summarize_mean_std_with_counts(
        df_raw,
        ["audit_name", "use_conf", "use_margin", "use_cons", "use_dens", "method", "selected_model_name"],
        metric_cols
    )
    df_rank, best = apply_one_se_audit_selection(df_rank)

    raw_path = os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_evidence_raw.csv")
    rank_path = os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_evidence_rank.csv")
    df_raw.to_csv(raw_path, index=False, encoding="utf-8-sig")
    df_rank.to_csv(rank_path, index=False, encoding="utf-8-sig")
    _json_dump({
        "selection_rule": "one_standard_error_on_BalAcc_then_Acc_then_MacroF1_then_MacroRecall_then_lower_variance",
        "best": best,
        "raw_csv": raw_path,
        "rank_csv": rank_path,
    }, os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_audit_meta.json"))

    if best is not None:
        cprint(f"[ECAS][SELECTED] {best['audit_name']} | conf={int(best['use_conf'])} margin={int(best['use_margin'])} cons={int(best['use_cons'])} dens={int(best['use_dens'])} | BalAcc={best['mean_val_balacc']:.4f} | cutoff={best['one_se_balacc_cutoff']:.4f}")
    return df_raw, df_rank, best


# ======================================================================================
# 12) workflow step 3: final test ranking over all audit combinations
# ======================================================================================
def run_final_test_comparison_suite(base_method, base_model, audit_rank_df, best_audit_name, seeds=None):
    if seeds is None:
        seeds = SEEDS if ENABLE_MULTI_SEED else [RANDOM_SEED]

    specs = generate_audit_specs()
    rows = []

    active_expert_names = get_active_expert_model_names(base_model)

    cprint("\n" + "#" * 120)
    cprint("STEP 3: FINAL TEST RANKING | evaluate all audit combinations on the same test splits")
    cprint("#" * 120)
    cprint(f"fixed backbone: method={base_method} | model={model_display_name(base_model)} | val_selected_best={best_audit_name}")
    cprint(f"active experts: {[model_display_name(m) for m in active_expert_names]}")

    for seed in seeds:
        cprint(f"\n[FINAL TEST][seed={seed}] start")
        train_df, test_df, feature_cols, num_cols, cat_cols, _ = prepare_outer_seed_data(seed)
        X_train_real, y_train_real, X_test, y_test, enc = prepare_encoded_xy(train_df, test_df, feature_cols, num_cols, cat_cols)

        fit_train_df = train_df.copy()
        fit_train_df[feature_cols] = X_train_real

        base_counts = fit_train_df[TARGET_COL].value_counts().to_dict()
        final_targets, maj_cls, maj_n = adaptive_final_targets(base_counts)
        pool_targets = adaptive_pool_targets(final_targets, maj_cls, maj_n)

        log_progress(f"[FINAL TEST][seed={seed}] train experts ...")
        experts = train_expert_committee_real_only(
            X_train_real, y_train_real, active_expert_names,
            n_splits=N_TEACHER_FOLDS, subsample=TEACHER_SUBSAMPLE, seed=seed
        )

        try:
            log_progress(f"[FINAL TEST][seed={seed}] build shared pool ...")
            X_pool, y_pool, is_synth = build_resampled_dataset(base_method, fit_train_df, feature_cols, pool_targets, seed=seed)
        except Exception as e:
            cprint(f"[WARN] final pool build failed | seed={seed}: {e}")
            continue

        detail_df = precompute_pool_audit_table(X_pool, y_pool, is_synth, X_train_real, y_train_real, experts, seed=seed)

        for spec in specs:
            try:
                log_progress(f"[FINAL TEST][seed={seed}] spec={spec.name}")
                keep_idx, _ = select_synth_by_audit_from_table(detail_df, base_counts, final_targets, spec, seed=seed)
                if len(keep_idx) > 0:
                    X_fit = np.concatenate([X_train_real, X_pool[keep_idx]], axis=0).astype(np.float32)
                    y_fit = np.concatenate([y_train_real, y_pool[keep_idx].astype(int)], axis=0)
                else:
                    X_fit = X_train_real.copy()
                    y_fit = y_train_real.copy()

                res = evaluate_fixed_model(base_model, X_fit, y_fit, X_test, y_test, seed)
                rows.append({
                    "seed": int(seed),
                    "audit_name": spec.name,
                    "use_conf": int(spec.use_conf),
                    "use_margin": int(spec.use_margin),
                    "use_cons": int(spec.use_cons),
                    "use_dens": int(spec.use_dens),
                    "is_all_off": int(spec.name == "ecas_c0m0s0d0_all_off"),
                    "is_best_val_audit": int(spec.name == best_audit_name),
                    "method": str(base_method),
                    "selected_model_name": str(base_model),
                    "test_acc": float(res["acc"]),
                    "test_balacc": float(res["bal_acc"]),
                    "test_macro_f1": float(res["macro_f1"]),
                    "test_macro_recall": float(res["macro_recall"]),
                    "test_severe_recall": float(res["severe_recall"]),
                    "test_w_f1": float(res["w_f1"]),
                    "test_kappa": float(res["kappa"]),
                    "test_mcc": float(res["mcc"]),
                })
            except Exception as e:
                cprint(f"[WARN] final test failed | seed={seed} audit={spec.name}: {e}")

        gc.collect()

    df_raw = pd.DataFrame(rows)
    metric_cols = ["test_acc", "test_balacc", "test_macro_f1", "test_macro_recall", "test_severe_recall", "test_w_f1", "test_kappa", "test_mcc"]
    df_rank = summarize_mean_std_with_counts(
        df_raw,
        ["audit_name", "use_conf", "use_margin", "use_cons", "use_dens", "is_all_off", "is_best_val_audit", "method", "selected_model_name"],
        metric_cols
    )

    if not df_rank.empty:
        df_rank = df_rank.sort_values(
            ["mean_test_balacc", "mean_test_acc", "mean_test_macro_f1", "std_test_balacc", "audit_name"],
            ascending=[False, False, False, True, True]
        ).reset_index(drop=True)
        df_rank["test_rank_balacc"] = np.arange(1, len(df_rank) + 1)

        val_cols = [
            "audit_name", "mean_val_balacc", "std_val_balacc", "mean_val_acc", "mean_val_macro_f1",
            "mean_val_macro_recall", "mean_val_severe_recall",
            "within_one_se_balacc", "is_selected_by_one_se",
            "one_se_balacc_best", "one_se_balacc_se_best", "one_se_balacc_cutoff"
        ]
        val_merge = audit_rank_df[val_cols].copy() if audit_rank_df is not None and not audit_rank_df.empty else pd.DataFrame(columns=val_cols)
        if not val_merge.empty:
            val_merge = val_merge.sort_values(
                ["mean_val_balacc", "mean_val_acc", "mean_val_macro_f1", "audit_name"],
                ascending=[False, False, False, True]
            ).reset_index(drop=True)
            val_merge["val_rank_balacc"] = np.arange(1, len(val_merge) + 1)
            df_rank = df_rank.merge(val_merge, on="audit_name", how="left")
            df_rank["rank_delta_test_minus_val"] = df_rank["test_rank_balacc"] - df_rank["val_rank_balacc"]
            df_rank["selection_consistent_top1"] = (
                (df_rank["is_selected_by_one_se"] == 1) & (df_rank["test_rank_balacc"] == 1)
            ).astype(int)

    raw_path = os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_final_test_raw.csv")
    rank_path = os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_final_test_rank.csv")
    compare_path = os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_final_compare_table.csv")
    consistency_path = os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_val_test_consistency.csv")
    df_raw.to_csv(raw_path, index=False, encoding="utf-8-sig")
    df_rank.to_csv(rank_path, index=False, encoding="utf-8-sig")

    if not df_rank.empty:
        display_cols = [
            "audit_name", "is_all_off", "is_best_val_audit", "method", "selected_model_name",
            "test_rank_balacc", "val_rank_balacc", "rank_delta_test_minus_val",
            "within_one_se_balacc", "is_selected_by_one_se"
        ]
        for metric in ["balacc", "acc", "macro_f1", "macro_recall", "severe_recall", "w_f1", "kappa", "mcc"]:
            mean_col = f"mean_test_{metric}"
            std_col = f"std_test_{metric}"
            if mean_col in df_rank.columns and std_col in df_rank.columns:
                df_rank[f"test_{metric}_pm"] = df_rank[mean_col].map(lambda x: f"{x:.4f}") + "+/-" + df_rank[std_col].map(lambda x: f"{x:.4f}")
                display_cols.append(f"test_{metric}_pm")
        df_rank[display_cols].to_csv(compare_path, index=False, encoding="utf-8-sig")

        consistency_cols = [
            "audit_name", "is_all_off", "is_best_val_audit", "within_one_se_balacc", "is_selected_by_one_se",
            "val_rank_balacc", "test_rank_balacc", "rank_delta_test_minus_val",
            "mean_val_balacc", "mean_test_balacc",
            "mean_val_macro_f1", "mean_test_macro_f1",
            "mean_val_severe_recall", "mean_test_severe_recall",
        ]
        keep_consistency_cols = [c for c in consistency_cols if c in df_rank.columns]
        df_rank[keep_consistency_cols].to_csv(consistency_path, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame().to_csv(compare_path, index=False, encoding="utf-8-sig")
        pd.DataFrame().to_csv(consistency_path, index=False, encoding="utf-8-sig")

    return df_raw, df_rank


# ======================================================================================
# 13) comparison table: direct selected backbone vs all-off vs best-audit
# ======================================================================================
def build_direct_vs_ecas_compare_table(direct_rank_df, final_rank_df):
    rows = []

    # direct backbone
    if direct_rank_df is not None and not direct_rank_df.empty:
        row = direct_rank_df.iloc[0].to_dict()
        out = {"variant": "selected_backbone_direct"}
        for metric in ["acc", "balacc", "macro_f1", "macro_recall", "severe_recall", "w_f1", "kappa", "mcc"]:
            out[f"{metric}_pm"] = f"{row.get(f'mean_test_{metric}', np.nan):.4f} +/- {row.get(f'std_test_{metric}', np.nan):.4f}"
        rows.append(out)

    # all-off and selected best audit
    if final_rank_df is not None and not final_rank_df.empty:
        tmp = final_rank_df.copy()

        all_off = tmp.loc[tmp["is_all_off"] == 1]
        if not all_off.empty:
            row = all_off.iloc[0].to_dict()
            out = {"variant": "audit_all_off"}
            for metric in ["acc", "balacc", "macro_f1", "macro_recall", "severe_recall", "w_f1", "kappa", "mcc"]:
                out[f"{metric}_pm"] = f"{row.get(f'mean_test_{metric}', np.nan):.4f} +/- {row.get(f'std_test_{metric}', np.nan):.4f}"
            rows.append(out)

        best_audit = tmp.loc[tmp["is_best_val_audit"] == 1]
        if not best_audit.empty:
            row = best_audit.iloc[0].to_dict()
            out = {"variant": "audit_best_val_selected"}
            for metric in ["acc", "balacc", "macro_f1", "macro_recall", "severe_recall", "w_f1", "kappa", "mcc"]:
                out[f"{metric}_pm"] = f"{row.get(f'mean_test_{metric}', np.nan):.4f} +/- {row.get(f'std_test_{metric}', np.nan):.4f}"
            rows.append(out)

    comp_df = pd.DataFrame(rows)
    comp_path = os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_direct_vs_ecas_compare.csv")
    comp_df.to_csv(comp_path, index=False, encoding="utf-8-sig")
    return comp_df, comp_path



# ======================================================================================

# ======================================================================================
# 14) Main ECAS workflow and runtime configuration
# ======================================================================================
def configure_runtime(
    excel_path=None,
    output_dir=None,
    seeds=None,
    tabpfn_checkpoint=None,
    workflow_name=None,
    verbose=None,
):
    """Configure file paths and run options without changing ECAS logic."""
    global EXCEL_PATH, BASE_OUTPUT_DIR, OUTPUT_DIR, SEEDS, ENABLE_MULTI_SEED
    global TABPFN_LOCAL_CKPT, WORKFLOW_NAME, VERBOSE_PROGRESS

    if excel_path is not None:
        EXCEL_PATH = str(excel_path)
    if output_dir is not None:
        BASE_OUTPUT_DIR = os.path.abspath(str(output_dir))
    if tabpfn_checkpoint is not None:
        TABPFN_LOCAL_CKPT = str(tabpfn_checkpoint)
    if workflow_name is not None:
        WORKFLOW_NAME = str(workflow_name)
    if verbose is not None:
        VERBOSE_PROGRESS = bool(verbose)
    if seeds is not None:
        SEEDS = [int(s) for s in seeds]
        ENABLE_MULTI_SEED = len(SEEDS) > 1

    OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, f"run_{RUN_TAG}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return OUTPUT_DIR


def run_workflow(seeds=None):
    """Run the main ECAS workflow without manuscript-only post hoc analyses."""
    t0 = time.time()
    if not EXCEL_PATH:
        raise ValueError("EXCEL_PATH is empty. Provide --excel-path or set ECAS_EXCEL_PATH.")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if seeds is None:
        seeds = SEEDS if ENABLE_MULTI_SEED else [RANDOM_SEED]
    seeds = [int(s) for s in seeds]

    backbone_raw, backbone_rank, best_backbone = run_backbone_selection_suite(seeds=seeds)
    if best_backbone is None:
        raise RuntimeError("No valid backbone was selected.")
    base_method = str(best_backbone["method"])
    base_model = str(best_backbone["selected_model_name"])

    direct_raw, direct_rank = run_selected_backbone_direct_test(
        base_method=base_method, base_model=base_model, seeds=seeds
    )

    audit_raw, audit_rank, best_audit = run_audit_selection_suite(
        base_method=base_method, base_model=base_model, seeds=seeds
    )
    if best_audit is None:
        raise RuntimeError("No valid ECAS evidence configuration was selected.")
    val_selected_audit_name = str(best_audit["audit_name"])

    final_raw, final_rank = run_final_test_comparison_suite(
        base_method=base_method,
        base_model=base_model,
        audit_rank_df=audit_rank,
        best_audit_name=val_selected_audit_name,
        seeds=seeds,
    )

    compare_df, compare_path = build_direct_vs_ecas_compare_table(direct_rank, final_rank)

    test_best_audit_name = val_selected_audit_name
    test_best_audit_row = None
    if final_rank is not None and not final_rank.empty and "audit_name" in final_rank.columns:
        final_rank_sorted = final_rank.copy()
        if "test_rank_balacc" in final_rank_sorted.columns:
            final_rank_sorted = final_rank_sorted.sort_values(
                ["test_rank_balacc", "audit_name"], ascending=[True, True]
            ).reset_index(drop=True)
        elif "mean_test_balacc" in final_rank_sorted.columns:
            final_rank_sorted = final_rank_sorted.sort_values(
                ["mean_test_balacc", "mean_test_acc", "mean_test_macro_f1", "audit_name"],
                ascending=[False, False, False, True],
            ).reset_index(drop=True)
        test_best_audit_row = final_rank_sorted.iloc[0].to_dict()
        test_best_audit_name = str(test_best_audit_row["audit_name"])

    meta = {
        "workflow": WORKFLOW_NAME,
        "method_name": "Expert-Committee Audit Screening",
        "method_abbreviation": "ECAS",
        "selection_notes": {
            "step1_backbone": "inner holdout per seed + multi-seed aggregation + one-standard-error on Balanced Accuracy",
            "step1b_direct_test": "selected no-audit backbone/method evaluated directly on outer test under the same multi-seed protocol",
            "step2_ecas_evidence_ablation": "fixed backbone + 16 ECAS evidence configurations + one-standard-error on Balanced Accuracy",
            "step3_test": "same backbone; evaluate all 16 ECAS evidence configurations on test and compare their ranking with inner-validation selection",
            "adaptive_targets": "final target = ceil(sqrt(n_c * n_majority)); pool target = ceil(sqrt(target_c * n_majority))",
            "sample_acceptance": "within-class percentile normalization + Pareto non-dominated sorting + quota-constrained retention",
            "expert_base_pool": get_base_expert_model_names(),
            "active_expert_pool_for_selected_backbone": get_active_expert_model_names(base_model),
            "task": "ADS three-class crash injury severity prediction",
            "splits": {"outer_train_test": "7:3", "inner_train_val": "7:3"},
        },
        "best_backbone": best_backbone,
        "best_ecas_validation_selected": best_audit,
        "test_best_ecas": test_best_audit_row,
        "test_best_ecas_name": test_best_audit_name,
        "output_files": {
            "backbone_raw": os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_backbone_raw.csv"),
            "backbone_rank": os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_backbone_rank.csv"),
            "direct_backbone_test_raw": os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_direct_backbone_test_raw.csv"),
            "direct_backbone_test_rank": os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_direct_backbone_test_rank.csv"),
            "ecas_evidence_raw": os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_evidence_raw.csv"),
            "ecas_evidence_rank": os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_evidence_rank.csv"),
            "final_test_raw": os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_final_test_raw.csv"),
            "final_test_rank": os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_final_test_rank.csv"),
            "final_compare_table": os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_final_compare_table.csv"),
            "direct_vs_ecas_compare": compare_path,
            "val_test_consistency": os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_val_test_consistency.csv"),
        },
        "elapsed_min": (time.time() - t0) / 60.0,
    }

    meta_path = os.path.join(OUTPUT_DIR, f"{WORKFLOW_NAME}_meta.json")
    _json_dump(meta, meta_path)

    cprint("\n" + "=" * 120)
    cprint(f"DONE. elapsed = {(time.time() - t0) / 60.0:.2f} min")
    cprint(f"validation-selected ECAS evidence configuration = {val_selected_audit_name}")
    cprint(f"test-best ECAS evidence configuration = {test_best_audit_name}")
    cprint(f"OUTPUT_DIR = {OUTPUT_DIR}")
    cprint(f"META = {meta_path}")
    cprint("=" * 120)
    return meta
