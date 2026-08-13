"""Rebuild the app model with the installed scikit-learn version.

This preserves the selected model design from the refinement notebook while avoiding
unsafe cross-version loading of its older scikit-learn 1.3 pickle.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from .domain import FEATURE_COLUMNS, IMMUNITY_ABILITIES, TYPE_MULTIPLIERS


DAY6_DIR = Path(__file__).resolve().parents[1]
MASTER_PATH = DAY6_DIR / "data" / "pokemon_master_corrected_with_abilities.csv"
COMBAT_PATH = DAY6_DIR / "data" / "kaggle_pokedex_pokemon_data" / "final_combats.csv"
OUTPUT_PATH = DAY6_DIR / "battle_refinement_outputs" / "pokemon_battle_app_model.joblib"
STATS = ("HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed")


def effect_score(effect: float) -> float:
    return -3.0 if effect == 0 else float(math.log2(effect))


def best_effect(attacker: pd.Series, defender: pd.Series) -> float:
    effects = []
    for attack_type in (attacker["Type 1"], attacker["Type 2"]):
        if pd.isna(attack_type):
            continue
        effect = 1.0
        for defend_type in (defender["Type 1"], defender["Type 2"]):
            if pd.notna(defend_type):
                effect *= TYPE_MULTIPLIERS.get(str(attack_type), {}).get(str(defend_type), 1.0)
        effects.append(effect)
    return max(effects) if effects else 1.0


def build_features(master: pd.DataFrame, combats: pd.DataFrame) -> pd.DataFrame:
    indexed = master.set_index("KaggleID", drop=False)
    first = indexed.loc[combats["First_pokemon"].to_numpy()].reset_index(drop=True)
    second = indexed.loc[combats["Second_pokemon"].to_numpy()].reset_index(drop=True)
    values: dict[str, object] = {}
    for column in STATS:
        values[column.replace(". ", "_") + "_diff"] = (
            first[column].to_numpy(float) - second[column].to_numpy(float)
        )
    values["LogHeight_diff"] = np.log1p(first["height"].to_numpy(float)) - np.log1p(second["height"].to_numpy(float))
    values["LogWeight_diff"] = np.log1p(first["weight"].to_numpy(float)) - np.log1p(second["weight"].to_numpy(float))
    values["PhysicalPressure_diff"] = (
        first["Attack"].to_numpy(float) / (second["Defense"].to_numpy(float) + 1)
        - second["Attack"].to_numpy(float) / (first["Defense"].to_numpy(float) + 1)
    )
    values["SpecialPressure_diff"] = (
        first["Sp. Atk"].to_numpy(float) / (second["Sp. Def"].to_numpy(float) + 1)
        - second["Sp. Atk"].to_numpy(float) / (first["Sp. Def"].to_numpy(float) + 1)
    )
    type_advantage = []
    for index in range(len(combats)):
        first_effect = best_effect(first.iloc[index], second.iloc[index])
        second_effect = best_effect(second.iloc[index], first.iloc[index])
        type_advantage.append(effect_score(first_effect) - effect_score(second_effect))
    values["TypeAdvantage_diff"] = type_advantage
    return pd.DataFrame(values, columns=FEATURE_COLUMNS, dtype="float32")


def symmetric_oof(model, x: pd.DataFrame, y: pd.Series, groups: pd.Series) -> np.ndarray:
    probability = np.zeros(len(x), dtype=float)
    for train, valid in GroupKFold(5).split(x, y, groups):
        fitted = RandomForestClassifier(**model.get_params()).fit(x.iloc[train], y.iloc[train])
        probability_ab = fitted.predict_proba(x.iloc[valid])[:, 1]
        probability_ba = fitted.predict_proba(-x.iloc[valid])[:, 1]
        probability[valid] = 0.5 * (probability_ab + 1 - probability_ba)
    return probability


def train(output_path: Path = OUTPUT_PATH) -> Path:
    master = pd.read_csv(MASTER_PATH)
    combats = pd.read_csv(COMBAT_PATH).drop_duplicates().reset_index(drop=True)
    y = (combats["Winner"] == combats["First_pokemon"]).astype("int8")
    pair_low = combats[["First_pokemon", "Second_pokemon"]].min(axis=1)
    pair_high = combats[["First_pokemon", "Second_pokemon"]].max(axis=1)
    groups = pair_low.astype(str) + "_" + pair_high.astype(str)
    print(f"특성 생성: {len(combats):,}건", flush=True)
    x = build_features(master, combats)
    estimator = RandomForestClassifier(
        n_estimators=120,
        min_samples_leaf=4,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    print("조합 단위 5-fold 검증", flush=True)
    probability = symmetric_oof(estimator, x, y, groups)
    metrics = {
        "accuracy": float(accuracy_score(y, probability > 0.5)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "log_loss": float(log_loss(y, np.clip(probability, 1e-6, 1 - 1e-6))),
        "brier_score": float(brier_score_loss(y, probability)),
    }
    print("전체 데이터 최종 학습", flush=True)
    estimator.fit(x, y)
    bundle = {
        "raw_model": estimator,
        "feature_columns": list(FEATURE_COLUMNS),
        "type_multipliers": TYPE_MULTIPLIERS,
        "immunity_abilities": IMMUNITY_ABILITIES,
        "selected_feature_set": "C. 올바른 타입",
        "selected_probability_model": "보정 전",
        "training_rows": len(x),
        "validation_metrics": metrics,
        "probability_meaning": "symmetric combat-pattern probability, not full game simulation",
        "environment_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "random_state": 42,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)
    print(f"저장: {output_path}")
    print("검증:", metrics)
    return output_path


if __name__ == "__main__":
    train()
