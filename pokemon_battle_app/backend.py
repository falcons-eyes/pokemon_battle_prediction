"""Model-facing backend for the Pokemon battle desktop application.

The module intentionally has no Qt dependency.  It can therefore be tested or reused
from a notebook, CLI, web API, or the PyQt GUI without changing prediction behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import math
from pathlib import Path
import sys
import types
import warnings

import joblib
import numpy as np
import pandas as pd

from .domain import IMMUNITY_ABILITIES, TYPE_MULTIPLIERS


STAT_COLUMNS = ("HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed")
FEATURE_LABELS = {
    "HP_diff": "HP 차이",
    "Attack_diff": "공격 차이",
    "Defense_diff": "방어 차이",
    "Sp_Atk_diff": "특수공격 차이",
    "Sp_Def_diff": "특수방어 차이",
    "Speed_diff": "스피드 차이",
    "LogHeight_diff": "키 차이(로그)",
    "LogWeight_diff": "몸무게 차이(로그)",
    "PhysicalPressure_diff": "물리 압박력",
    "SpecialPressure_diff": "특수 압박력",
    "TypeAdvantage_diff": "타입 상성",
}


@dataclass(frozen=True)
class PokemonView:
    id: int
    name_en: str
    name_ko: str
    type_1: str
    type_2: str | None
    image_path: Path | None
    stats: dict[str, float]
    abilities: tuple[str, ...]
    abilities_ko: tuple[str, ...]
    height: float
    weight: float

    @property
    def display_name(self) -> str:
        return f"{self.name_ko} · {self.name_en}  #{self.id}"

    @property
    def types(self) -> tuple[str, ...]:
        return tuple(x for x in (self.type_1, self.type_2) if x)


@dataclass(frozen=True)
class Evidence:
    feature: str
    label: str
    value: float
    probability_points: float


@dataclass(frozen=True)
class BattlePrediction:
    first: PokemonView
    second: PokemonView
    first_probability: float
    second_probability: float
    raw_first_probability: float
    calibrated_first_probability: float
    winner_id: int | None
    evidence: tuple[Evidence, ...]
    warnings: tuple[str, ...]
    direct_battles: int
    direct_first_wins: int
    direct_second_wins: int
    type_effect_first: float
    type_effect_second: float
    ability_type_effect_first: float
    ability_type_effect_second: float
    model_name: str

    @property
    def winner(self) -> PokemonView | None:
        if self.winner_id == self.first.id:
            return self.first
        if self.winner_id == self.second.id:
            return self.second
        return None


class PokemonBattleService:
    """Loads the trained bundle and exposes position-invariant predictions."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.day6_dir = Path(__file__).resolve().parents[1]
        if model_path:
            self.model_path = Path(model_path)
        else:
            app_model = self.day6_dir / "battle_refinement_outputs" / "pokemon_battle_app_model.joblib"
            legacy_model = self.day6_dir / "battle_refinement_outputs" / "pokemon_battle_refined_models.joblib"
            self.model_path = app_model if app_model.exists() else legacy_model
        if not self.model_path.is_absolute():
            self.model_path = (Path.cwd() / self.model_path).resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(f"학습 모델을 찾을 수 없습니다: {self.model_path}")

        self.compatibility_notes: list[str] = []
        self.bundle = self._load_bundle(self.model_path)
        self.feature_columns = tuple(self.bundle["feature_columns"])
        self.raw_model = self.bundle["raw_model"]
        self.calibrated_model = self.bundle.get("calibrated_model")
        self.type_multipliers = self.bundle.get("type_multipliers", TYPE_MULTIPLIERS)
        self.immunity_abilities = {
            key: set(value)
            for key, value in self.bundle.get("immunity_abilities", IMMUNITY_ABILITIES).items()
        }
        self.environment_versions = dict(self.bundle.get("environment_versions", {}))
        self._record_version_note()

        master_csv = self.day6_dir / "data" / "pokemon_master_corrected_with_abilities.csv"
        self.master = pd.read_csv(master_csv) if master_csv.exists() else self.bundle["pokemon_master"].copy()
        self.master["KaggleID"] = self.master["KaggleID"].astype(int)
        self.master_by_id = self.master.set_index("KaggleID", drop=False)

        combat_path = (
            self.day6_dir / "data" / "kaggle_pokedex_pokemon_data" / "final_combats.csv"
        )
        self.combats = pd.read_csv(combat_path).drop_duplicates() if combat_path.exists() else None
        self._views = {int(row["KaggleID"]): self._make_view(row) for _, row in self.master.iterrows()}

    @staticmethod
    def _install_legacy_pandas_alias() -> None:
        """Provide the pandas 1.x import path used inside the trusted local bundle."""
        module_name = "pandas.core.indexes.numeric"
        try:
            importlib.import_module(module_name)
            return
        except ModuleNotFoundError:
            pass
        module = types.ModuleType(module_name)
        module.Int64Index = pd.Index
        module.UInt64Index = pd.Index
        module.Float64Index = pd.Index
        sys.modules[module_name] = module

    def _load_bundle(self, path: Path) -> dict:
        self._install_legacy_pandas_alias()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bundle = joblib.load(path)
        for warning in caught:
            if "InconsistentVersionWarning" in warning.category.__name__:
                self.compatibility_notes.append(str(warning.message).split(". Use at your own risk")[0])
        required = {"raw_model", "feature_columns"}
        missing = required.difference(bundle)
        if missing:
            raise ValueError(f"모델 번들에 필수 항목이 없습니다: {sorted(missing)}")
        return bundle

    def _record_version_note(self) -> None:
        trained = self.bundle.get("environment_versions", {})
        try:
            import sklearn
            current = sklearn.__version__
        except Exception:
            return
        trained_version = str(trained.get("scikit_learn", ""))
        if trained_version and current != trained_version:
            note = f"모델 학습 scikit-learn {trained_version} / 현재 {current}"
            if note not in self.compatibility_notes:
                self.compatibility_notes.append(note)

    def _make_view(self, row: pd.Series) -> PokemonView:
        raw_image = str(row.get("Image", "")).strip()
        image_path = None
        if raw_image and raw_image.lower() != "nan":
            candidate = Path(raw_image)
            if not candidate.is_absolute():
                candidate = self.day6_dir / candidate
            if candidate.exists():
                image_path = candidate.resolve()
            else:
                fallback = self.day6_dir / "data" / "pokemon_images" / Path(raw_image).name
                image_path = fallback.resolve() if fallback.exists() else None
        def optional_text(value: object) -> str | None:
            return None if pd.isna(value) or not str(value).strip() else str(value).strip()
        def split_values(value: object) -> tuple[str, ...]:
            if pd.isna(value):
                return ()
            return tuple(x.strip() for x in str(value).split(";") if x.strip())
        return PokemonView(
            id=int(row["KaggleID"]),
            name_en=str(row["Name"]),
            name_ko=str(row.get("Name_ko") or row["Name"]),
            type_1=str(row["Type 1"]),
            type_2=optional_text(row.get("Type 2")),
            image_path=image_path,
            stats={column: float(row[column]) for column in STAT_COLUMNS},
            abilities=split_values(row.get("Abilities", "")),
            abilities_ko=split_values(row.get("Abilities_ko", "")),
            height=float(row.get("height", 0.0)),
            weight=float(row.get("weight", 0.0)),
        )

    def choices(self) -> list[PokemonView]:
        return sorted(self._views.values(), key=lambda p: (p.name_ko, p.name_en, p.id))

    def pokemon(self, pokemon_id: int) -> PokemonView:
        try:
            return self._views[int(pokemon_id)]
        except KeyError as exc:
            raise KeyError(f"포켓몬 ID {pokemon_id}를 찾지 못했습니다.") from exc

    def find(self, name_or_id: str | int) -> PokemonView:
        if isinstance(name_or_id, int) or str(name_or_id).strip().isdigit():
            return self.pokemon(int(name_or_id))
        query = str(name_or_id).strip().casefold()
        exact = [p for p in self._views.values() if query in {p.name_ko.casefold(), p.name_en.casefold()}]
        if len(exact) == 1:
            return exact[0]
        partial = [p for p in self._views.values() if query in p.display_name.casefold()]
        if len(partial) == 1:
            return partial[0]
        raise ValueError(f"'{name_or_id}'에 해당하는 포켓몬을 하나로 결정할 수 없습니다.")

    @staticmethod
    def _ability_set(row: pd.Series) -> set[str]:
        value = row.get("Abilities", "")
        return {x for x in str(value).split(";") if x and x != "nan"}

    def _potential_immunity(self, defender: pd.Series, attack_type: str) -> bool:
        return bool(self._ability_set(defender) & self.immunity_abilities.get(attack_type, set()))

    def _best_effect(
        self, attacker: pd.Series, defender: pd.Series, use_ability: bool = False
    ) -> tuple[float, tuple[str, ...]]:
        effects: list[float] = []
        blocked: list[str] = []
        for attack_type in (attacker["Type 1"], attacker.get("Type 2")):
            if pd.isna(attack_type) or not str(attack_type).strip():
                continue
            attack_type = str(attack_type)
            effect = 1.0
            for defend_type in (defender["Type 1"], defender.get("Type 2")):
                if pd.notna(defend_type) and str(defend_type).strip():
                    effect *= self.type_multipliers.get(attack_type, {}).get(str(defend_type), 1.0)
            if use_ability and self._potential_immunity(defender, attack_type):
                effect = 0.0
                blocked.append(attack_type)
            effects.append(float(effect))
        return (max(effects) if effects else 1.0), tuple(blocked)

    @staticmethod
    def _effect_score(effect: float) -> float:
        return -3.0 if effect == 0 else float(math.log2(effect))

    def _feature_frame(self, first_id: int, second_id: int) -> tuple[pd.DataFrame, dict]:
        first = self.master_by_id.loc[int(first_id)]
        second = self.master_by_id.loc[int(second_id)]
        values: dict[str, float] = {}
        for column in STAT_COLUMNS:
            key = column.replace(". ", "_") + "_diff"
            values[key] = float(first[column]) - float(second[column])
        values["LogHeight_diff"] = math.log1p(float(first["height"])) - math.log1p(float(second["height"]))
        values["LogWeight_diff"] = math.log1p(float(first["weight"])) - math.log1p(float(second["weight"]))
        values["PhysicalPressure_diff"] = (
            float(first["Attack"]) / (float(second["Defense"]) + 1)
            - float(second["Attack"]) / (float(first["Defense"]) + 1)
        )
        values["SpecialPressure_diff"] = (
            float(first["Sp. Atk"]) / (float(second["Sp. Def"]) + 1)
            - float(second["Sp. Atk"]) / (float(first["Sp. Def"]) + 1)
        )
        type_first, _ = self._best_effect(first, second, use_ability=False)
        type_second, _ = self._best_effect(second, first, use_ability=False)
        ability_first, first_blocked = self._best_effect(first, second, use_ability=True)
        ability_second, second_blocked = self._best_effect(second, first, use_ability=True)
        values["TypeAdvantage_diff"] = self._effect_score(type_first) - self._effect_score(type_second)
        frame = pd.DataFrame([{key: values[key] for key in self.feature_columns}], dtype="float32")
        details = {
            "type_first": type_first,
            "type_second": type_second,
            "ability_first": ability_first,
            "ability_second": ability_second,
            "first_blocked": first_blocked,
            "second_blocked": second_blocked,
        }
        return frame, details

    @staticmethod
    def _positive_probability(model, frame: pd.DataFrame) -> float:
        probability = float(model.predict_proba(frame)[0, 1])
        if not 0.0 <= probability <= 1.0:
            raise RuntimeError(
                "모델이 유효하지 않은 확률을 반환했습니다. 현재 환경에서 train_model을 다시 실행하세요."
            )
        return probability

    def _symmetric_probability(
        self,
        model,
        ab: pd.DataFrame,
        ba: pd.DataFrame,
    ) -> float:
        probability_ab = self._positive_probability(model, ab)
        probability_ba = self._positive_probability(model, ba)
        return float(np.clip(0.5 * (probability_ab + 1.0 - probability_ba), 0.0, 1.0))

    def _direct_record(self, first_id: int, second_id: int) -> tuple[int, int, int]:
        if self.combats is None:
            return 0, 0, 0
        rows = self.combats[
            ((self.combats["First_pokemon"] == first_id) & (self.combats["Second_pokemon"] == second_id))
            | ((self.combats["First_pokemon"] == second_id) & (self.combats["Second_pokemon"] == first_id))
        ]
        first_wins = int((rows["Winner"] == first_id).sum())
        second_wins = int((rows["Winner"] == second_id).sum())
        return len(rows), first_wins, second_wins

    def predict(self, first_id: int, second_id: int) -> BattlePrediction:
        first = self.pokemon(first_id)
        second = self.pokemon(second_id)
        ab, ab_details = self._feature_frame(first.id, second.id)
        ba, _ = self._feature_frame(second.id, first.id)

        if first.id == second.id:
            raw_probability = calibrated_probability = selected_probability = 0.5
        else:
            raw_probability = self._symmetric_probability(self.raw_model, ab, ba)
            calibrated_probability = (
                self._symmetric_probability(self.calibrated_model, ab, ba)
                if self.calibrated_model is not None else raw_probability
            )
            selected_probability = (
                raw_probability
                if self.bundle.get("selected_probability_model") == "보정 전"
                else calibrated_probability
            )

        evidence: list[Evidence] = []
        if first.id != second.id:
            selected_model = (
                self.raw_model
                if self.bundle.get("selected_probability_model") == "보정 전"
                else self.calibrated_model
            )
            neutral_ab = pd.concat([ab] * len(self.feature_columns), ignore_index=True)
            neutral_ba = pd.concat([ba] * len(self.feature_columns), ignore_index=True)
            for index, feature in enumerate(self.feature_columns):
                neutral_ab.loc[index, feature] = 0.0
                neutral_ba.loc[index, feature] = 0.0
            probability_ab = selected_model.predict_proba(neutral_ab)[:, 1]
            probability_ba = selected_model.predict_proba(neutral_ba)[:, 1]
            neutral_probabilities = 0.5 * (probability_ab + 1.0 - probability_ba)
            if np.any((neutral_probabilities < 0) | (neutral_probabilities > 1)):
                raise RuntimeError("모델 설명 계산에서 유효하지 않은 확률이 반환됐습니다.")
            for index, feature in enumerate(self.feature_columns):
                neutral_probability = float(neutral_probabilities[index])
                evidence.append(Evidence(
                    feature=feature,
                    label=FEATURE_LABELS.get(feature, feature),
                    value=float(ab.iloc[0][feature]),
                    probability_points=100.0 * (selected_probability - neutral_probability),
                ))
            evidence.sort(key=lambda item: abs(item.probability_points), reverse=True)

        warning_messages = [
            "이 확률은 combat 데이터의 승패 패턴이며 기술·아이템·레벨·실제 선택 특성까지 시뮬레이션한 값은 아닙니다."
        ]
        if ab_details["first_blocked"]:
            blocked = ", ".join(ab_details["first_blocked"])
            warning_messages.append(
                f"{second.name_ko}의 가능한 특성 때문에 {first.name_ko}의 {blocked} 타입 공격이 무효가 될 수 있습니다."
            )
        if ab_details["second_blocked"]:
            blocked = ", ".join(ab_details["second_blocked"])
            warning_messages.append(
                f"{first.name_ko}의 가능한 특성 때문에 {second.name_ko}의 {blocked} 타입 공격이 무효가 될 수 있습니다."
            )
        if self.compatibility_notes:
            warning_messages.append(
                "저장 모델과 현재 라이브러리 버전이 다릅니다. 앱은 호환 로더를 사용했지만 배포 전 현재 환경에서 모델을 다시 학습하는 것을 권장합니다."
            )

        direct_battles, direct_first_wins, direct_second_wins = self._direct_record(first.id, second.id)
        winner_id = None
        if selected_probability > 0.5:
            winner_id = first.id
        elif selected_probability < 0.5:
            winner_id = second.id
        return BattlePrediction(
            first=first,
            second=second,
            first_probability=selected_probability,
            second_probability=1.0 - selected_probability,
            raw_first_probability=raw_probability,
            calibrated_first_probability=calibrated_probability,
            winner_id=winner_id,
            evidence=tuple(evidence),
            warnings=tuple(warning_messages),
            direct_battles=direct_battles,
            direct_first_wins=direct_first_wins,
            direct_second_wins=direct_second_wins,
            type_effect_first=float(ab_details["type_first"]),
            type_effect_second=float(ab_details["type_second"]),
            ability_type_effect_first=float(ab_details["ability_first"]),
            ability_type_effect_second=float(ab_details["ability_second"]),
            model_name=str(self.bundle.get("selected_feature_set", "통계 개선 모델")),
        )
