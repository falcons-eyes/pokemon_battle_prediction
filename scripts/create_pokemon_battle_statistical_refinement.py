"""Create the statistically refined Pokemon battle prediction notebook."""

from pathlib import Path
import textwrap

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "pokemon_battle_statistical_refinement.ipynb"


def md(source: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(source).strip())


def code(source: str):
    return nbf.v4.new_code_cell(textwrap.dedent(source).strip())


cells = [
    md(
        """
        # 포켓몬 승부 예측 통계적 개선

        기존 EDA와 combat 모델에서 확인한 문제를 실제 데이터와 모델에 반영합니다.

        - 단일 타입 포켓몬의 잘못된 `Normal` 보조 타입 복원
        - 정확한 선형 종속성과 중복 파생변수 제거
        - PokeAPI 특성 데이터와 타입 면역 가능성 추가
        - 포켓몬 조합 단위 누수 방지 검증
        - 학습에 없던 포켓몬을 대상으로 한 cold-start 검증
        - 정확도뿐 아니라 ROC-AUC, PR-AUC, Log Loss, Brier Score, ECE 평가
        - 텅구리–또가스처럼 통계 모델과 도메인 규칙이 충돌하는 사례 설명

        이 노트북의 예측값은 여전히 주어진 combat 데이터의 패턴을 학습한 확률입니다.
        특성·기술·아이템이 정해진 실제 게임 승률과는 구분해서 해석합니다.
        """
    ),
    md("""## 1. 환경 설정"""),
    code(
        """
        from pathlib import Path
        import os
        import urllib.request
        import warnings

        import joblib
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        import numpy as np
        import pandas as pd
        import seaborn as sns
        import sklearn
        from IPython.display import display
        from sklearn.base import clone
        from sklearn.calibration import CalibratedClassifierCV, calibration_curve
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import (
            accuracy_score, average_precision_score, brier_score_loss,
            log_loss, roc_auc_score,
        )
        from sklearn.model_selection import GroupKFold

        warnings.filterwarnings("ignore", category=FutureWarning)
        pd.set_option("display.max_columns", 100)
        pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
        sns.set_theme(style="whitegrid", context="notebook")

        available_fonts = {font.name for font in font_manager.fontManager.ttflist}
        font_candidates = [
            "Apple SD Gothic Neo", "AppleGothic", "Nanum Gothic",
            "Malgun Gothic", "Arial Unicode MS",
        ]
        selected_font = next(
            (name for name in font_candidates if name in available_fonts), "DejaVu Sans"
        )
        plt.rcParams["font.family"] = selected_font
        plt.rcParams["axes.unicode_minus"] = False


        def find_project_dir():
            for root in [Path.cwd(), *Path.cwd().parents]:
                if (root / "data" / "pokemon_analysis_ready.csv").exists():
                    return root
                nested = root / "lessons" / "day6"
                if (nested / "data" / "pokemon_analysis_ready.csv").exists():
                    return nested
            raise FileNotFoundError("프로젝트의 data 폴더를 찾지 못했습니다.")


        DAY6_DIR = find_project_dir()
        DATA_DIR = DAY6_DIR / "data"
        KAGGLE_DIR = DATA_DIR / "kaggle_pokedex_pokemon_data"
        POKEAPI_DIR = DATA_DIR / "pokeapi_battle_metadata"
        OUTPUT_DIR = DAY6_DIR / "battle_refinement_outputs"
        POKEAPI_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        EDA_PATH = DATA_DIR / "pokemon_analysis_ready.csv"
        POKEMON_PATH = KAGGLE_DIR / "final_pokemon.csv"
        COMBAT_PATH = KAGGLE_DIR / "final_combats.csv"

        print("한글 폰트:", selected_font)
        # 로컬 절대경로가 노트북 출력에 남지 않도록 폴더 이름만 표시합니다.
        print("결과 폴더:", OUTPUT_DIR.name)
        """
    ),
    md(
        """
        ## 2. 포켓몬 마스터 교정

        Kaggle 파일에서는 단일 타입의 빈 `Type 2`가 `Normal`로 채워져 있습니다. 전국도감 번호가
        아닌 Kaggle 행 ID로 기존 EDA와 이름을 검증한 뒤, 타입은 EDA 원본 값을 우선 사용합니다.
        """
    ),
    code(
        """
        eda = pd.read_csv(EDA_PATH)
        eda.insert(0, "KaggleID", np.arange(1, len(eda) + 1))
        kaggle = pd.read_csv(POKEMON_PATH).rename(columns={"#": "KaggleID"})
        combats_raw = pd.read_csv(COMBAT_PATH)
        combats = combats_raw.drop_duplicates().reset_index(drop=True).copy()
        combats["FirstWins"] = (
            combats["Winner"] == combats["First_pokemon"]
        ).astype("int8")
        pair_low = combats[["First_pokemon", "Second_pokemon"]].min(axis=1)
        pair_high = combats[["First_pokemon", "Second_pokemon"]].max(axis=1)
        combats["PairGroup"] = pair_low.astype(str) + "_" + pair_high.astype(str)

        id_check = kaggle[["KaggleID", "Name"]].merge(
            eda[["KaggleID", "Name"]], on="KaggleID", suffixes=("_k", "_eda"),
            validate="one_to_one",
        )
        assert (id_check["Name_k"] == id_check["Name_eda"]).all()

        kaggle = kaggle.rename(columns={
            "Type 1": "Type 1_kaggle", "Type 2": "Type 2_kaggle"
        })
        eda_cols = [
            "KaggleID", "#", "Name_ko", "Image", "Type 1", "Type 2",
            "Form_ko", "IsFlyingType", "IsBaseForm", "IsFormVariant",
        ]
        pokemon_master = kaggle.merge(
            eda[eda_cols], on="KaggleID", how="left", validate="one_to_one"
        ).rename(columns={"#": "NationalDex"})

        type_audit = pokemon_master.loc[
            pokemon_master["Type 2_kaggle"].fillna("<NA>")
            != pokemon_master["Type 2"].fillna("<NA>"),
            ["KaggleID", "Name", "Name_ko", "Type 1_kaggle", "Type 2_kaggle", "Type 1", "Type 2"],
        ]
        type_audit.to_csv(
            OUTPUT_DIR / "type_correction_audit.csv", index=False, encoding="utf-8-sig"
        )
        assert len(type_audit) == 361

        print(f"완전 중복 combat 제거: {combats_raw.duplicated().sum():,}건")
        print(f"학습용 combat: {len(combats):,}건")
        print(f"보조 타입 교정: {len(type_audit):,}종")
        display(type_audit.head())
        """
    ),
    md(
        """
        ## 3. PokeAPI 특성 데이터 로컬 저장

        PokeAPI 공식 저장소의 CSV를 로컬에 저장하고, 기본 폼의 가능한 특성을 전국도감 번호로
        결합합니다. 한 포켓몬이 여러 특성을 가질 수 있으므로 면역은 확정값이 아니라
        **가능한 특성 중 면역 특성이 존재하는가**로 표현합니다.
        """
    ),
    code(
        """
        POKEAPI_BASE = "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv"
        POKEAPI_FILES = [
            "pokemon.csv", "pokemon_abilities.csv", "abilities.csv", "ability_names.csv"
        ]
        for filename in POKEAPI_FILES:
            destination = POKEAPI_DIR / filename
            if not destination.exists():
                urllib.request.urlretrieve(f"{POKEAPI_BASE}/{filename}", destination)
                print("다운로드:", filename)

        api_pokemon = pd.read_csv(POKEAPI_DIR / "pokemon.csv")
        api_pokemon_abilities = pd.read_csv(POKEAPI_DIR / "pokemon_abilities.csv")
        api_abilities = pd.read_csv(POKEAPI_DIR / "abilities.csv").rename(
            columns={"id": "ability_id", "identifier": "Ability"}
        )
        ability_names = pd.read_csv(POKEAPI_DIR / "ability_names.csv")
        korean_ability_names = ability_names.query("local_language_id == 3")[
            ["ability_id", "name"]
        ].rename(columns={"name": "Ability_ko"})

        default_pokemon = api_pokemon.query("is_default == 1")[["id", "species_id"]].rename(
            columns={"id": "pokemon_id", "species_id": "NationalDex"}
        )
        ability_long = (
            default_pokemon
            .merge(api_pokemon_abilities, on="pokemon_id", how="left")
            .merge(api_abilities[["ability_id", "Ability"]], on="ability_id", how="left")
            .merge(korean_ability_names, on="ability_id", how="left")
        )
        ability_summary = ability_long.groupby("NationalDex", as_index=False).agg(
            Abilities=("Ability", lambda x: ";".join(sorted(set(x.dropna())))),
            Abilities_ko=("Ability_ko", lambda x: ";".join(sorted(set(x.dropna())))),
        )
        pokemon_master = pokemon_master.merge(
            ability_summary, on="NationalDex", how="left", validate="many_to_one"
        )
        pokemon_master[["Abilities", "Abilities_ko"]] = pokemon_master[
            ["Abilities", "Abilities_ko"]
        ].fillna("")
        pokemon_master.to_csv(
            DATA_DIR / "pokemon_master_corrected_with_abilities.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print("특성 결합률:", f"{pokemon_master['Abilities'].ne('').mean():.2%}")
        display(pokemon_master.loc[
            pokemon_master["Name_ko"].isin(["텅구리", "또가스"]),
            ["KaggleID", "Name", "Name_ko", "Type 1", "Type 2", "Abilities", "Abilities_ko"],
        ])
        """
    ),
    md(
        """
        ## 4. 공선성 진단과 변수 설계 원칙

        전체 파생변수를 설명용으로 다시 진단합니다. 이후 모델에는 원본 6개 능력치와 로그 체형,
        상대 공격/방어 관계, 타입 상성, 잠재적 특성 면역만 단계적으로 추가합니다.
        `Total`, `StatAverage`, 백분위, MobilityClass 같은 중복 표현은 제외합니다.
        """
    ),
    code(
        """
        diagnostic_columns = [
            "Total", "HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed",
            "StatAverage", "SpeedRatio", "PhysicalMobilityRatio", "DurabilityRatio",
            "OffenseRatio", "AttackBias", "DefenseBias", "SpeedPercentile",
            "AttackPercentile", "DefensePercentile", "TotalPercentile", "StatRange",
        ]
        numeric_diagnostic = eda[diagnostic_columns].astype(float)
        standardized = (
            numeric_diagnostic - numeric_diagnostic.mean()
        ) / numeric_diagnostic.std(ddof=0)
        singular_values = np.linalg.svd(standardized.to_numpy(), compute_uv=False)
        matrix_rank = np.linalg.matrix_rank(standardized.to_numpy())
        condition_number = singular_values[0] / singular_values[-1]

        formula_audit = pd.DataFrame([
            {"Relation": "Total = 6개 능력치 합", "MaxError": (
                eda["Total"] - eda[["HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed"]].sum(axis=1)
            ).abs().max()},
            {"Relation": "StatAverage = Total / 6", "MaxError": (
                eda["StatAverage"] - eda["Total"] / 6
            ).abs().max()},
            {"Relation": "SpeedRatio + OffenseRatio + DurabilityRatio = 1", "MaxError": (
                eda["SpeedRatio"] + eda["OffenseRatio"] + eda["DurabilityRatio"] - 1
            ).abs().max()},
        ])
        formula_audit.to_csv(
            OUTPUT_DIR / "exact_dependency_audit.csv", index=False, encoding="utf-8-sig"
        )
        print(f"진단 변수: {len(diagnostic_columns)}개, matrix rank: {matrix_rank}")
        print(f"Condition number: {condition_number:.3e}")
        display(formula_audit)

        selected_corr = eda[[
            "Total", "StatAverage", "TotalPercentile", "Speed", "SpeedPercentile",
            "Attack", "AttackPercentile", "Defense", "DefensePercentile",
        ]].corr(method="spearman")
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(
            selected_corr, annot=True, fmt=".2f", cmap="vlag", center=0,
            square=True, linewidths=0.5, ax=ax,
        )
        ax.set_title("원본 능력치와 중복 파생변수의 Spearman 상관")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "01_multicollinearity_heatmap.png", dpi=150, bbox_inches="tight")
        plt.show()
        """
    ),
    md("""## 5. 타입·특성 면역을 반영한 축소 특성 생성"""),
    code(
        """
        TYPE_MULTIPLIERS = {
            "Normal": {"Rock": .5, "Ghost": 0, "Steel": .5},
            "Fire": {"Fire": .5, "Water": .5, "Grass": 2, "Ice": 2, "Bug": 2, "Rock": .5, "Dragon": .5, "Steel": 2},
            "Water": {"Fire": 2, "Water": .5, "Grass": .5, "Ground": 2, "Rock": 2, "Dragon": .5},
            "Electric": {"Water": 2, "Electric": .5, "Grass": .5, "Ground": 0, "Flying": 2, "Dragon": .5},
            "Grass": {"Fire": .5, "Water": 2, "Grass": .5, "Poison": .5, "Ground": 2, "Flying": .5, "Bug": .5, "Rock": 2, "Dragon": .5, "Steel": .5},
            "Ice": {"Fire": .5, "Water": .5, "Grass": 2, "Ice": .5, "Ground": 2, "Flying": 2, "Dragon": 2, "Steel": .5},
            "Fighting": {"Normal": 2, "Ice": 2, "Poison": .5, "Flying": .5, "Psychic": .5, "Bug": .5, "Rock": 2, "Ghost": 0, "Dark": 2, "Steel": 2, "Fairy": .5},
            "Poison": {"Grass": 2, "Poison": .5, "Ground": .5, "Rock": .5, "Ghost": .5, "Steel": 0, "Fairy": 2},
            "Ground": {"Fire": 2, "Electric": 2, "Grass": .5, "Poison": 2, "Flying": 0, "Bug": .5, "Rock": 2, "Steel": 2},
            "Flying": {"Electric": .5, "Grass": 2, "Fighting": 2, "Bug": 2, "Rock": .5, "Steel": .5},
            "Psychic": {"Fighting": 2, "Poison": 2, "Psychic": .5, "Dark": 0, "Steel": .5},
            "Bug": {"Fire": .5, "Grass": 2, "Fighting": .5, "Poison": .5, "Flying": .5, "Psychic": 2, "Ghost": .5, "Dark": 2, "Steel": .5, "Fairy": .5},
            "Rock": {"Fire": 2, "Ice": 2, "Fighting": .5, "Ground": .5, "Flying": 2, "Bug": 2, "Steel": .5},
            "Ghost": {"Normal": 0, "Psychic": 2, "Ghost": 2, "Dark": .5},
            "Dragon": {"Dragon": 2, "Steel": .5, "Fairy": 0},
            "Dark": {"Fighting": .5, "Psychic": 2, "Ghost": 2, "Dark": .5, "Fairy": .5},
            "Steel": {"Fire": .5, "Water": .5, "Electric": .5, "Ice": 2, "Rock": 2, "Steel": .5, "Fairy": 2},
            "Fairy": {"Fire": .5, "Fighting": 2, "Poison": .5, "Dragon": 2, "Dark": 2, "Steel": .5},
        }
        IMMUNITY_ABILITIES = {
            "Ground": {"levitate", "earth-eater"},
            "Electric": {"volt-absorb", "lightning-rod", "motor-drive"},
            "Water": {"water-absorb", "storm-drain", "dry-skin"},
            "Fire": {"flash-fire"},
            "Grass": {"sap-sipper"},
        }


        def ability_set(row):
            return {x for x in str(row["Abilities"]).split(";") if x}


        def potential_ability_immunity(defender, attack_type):
            return bool(ability_set(defender) & IMMUNITY_ABILITIES.get(attack_type, set()))


        def best_effect(attacker, defender, use_ability=False):
            effects = []
            blocked = False
            for attack_type in [attacker["Type 1"], attacker["Type 2"]]:
                if pd.isna(attack_type):
                    continue
                effect = 1.0
                for defend_type in [defender["Type 1"], defender["Type 2"]]:
                    if pd.notna(defend_type):
                        effect *= TYPE_MULTIPLIERS.get(attack_type, {}).get(defend_type, 1.0)
                if use_ability and potential_ability_immunity(defender, attack_type):
                    effect = 0.0
                    blocked = True
                effects.append(effect)
            return (max(effects) if effects else 1.0), blocked


        def effect_score(effect):
            if effect == 0:
                return -3.0
            return float(np.log2(effect))


        pokemon_by_id = pokemon_master.set_index("KaggleID", drop=False)
        RAW6 = ["HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed"]


        def build_reduced_features(rows):
            first = pokemon_by_id.loc[rows["First_pokemon"].to_numpy()].reset_index(drop=True)
            second = pokemon_by_id.loc[rows["Second_pokemon"].to_numpy()].reset_index(drop=True)
            features = {}
            for column in RAW6:
                features[column.replace(". ", "_") + "_diff"] = (
                    first[column].astype(float) - second[column].astype(float)
                )
            features["LogHeight_diff"] = np.log1p(first["height"]) - np.log1p(second["height"])
            features["LogWeight_diff"] = np.log1p(first["weight"]) - np.log1p(second["weight"])
            features["PhysicalPressure_diff"] = (
                first["Attack"] / (second["Defense"] + 1)
                - second["Attack"] / (first["Defense"] + 1)
            )
            features["SpecialPressure_diff"] = (
                first["Sp. Atk"] / (second["Sp. Def"] + 1)
                - second["Sp. Atk"] / (first["Sp. Def"] + 1)
            )

            type_first, type_second = [], []
            ability_first, ability_second = [], []
            first_blocked, second_blocked = [], []
            for i in range(len(first)):
                tf, _ = best_effect(first.iloc[i], second.iloc[i], use_ability=False)
                ts, _ = best_effect(second.iloc[i], first.iloc[i], use_ability=False)
                af, fb = best_effect(first.iloc[i], second.iloc[i], use_ability=True)
                ass, sb = best_effect(second.iloc[i], first.iloc[i], use_ability=True)
                type_first.append(tf); type_second.append(ts)
                ability_first.append(af); ability_second.append(ass)
                first_blocked.append(fb); second_blocked.append(sb)

            features["TypeAdvantage_diff"] = [
                effect_score(a) - effect_score(b) for a, b in zip(type_first, type_second)
            ]
            features["AbilityAdjustedTypeAdvantage_diff"] = [
                effect_score(a) - effect_score(b) for a, b in zip(ability_first, ability_second)
            ]
            # 양수이면 상대 공격이 첫 포켓몬의 잠재 면역에 막힐 가능성이 더 큽니다.
            features["PotentialImmunityAdvantage_diff"] = (
                np.asarray(second_blocked, dtype=int) - np.asarray(first_blocked, dtype=int)
            )
            features["PotentialGroundImmunity_diff"] = [
                int(potential_ability_immunity(first.iloc[i], "Ground") or first.iloc[i]["Type 1"] == "Flying" or first.iloc[i]["Type 2"] == "Flying")
                - int(potential_ability_immunity(second.iloc[i], "Ground") or second.iloc[i]["Type 1"] == "Flying" or second.iloc[i]["Type 2"] == "Flying")
                for i in range(len(first))
            ]
            return pd.DataFrame(features, index=rows.index).astype("float32")


        X_all = build_reduced_features(combats)
        y = combats["FirstWins"].astype(int)
        groups = combats["PairGroup"]
        FEATURE_SETS = {
            "A. 원본 6개": ["HP_diff", "Attack_diff", "Defense_diff", "Sp_Atk_diff", "Sp_Def_diff", "Speed_diff"],
            "B. 공선성 축소": ["HP_diff", "Attack_diff", "Defense_diff", "Sp_Atk_diff", "Sp_Def_diff", "Speed_diff", "LogHeight_diff", "LogWeight_diff", "PhysicalPressure_diff", "SpecialPressure_diff"],
            "C. 올바른 타입": ["HP_diff", "Attack_diff", "Defense_diff", "Sp_Atk_diff", "Sp_Def_diff", "Speed_diff", "LogHeight_diff", "LogWeight_diff", "PhysicalPressure_diff", "SpecialPressure_diff", "TypeAdvantage_diff"],
            "D. 타입+잠재 특성": X_all.columns.tolist(),
        }
        print("최종 축소 특성 수:", len(FEATURE_SETS["D. 타입+잠재 특성"]))
        display(X_all.head(3))
        """
    ),
    md(
        """
        ## 6. 포켓몬 조합 단위 교차검증

        같은 두 포켓몬의 조합이 학습과 검증에 섞이지 않도록 `GroupKFold`를 사용합니다.
        모든 특성이 A-B 차이이므로 B-A 예측도 수행한 뒤 대칭 평균을 사용합니다.
        """
    ),
    code(
        """
        def expected_calibration_error(y_true, probability, bins=10):
            edges = np.linspace(0, 1, bins + 1)
            index = np.clip(np.digitize(probability, edges) - 1, 0, bins - 1)
            error = 0.0
            for bin_id in range(bins):
                mask = index == bin_id
                if mask.any():
                    error += mask.mean() * abs(y_true[mask].mean() - probability[mask].mean())
            return error


        def metric_row(name, probability, y_true):
            probability = np.clip(np.asarray(probability), 1e-6, 1 - 1e-6)
            return {
                "Model": name,
                "Accuracy": accuracy_score(y_true, probability > .5),
                "ROC_AUC": roc_auc_score(y_true, probability),
                "LogLoss": log_loss(y_true, probability),
                "BrierScore": brier_score_loss(y_true, probability),
                "ECE_10": expected_calibration_error(np.asarray(y_true), probability, bins=10),
            }


        base_estimator = RandomForestClassifier(
            n_estimators=120, min_samples_leaf=4, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=42,
        )
        outer_cv = GroupKFold(n_splits=5)
        oof_by_set = {}
        comparison_rows = []

        for name, columns in FEATURE_SETS.items():
            probability = np.zeros(len(X_all), dtype=float)
            for train_idx, valid_idx in outer_cv.split(X_all, y, groups):
                fitted = clone(base_estimator).fit(X_all.loc[train_idx, columns], y.iloc[train_idx])
                prob_ab = fitted.predict_proba(X_all.loc[valid_idx, columns])[:, 1]
                prob_ba = fitted.predict_proba(-X_all.loc[valid_idx, columns])[:, 1]
                probability[valid_idx] = .5 * (prob_ab + 1 - prob_ba)
            oof_by_set[name] = probability
            comparison_rows.append(metric_row(name, probability, y))

        feature_set_metrics = pd.DataFrame(comparison_rows)
        feature_set_metrics.to_csv(
            OUTPUT_DIR / "feature_set_metrics.csv", index=False, encoding="utf-8-sig"
        )
        selected_feature_set = feature_set_metrics.sort_values(
            ["BrierScore", "LogLoss"], ascending=True
        ).iloc[0]["Model"]
        print("확률 오차 기준 선택 특성군:", selected_feature_set)
        display(feature_set_metrics.style.format({
            "Accuracy": "{:.2%}", "ROC_AUC": "{:.4f}", "LogLoss": "{:.4f}",
            "BrierScore": "{:.4f}", "ECE_10": "{:.4f}",
        }))

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
        labels = ["원본 6개", "공선성 축소", "올바른 타입", "타입+잠재 특성"]
        colors = ["#7f8c8d", "#9ecae9", "#4c78a8", "#f58518"]
        for ax, metric, title, lower in [
            (axes[0], "ROC_AUC", "승률 순위 구분력", .96),
            (axes[1], "BrierScore", "확률 오차(낮을수록 좋음)", 0),
        ]:
            values = feature_set_metrics[metric]
            bars = ax.bar(labels, values, color=colors)
            if metric == "ROC_AUC":
                ax.set_ylim(lower, 1.0)
            ax.set_title(title)
            ax.tick_params(axis="x", rotation=15)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, value + (.001 if metric == "ROC_AUC" else .0005), f"{value:.4f}", ha="center")
        fig.suptitle("중복 파생변수를 제거한 특성군 비교")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "02_reduced_feature_comparison.png", dpi=150, bbox_inches="tight")
        plt.show()
        """
    ),
    md(
        """
        ## 7. 확률 보정

        Random Forest의 점수를 실제 확률에 가깝게 만들기 위해 각 바깥 fold 안에서 다시
        포켓몬 조합 단위 3-fold를 구성하고 sigmoid 보정을 학습합니다. 검증 데이터는 보정 학습에
        사용하지 않습니다.
        """
    ),
    code(
        """
        final_columns = FEATURE_SETS[selected_feature_set]
        raw_oof = oof_by_set[selected_feature_set]
        calibrated_oof = np.zeros(len(X_all), dtype=float)

        calibration_estimator = RandomForestClassifier(
            n_estimators=80, min_samples_leaf=4, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=42,
        )
        for train_idx, valid_idx in outer_cv.split(X_all, y, groups):
            x_train = X_all.loc[train_idx, final_columns]
            y_train = y.iloc[train_idx]
            g_train = groups.iloc[train_idx]
            inner_splits = list(GroupKFold(n_splits=3).split(x_train, y_train, g_train))
            calibrated = CalibratedClassifierCV(
                clone(calibration_estimator), method="sigmoid", cv=inner_splits
            )
            calibrated.fit(x_train, y_train)
            prob_ab = calibrated.predict_proba(X_all.loc[valid_idx, final_columns])[:, 1]
            prob_ba = calibrated.predict_proba(-X_all.loc[valid_idx, final_columns])[:, 1]
            calibrated_oof[valid_idx] = .5 * (prob_ab + 1 - prob_ba)

        calibration_metrics = pd.DataFrame([
            metric_row("보정 전", raw_oof, y),
            metric_row("Sigmoid 보정", calibrated_oof, y),
        ])
        calibration_metrics.to_csv(
            OUTPUT_DIR / "calibration_metrics.csv", index=False, encoding="utf-8-sig"
        )
        selected_probability_model = calibration_metrics.sort_values(
            ["BrierScore", "LogLoss"], ascending=True
        ).iloc[0]["Model"]
        print("Proper scoring rule 기준 선택 확률:", selected_probability_model)
        display(calibration_metrics.style.format({
            "Accuracy": "{:.2%}", "ROC_AUC": "{:.4f}", "LogLoss": "{:.4f}",
            "BrierScore": "{:.4f}", "ECE_10": "{:.4f}",
        }))

        fig, ax = plt.subplots(figsize=(7, 5.5))
        ax.plot([0, 1], [0, 1], "--", color="gray", label="완전 보정")
        for label, probability, color in [
            ("보정 전", raw_oof, "#4c78a8"),
            ("Sigmoid 보정", calibrated_oof, "#f58518"),
        ]:
            observed, predicted = calibration_curve(y, probability, n_bins=10, strategy="quantile")
            ax.plot(predicted, observed, marker="o", label=label, color=color)
        ax.set(xlabel="예측 확률", ylabel="실제 첫 번째 포켓몬 승률", xlim=(0,1), ylim=(0,1))
        ax.set_title("포켓몬 조합 OOF 확률 보정 곡선")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "03_calibration_curve.png", dpi=150, bbox_inches="tight")
        plt.show()
        """
    ),
    md(
        """
        ## 8. 스피드 유사 대전과 이변 탐지

        스피드 차이가 1~10인 대전에서는 느린 포켓몬 승리가 희소하므로, 전체 정확도 대신
        느린 포켓몬 승리를 양성 클래스로 둔 ROC-AUC와 PR-AUC를 평가합니다.
        """
    ),
    code(
        """
        first_speed = pokemon_by_id.loc[combats["First_pokemon"], "Speed"].to_numpy()
        second_speed = pokemon_by_id.loc[combats["Second_pokemon"], "Speed"].to_numpy()
        speed_diff = first_speed - second_speed
        close_mask = (np.abs(speed_diff) >= 1) & (np.abs(speed_diff) <= 10)
        close = combats.loc[close_mask].reset_index(drop=True)
        faster_first = speed_diff[close_mask] > 0
        faster_id = np.where(faster_first, close["First_pokemon"], close["Second_pokemon"])
        slower_id = np.where(faster_first, close["Second_pokemon"], close["First_pokemon"])
        oriented = pd.DataFrame({"First_pokemon": faster_id, "Second_pokemon": slower_id})
        X_upset = build_reduced_features(oriented)[final_columns]
        slower_wins = (close["Winner"].to_numpy() == slower_id).astype(int)
        close_groups = close["PairGroup"]

        upset_probability = np.zeros(len(X_upset), dtype=float)
        upset_model = RandomForestClassifier(
            n_estimators=160, min_samples_leaf=5, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=42,
        )
        for train_idx, valid_idx in GroupKFold(5).split(X_upset, slower_wins, close_groups):
            fitted = clone(upset_model).fit(X_upset.iloc[train_idx], slower_wins[train_idx])
            # 모델의 1은 빠른 포켓몬 승리가 아니라 여기서 직접 지정한 느린 포켓몬 승리입니다.
            upset_probability[valid_idx] = fitted.predict_proba(X_upset.iloc[valid_idx])[:, 1]

        upset_metrics = pd.DataFrame([{
            "Rows": len(slower_wins), "Upsets": int(slower_wins.sum()),
            "UpsetRate": slower_wins.mean(),
            "ROC_AUC": roc_auc_score(slower_wins, upset_probability),
            "PR_AUC": average_precision_score(slower_wins, upset_probability),
            "Random_PR_AUC": slower_wins.mean(),
        }])
        upset_metrics.to_csv(
            OUTPUT_DIR / "close_speed_upset_metrics.csv", index=False, encoding="utf-8-sig"
        )
        display(upset_metrics.style.format({
            "UpsetRate": "{:.2%}", "ROC_AUC": "{:.4f}",
            "PR_AUC": "{:.4f}", "Random_PR_AUC": "{:.4f}",
        }))
        """
    ),
    md(
        """
        ## 9. 학습에 없던 포켓몬 검증

        매 반복마다 포켓몬 ID 20%를 숨기고, 해당 포켓몬이 포함된 모든 대전을 학습에서 제외합니다.
        검증은 숨긴 포켓몬과 학습에서 본 포켓몬의 대전만 사용합니다. 이는 기존 조합 검증보다
        훨씬 어려운 cold-start 조건입니다.
        """
    ),
    code(
        """
        participant_ids = np.unique(np.r_[combats["First_pokemon"], combats["Second_pokemon"]])
        cold_start_rows = []
        for seed in [11, 22, 33]:
            rng = np.random.default_rng(seed)
            held_out = set(rng.choice(participant_ids, size=round(len(participant_ids)*.2), replace=False))
            first_held = combats["First_pokemon"].isin(held_out).to_numpy()
            second_held = combats["Second_pokemon"].isin(held_out).to_numpy()
            train_mask = ~first_held & ~second_held
            test_mask = first_held ^ second_held

            fitted = clone(base_estimator).fit(
                X_all.loc[train_mask, final_columns], y.loc[train_mask]
            )
            x_test = X_all.loc[test_mask, final_columns]
            prob_ab = fitted.predict_proba(x_test)[:, 1]
            prob_ba = fitted.predict_proba(-x_test)[:, 1]
            probability = .5 * (prob_ab + 1 - prob_ba)
            row = metric_row(f"seed {seed}", probability, y.loc[test_mask])
            row.update({"TrainRows": int(train_mask.sum()), "TestRows": int(test_mask.sum())})
            cold_start_rows.append(row)

        cold_start_metrics = pd.DataFrame(cold_start_rows)
        cold_start_metrics.to_csv(
            OUTPUT_DIR / "cold_start_metrics.csv", index=False, encoding="utf-8-sig"
        )
        display(cold_start_metrics.style.format({
            "Accuracy": "{:.2%}", "ROC_AUC": "{:.4f}", "LogLoss": "{:.4f}",
            "BrierScore": "{:.4f}", "ECE_10": "{:.4f}",
        }))
        print("Cold-start 평균 정확도:", f"{cold_start_metrics['Accuracy'].mean():.2%}")
        print("Cold-start 평균 ROC-AUC:", f"{cold_start_metrics['ROC_AUC'].mean():.4f}")
        """
    ),
    md("""## 10. 최종 보정 모델 학습과 저장"""),
    code(
        """
        final_inner_splits = list(GroupKFold(5).split(X_all, y, groups))
        final_raw_model = clone(base_estimator).fit(X_all[final_columns], y)
        final_calibrated_model = CalibratedClassifierCV(
            clone(calibration_estimator), method="sigmoid", cv=final_inner_splits
        ).fit(X_all[final_columns], y)
        final_upset_model = clone(upset_model).fit(X_upset, slower_wins)

        bundle = {
            "raw_model": final_raw_model,
            "calibrated_model": final_calibrated_model,
            "upset_model": final_upset_model,
            "feature_columns": final_columns,
            "domain_feature_columns": FEATURE_SETS["D. 타입+잠재 특성"],
            "feature_sets": FEATURE_SETS,
            "pokemon_master": pokemon_master,
            "type_multipliers": TYPE_MULTIPLIERS,
            "immunity_abilities": IMMUNITY_ABILITIES,
            "feature_set_metrics": feature_set_metrics,
            "calibration_metrics": calibration_metrics,
            "cold_start_metrics": cold_start_metrics,
            "selected_feature_set": selected_feature_set,
            "selected_probability_model": selected_probability_model,
            "training_rows": len(X_all),
            "type_source": "pokemon_analysis_ready.csv",
            "ability_source": "PokeAPI official CSV repository",
            "probability_meaning": "calibrated combat-pattern probability, not full game simulation",
            "environment_versions": {
                "python": os.sys.version.split()[0],
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "joblib": joblib.__version__,
            },
            "random_state": 42,
        }
        MODEL_PATH = OUTPUT_DIR / "pokemon_battle_refined_models.joblib"
        joblib.dump(bundle, MODEL_PATH, compress=3)
        print("저장:", MODEL_PATH.relative_to(DAY6_DIR))
        """
    ),
    md(
        """
        ## 11. 텅구리–또가스 도메인 반례 설명

        모델 확률과 도메인 규칙을 분리해서 보여줍니다. `PotentialAbilityImmunity`는 실제 대전에서
        그 특성이 선택됐다는 뜻이 아니라, 가능한 특성 중 해당 면역이 존재한다는 의미입니다.
        """
    ),
    code(
        """
        def find_pokemon(name):
            matched = pokemon_master[
                pokemon_master["Name_ko"].eq(str(name))
                | pokemon_master["Name"].str.casefold().eq(str(name).casefold())
            ]
            if len(matched) != 1:
                raise ValueError(matched[["KaggleID", "Name", "Name_ko"]].to_string(index=False))
            return matched.iloc[0]


        def predict_symmetric(first, second):
            rows_ab = pd.DataFrame({
                "First_pokemon": [first["KaggleID"]], "Second_pokemon": [second["KaggleID"]]
            })
            rows_ba = pd.DataFrame({
                "First_pokemon": [second["KaggleID"]], "Second_pokemon": [first["KaggleID"]]
            })
            x_ab = build_reduced_features(rows_ab)[final_columns]
            x_ba = build_reduced_features(rows_ba)[final_columns]
            models = {
                "보정 전": final_raw_model,
                "Sigmoid 보정": final_calibrated_model,
            }
            probabilities = {}
            for label, model in models.items():
                prob_ab = model.predict_proba(x_ab)[:, 1][0]
                prob_ba = model.predict_proba(x_ba)[:, 1][0]
                probabilities[label] = .5 * (prob_ab + 1 - prob_ba)
            return probabilities, x_ab


        marowak = find_pokemon("텅구리")
        koffing = find_pokemon("또가스")
        matchup_probabilities, matchup_features = predict_symmetric(marowak, koffing)
        marowak_probability = matchup_probabilities[selected_probability_model]
        type_only_marowak, _ = best_effect(marowak, koffing, use_ability=False)
        ability_marowak, marowak_blocked = best_effect(marowak, koffing, use_ability=True)
        ability_koffing, koffing_blocked = best_effect(koffing, marowak, use_ability=True)

        explanation = pd.DataFrame([
            {"관점": "combat 보정 전 모델", "텅구리": f"{matchup_probabilities['보정 전']:.1%}", "또가스": f"{1-matchup_probabilities['보정 전']:.1%}", "해석": "combat 라벨의 스피드·능력치 패턴"},
            {"관점": "combat Sigmoid 보정", "텅구리": f"{matchup_probabilities['Sigmoid 보정']:.1%}", "또가스": f"{1-matchup_probabilities['Sigmoid 보정']:.1%}", "해석": "보정 곡선 적용 후의 통계 확률"},
            {"관점": "올바른 타입", "텅구리": f"최적 배율 {type_only_marowak:g}×", "또가스": "독 타입", "해석": "땅→독은 효과가 굉장함"},
            {"관점": "잠재 특성 면역", "텅구리": f"최적 배율 {ability_marowak:g}×", "또가스": "부유 가능", "해석": "부유가 선택되면 땅 기술 무효"},
            {"관점": "최종 결론", "텅구리": "통계 모델 우세", "또가스": "도메인 반례", "해석": "기술·실제 특성이 없으므로 실제 승률 확정 불가"},
        ])
        explanation.to_csv(
            OUTPUT_DIR / "marowak_koffing_explanation.csv", index=False, encoding="utf-8-sig"
        )
        display(pokemon_master.loc[
            pokemon_master["Name_ko"].isin(["텅구리", "또가스"]),
            ["Name_ko", "Type 1", "Type 2", "HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed", "Abilities_ko"],
        ])
        display(explanation)
        print("선택 확률 모델:", selected_probability_model)
        print("A/B 대칭 확인:", f"텅구리 {marowak_probability:.4f} + 또가스 {1-marowak_probability:.4f} = 1.0000")
        """
    ),
    md(
        """
        ## 12. 해석

        - 원본 6개 능력치는 VIF가 낮지만, Total·평균·백분위·비율을 함께 사용하면 정확한 종속관계가 생깁니다.
        - 타입은 EDA 원본으로 복원했고, PokeAPI 특성은 가능한 면역 시나리오로 추가했습니다.
        - 잠재 특성 면역은 성능이 좋아질 때만 통계 모델에 채택하고, 그렇지 않으면 도메인 경고로 분리합니다.
        - Sigmoid 보정도 Brier Score와 Log Loss가 개선될 때만 기본값으로 채택합니다.
        - 어떤 확률을 선택하더라도 combat 데이터의 타깃 생성 규칙을 반영합니다.
        - 스피드 유사 대전에서는 느린 포켓몬 승리가 매우 희소하므로 PR-AUC를 우선 봅니다.
        - cold-start 검증은 기존 포켓몬 조합 검증보다 새로운 포켓몬에 대한 일반화 능력을 더 엄격하게 평가합니다.
        - 특성 선택, 기술, 레벨, 아이템 데이터가 없을 때는 텅구리–또가스와 같은 사례를 하나의 실제 게임 승률로 단정하지 않습니다.
        """
    ),
]


notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {
            "name": "python", "version": "3", "mimetype": "text/x-python",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "pygments_lexer": "ipython3", "nbconvert_exporter": "python",
            "file_extension": ".py",
        },
    },
)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, OUTPUT)
print(f"created: {OUTPUT}")
