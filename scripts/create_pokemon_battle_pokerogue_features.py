"""Build the executable PokeRogue-informed feature improvement notebook.

pokerogue 교차 분석 레포트(docs/pokerogue_knowledge_map.html)의 활용 제안
①매치업 스코어 ②log(Atk/Def) 비율 ③특성 배율 확장 ④starterCost·전설 3분류
⑤세대 보정 검증을 기존 파이프라인 규약(쌍 그룹 GroupKFold + 대칭 OOF)으로 실험한다.
"""

from pathlib import Path
import textwrap

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "pokemon_battle_pokerogue_features.ipynb"


def md(source: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(source).strip())


def code(source: str):
    return nbf.v4.new_code_cell(textwrap.dedent(source).strip())


cells = [
    md(
        """
        # PokeRogue 지식 기반 피처 보완 실험

        [PokeRogue 교차 분석 레포트](docs/pokerogue_knowledge_map.html)에서 도출한
        게임 규칙 지식을 기존 승부 예측 파이프라인에 피처로 이식하고, 효과를 검증합니다.

        | 제안 | 근거 |
        |---|---|
        | ① 매치업 스코어 (공/수 분리, 방어는 역수) | PokeRogue AI `getMatchupScore()` |
        | ② log(Atk/Def) 비율 피처 | 데미지식이 `Atk/Def` 비율에 선형 |
        | ③ 특성 타입 배율 확장 (무효→반감·증폭 포함) | `init-abilities.ts` 32매핑 |
        | ④ starterCost 티어 + 전설 3분류 | `balance/species`, 인간 평가 실전 강도 |
        | ⑤ 세대 보정 검증 (26종 종족값) | 우리 CSV는 6세대, 현행은 7·9세대 변경 반영 |

        평가 규약은 기존 노트북과 동일합니다:
        **포켓몬 쌍 그룹 5-fold GroupKFold + A/B·B/A 대칭 평균 OOF 확률**.
        기준선은 앱 모델과 같은 11개 피처(`pokemon_battle_app.domain.FEATURE_COLUMNS`)입니다.

        > 결과 파일은 모두 `battle_pokerogue_outputs/`에 저장됩니다.
        """
    ),
    md("""## 1. 환경 설정"""),
    code(
        """
        from pathlib import Path
        import math
        import re
        import unicodedata
        import warnings

        import joblib
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        import numpy as np
        import pandas as pd
        import seaborn as sns
        from IPython.display import display
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import (
            accuracy_score,
            brier_score_loss,
            log_loss,
            roc_auc_score,
        )
        from sklearn.model_selection import GroupKFold

        from pokemon_battle_app.domain import FEATURE_COLUMNS, TYPE_MULTIPLIERS
        from pokemon_battle_app.train_model import build_features

        warnings.filterwarnings("ignore", category=FutureWarning)
        pd.set_option("display.max_columns", 100)
        sns.set_theme(style="whitegrid", context="notebook")

        # 운영체제별 한글 폰트를 자동 선택합니다.
        available_fonts = {font.name for font in font_manager.fontManager.ttflist}
        korean_font_candidates = [
            "Apple SD Gothic Neo", "AppleGothic", "Nanum Gothic",
            "Malgun Gothic", "Arial Unicode MS",
        ]
        for font_name in korean_font_candidates:
            if font_name in available_fonts:
                plt.rcParams["font.family"] = font_name
                break
        plt.rcParams["axes.unicode_minus"] = False

        ROOT_DIR = Path.cwd()
        DATA_DIR = ROOT_DIR / "data"
        DERIVED_DIR = DATA_DIR / "pokerogue_derived"
        OUTPUT_DIR = ROOT_DIR / "battle_pokerogue_outputs"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        RANDOM_STATE = 42
        # 기존 노트북들과 같은 색 규약: 기준 파랑, 강조 주황, 보조 회색
        COLOR_BASE, COLOR_EMPHASIS, COLOR_RULE = "#4c78a8", "#f58518", "#7f8c8d"
        # 로컬 절대경로가 노트북 출력에 남지 않도록 폴더 이름만 표시합니다.
        print("출력 폴더:", OUTPUT_DIR.name)
        """
    ),
    md(
        """
        ## 2. 데이터 로드와 pokerogue 파생 데이터 조인

        마스터(697종, 특성 포함)에 `data/pokerogue_derived/`의
        starterCost·전설 3분류를 이름 정규화로 조인합니다.
        """
    ),
    code(
        """
        master = pd.read_csv(DATA_DIR / "pokemon_master_corrected_with_abilities.csv")
        combats = (
            pd.read_csv(DATA_DIR / "kaggle_pokedex_pokemon_data" / "final_combats.csv")
            .drop_duplicates()
            .reset_index(drop=True)
        )
        y = (combats["Winner"] == combats["First_pokemon"]).astype("int8")
        pair_low = combats[["First_pokemon", "Second_pokemon"]].min(axis=1)
        pair_high = combats[["First_pokemon", "Second_pokemon"]].max(axis=1)
        groups = pair_low.astype(str) + "_" + pair_high.astype(str)


        def normalize_name(name: str) -> str:
            text = str(name).replace("♀", "F").replace("♂", "M")
            text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
            return re.sub(r"[^A-Za-z0-9]", "", text).upper()


        rogue_flags = pd.read_csv(DERIVED_DIR / "species_flags_and_costs.csv")
        rogue_flags["join_key"] = rogue_flags["species_key"].str.replace("_", "", regex=False)
        master["join_key"] = master["Name"].map(normalize_name)
        master = master.merge(
            rogue_flags[["join_key", "sub_legendary", "legendary", "mythical", "starter_cost"]],
            on="join_key", how="left",
        )
        assert master["starter_cost"].notna().all(), "starterCost 조인 누락"
        assert master[["sub_legendary", "legendary", "mythical"]].notna().all().all()

        ability_modifiers = pd.read_csv(DERIVED_DIR / "ability_type_modifiers.csv")
        ABILITY_TYPE_MODIFIERS: dict[str, dict[str, float]] = {}
        for row in ability_modifiers.itertuples(index=False):
            ABILITY_TYPE_MODIFIERS.setdefault(row.ability_identifier, {})[row.attack_type] = float(row.multiplier)

        print(f"combat {len(combats):,}건 · 마스터 {len(master)}종 · 특성 배율 {len(ability_modifiers)}행")
        display(master[["Name", "Name_ko", "starter_cost", "sub_legendary", "legendary", "mythical"]].head(3))
        """
    ),
    md(
        """
        ## 3. 기준선 — 앱과 동일한 11개 피처

        `pokemon_battle_app.train_model.build_features`를 그대로 재사용해
        기준 피처를 만들고, 평가 함수(대칭 OOF)를 정의합니다.
        """
    ),
    code(
        """
        pokemon_by_id = master.set_index("KaggleID", drop=False)
        first = pokemon_by_id.loc[combats["First_pokemon"].to_numpy()].reset_index(drop=True)
        second = pokemon_by_id.loc[combats["Second_pokemon"].to_numpy()].reset_index(drop=True)

        X_baseline = build_features(master, combats)
        assert list(X_baseline.columns) == list(FEATURE_COLUMNS)


        def make_estimator():
            return RandomForestClassifier(
                n_estimators=120,
                min_samples_leaf=4,
                max_features="sqrt",
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )


        def symmetric_oof_probability(x: pd.DataFrame) -> np.ndarray:
            \"\"\"쌍 그룹 5-fold + 대칭 평균 OOF. 모든 피처가 A−B 반대칭이므로 -x가 순서 뒤집기다.\"\"\"
            probability = np.zeros(len(x), dtype=float)
            for train_idx, valid_idx in GroupKFold(5).split(x, y, groups):
                fitted = make_estimator().fit(x.iloc[train_idx], y.iloc[train_idx])
                prob_ab = fitted.predict_proba(x.iloc[valid_idx])[:, 1]
                prob_ba = fitted.predict_proba(-x.iloc[valid_idx])[:, 1]
                probability[valid_idx] = 0.5 * (prob_ab + 1.0 - prob_ba)
            return probability


        def metric_row(set_name: str, probability: np.ndarray, n_features: int) -> dict:
            clipped = np.clip(probability, 1e-6, 1 - 1e-6)
            return {
                "FeatureSet": set_name,
                "n_features": n_features,
                "Accuracy": accuracy_score(y, clipped > 0.5),
                "ROC_AUC": roc_auc_score(y, clipped),
                "LogLoss": log_loss(y, clipped),
                "BrierScore": brier_score_loss(y, clipped),
            }
        """
    ),
    md(
        """
        ## 4. 신규 피처 ① — 매치업 스코어 (PokeRogue AI 재구현)

        `enemy-ai.md`의 공식을 종족 단위로 재구현합니다 (코드 복사 아님, 규칙 재구현).

        - `atkScore(A,B)` = A의 각 타입이 B의 방어 타입 조합에 주는 상성 배율의 곱,
          A가 더 빠르면 ×1.25
        - `defScore(A,B)` = B의 타입이 A에게 주는 배율의 역수 (분모 타입별 하한 0.25, 전체 상한 4)
        - 양쪽 풀 HP 가정이므로 `hpDiffRatio = 1`

        모든 피처는 A↔B 교환 시 부호가 뒤집히는 **반대칭**으로 구성해
        대칭 OOF 평가(`-x` 트릭)와 정합하게 유지합니다.
        """
    ),
    code(
        """
        def type_effectiveness(attack_type, defender_row) -> float:
            multiplier = 1.0
            for defend_type in (defender_row["Type 1"], defender_row["Type 2"]):
                if pd.notna(defend_type):
                    multiplier *= TYPE_MULTIPLIERS.get(str(attack_type), {}).get(str(defend_type), 1.0)
            return multiplier


        def matchup_components(attacker_row, defender_row) -> tuple[float, float]:
            atk_score = 1.0
            for attack_type in (attacker_row["Type 1"], attacker_row["Type 2"]):
                if pd.notna(attack_type):
                    atk_score *= type_effectiveness(attack_type, defender_row)
            if attacker_row["Speed"] >= defender_row["Speed"]:
                atk_score *= 1.25

            def_denominator = 1.0
            for attack_type in (defender_row["Type 1"], defender_row["Type 2"]):
                if pd.notna(attack_type):
                    def_denominator *= max(type_effectiveness(attack_type, attacker_row), 0.25)
            def_score = min(4.0, 1.0 / def_denominator)
            return atk_score, def_score


        matchup_atk_ab = np.zeros(len(combats)); matchup_def_ab = np.zeros(len(combats))
        matchup_atk_ba = np.zeros(len(combats)); matchup_def_ba = np.zeros(len(combats))
        for index in range(len(combats)):
            a_row, b_row = first.iloc[index], second.iloc[index]
            matchup_atk_ab[index], matchup_def_ab[index] = matchup_components(a_row, b_row)
            matchup_atk_ba[index], matchup_def_ba[index] = matchup_components(b_row, a_row)

        matchup_features = pd.DataFrame({
            "MatchupAtk_diff": matchup_atk_ab - matchup_atk_ba,
            "MatchupDef_diff": matchup_def_ab - matchup_def_ba,
            "MatchupScore_diff": (matchup_atk_ab + matchup_def_ab) - (matchup_atk_ba + matchup_def_ba),
        }, dtype="float32")

        # 해석 가능성 확인용 예시 저장
        example_index = np.argsort(-np.abs(matchup_features["MatchupScore_diff"].to_numpy()))[:12]
        matchup_examples = pd.DataFrame({
            "First": first.loc[example_index, "Name_ko"].to_numpy(),
            "Second": second.loc[example_index, "Name_ko"].to_numpy(),
            "MU_atk_AB": matchup_atk_ab[example_index].round(3),
            "MU_def_AB": matchup_def_ab[example_index].round(3),
            "MU_atk_BA": matchup_atk_ba[example_index].round(3),
            "MU_def_BA": matchup_def_ba[example_index].round(3),
            "MatchupScore_diff": matchup_features["MatchupScore_diff"].to_numpy()[example_index].round(3),
            "FirstWins": y.to_numpy()[example_index],
        })
        matchup_examples.to_csv(OUTPUT_DIR / "matchup_examples.csv", index=False, encoding="utf-8-sig")
        display(matchup_examples.head(8))
        """
    ),
    md(
        """
        ## 5. 신규 피처 ② — log(Atk/Def) 비율

        데미지식 `(2L/5+2)·P·Atk/Def/50+2`가 **비율에 선형**이라는 사실을 직접 인코딩합니다.
        기존 `PhysicalPressure_diff`(비율의 차)와 달리 로그 척도라 크기 효과가 분리됩니다.
        """
    ),
    code(
        """
        eps = 1e-6
        log_physical_ab = np.log((first["Attack"].to_numpy(float) + eps) / (second["Defense"].to_numpy(float) + eps))
        log_physical_ba = np.log((second["Attack"].to_numpy(float) + eps) / (first["Defense"].to_numpy(float) + eps))
        log_special_ab = np.log((first["Sp. Atk"].to_numpy(float) + eps) / (second["Sp. Def"].to_numpy(float) + eps))
        log_special_ba = np.log((second["Sp. Atk"].to_numpy(float) + eps) / (first["Sp. Def"].to_numpy(float) + eps))

        ratio_features = pd.DataFrame({
            "LogPhysicalRatio_diff": log_physical_ab - log_physical_ba,
            "LogSpecialRatio_diff": log_special_ab - log_special_ba,
            "LogBestRatio_diff": np.maximum(log_physical_ab, log_special_ab)
                                 - np.maximum(log_physical_ba, log_special_ba),
        }, dtype="float32")
        display(ratio_features.describe().loc[["mean", "std", "min", "max"]])
        """
    ),
    md(
        """
        ## 6. 신규 피처 ③ — 특성 타입 배율 (무효 → 반감·증폭 확장)

        기존 앱은 완전 무효 특성만 참고 정보로 썼습니다. 여기서는
        `ability_type_modifiers.csv`(무효 0 · 반감 0.5 · 증폭 1.25)를 방어측에 적용한
        **특성 보정 최적 상성**을 피처로 만듭니다. 복수 특성은 가장 방어적인 값을 씁니다.
        """
    ),
    code(
        """
        def ability_sets(row) -> list[str]:
            raw = row.get("Abilities")
            if pd.isna(raw):
                return []
            return [token.strip() for token in str(raw).split(";") if token.strip()]


        def ability_adjusted_best_effect(attacker_row, defender_row) -> float:
            defender_abilities = ability_sets(defender_row)
            effects = []
            for attack_type in (attacker_row["Type 1"], attacker_row["Type 2"]):
                if pd.isna(attack_type):
                    continue
                effect = type_effectiveness(attack_type, defender_row)
                modifier = min(
                    (ABILITY_TYPE_MODIFIERS.get(ability, {}).get(str(attack_type), 1.0)
                     for ability in defender_abilities),
                    default=1.0,
                )
                effects.append(effect * modifier)
            return max(effects) if effects else 1.0


        def effect_score(effect: float) -> float:
            return -3.0 if effect == 0 else float(math.log2(effect))


        ability_adj_ab = np.zeros(len(combats)); ability_adj_ba = np.zeros(len(combats))
        for index in range(len(combats)):
            a_row, b_row = first.iloc[index], second.iloc[index]
            ability_adj_ab[index] = effect_score(ability_adjusted_best_effect(a_row, b_row))
            ability_adj_ba[index] = effect_score(ability_adjusted_best_effect(b_row, a_row))

        ability_features = pd.DataFrame({
            "AbilityAdjTypeAdvantage_diff": ability_adj_ab - ability_adj_ba,
        }, dtype="float32")

        changed = (ability_features["AbilityAdjTypeAdvantage_diff"]
                   - X_baseline["TypeAdvantage_diff"]).abs() > 1e-6
        print(f"특성 배율로 값이 달라진 매치업: {int(changed.sum()):,}건 ({changed.mean():.1%})")
        """
    ),
    md(
        """
        ## 7. 신규 피처 ④ — starterCost 티어 + 전설 3분류

        종족값과 독립적인 **인간 평가 실전 강도**(1–10)와,
        단일 bool보다 정밀한 준전설/전설/환상 구분입니다.
        """
    ),
    code(
        """
        tier_features = pd.DataFrame({
            "StarterCost_diff": first["starter_cost"].to_numpy(float) - second["starter_cost"].to_numpy(float),
            "SubLegendary_diff": first["sub_legendary"].to_numpy(float) - second["sub_legendary"].to_numpy(float),
            "Legendary3_diff": first["legendary"].to_numpy(float) - second["legendary"].to_numpy(float),
            "Mythical_diff": first["mythical"].to_numpy(float) - second["mythical"].to_numpy(float),
        }, dtype="float32")
        display(tier_features.describe().loc[["mean", "std", "min", "max"]])
        """
    ),
    md(
        """
        ## 8. A/B 비교 — 피처 세트별 성능

        기준 11개에 제안 피처를 하나씩 얹고, 마지막으로 전체를 결합합니다.
        모든 세트는 동일한 모델·폴드·대칭 규약으로 평가합니다.
        """
    ),
    code(
        """
        feature_sets = {
            "A. 기준 11피처": X_baseline,
            "B. +매치업 스코어": pd.concat([X_baseline, matchup_features], axis=1),
            "C. +로그 비율": pd.concat([X_baseline, ratio_features], axis=1),
            "D. +특성 배율": pd.concat([X_baseline, ability_features], axis=1),
            "E. +티어·전설3분류": pd.concat([X_baseline, tier_features], axis=1),
            "F. 전체 결합": pd.concat(
                [X_baseline, matchup_features, ratio_features, ability_features, tier_features], axis=1
            ),
        }

        metric_rows = []
        oof_by_set = {}
        for set_name, x_set in feature_sets.items():
            assert not x_set.isna().any().any(), f"{set_name}에 결측값"
            oof = symmetric_oof_probability(x_set)
            oof_by_set[set_name] = oof
            metric_rows.append(metric_row(set_name, oof, x_set.shape[1]))
            print(f"{set_name:18s} 완료 — Acc {metric_rows[-1]['Accuracy']:.4f}")

        feature_set_metrics = pd.DataFrame(metric_rows)
        feature_set_metrics.to_csv(
            OUTPUT_DIR / "feature_set_metrics.csv", index=False, encoding="utf-8-sig"
        )
        display(feature_set_metrics.style.format({
            "Accuracy": "{:.2%}", "ROC_AUC": "{:.4f}",
            "LogLoss": "{:.4f}", "BrierScore": "{:.4f}",
        }))
        """
    ),
    code(
        """
        plot_data = feature_set_metrics.copy()
        baseline_accuracy = plot_data.loc[plot_data["FeatureSet"].str.startswith("A."), "Accuracy"].iloc[0]
        best_index = plot_data["Accuracy"].idxmax()
        bar_colors = [
            COLOR_EMPHASIS if index == best_index else COLOR_BASE
            for index in plot_data.index
        ]

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(plot_data["FeatureSet"], plot_data["Accuracy"], color=bar_colors, width=0.62)
        ax.axhline(baseline_accuracy, color=COLOR_RULE, linestyle="--", linewidth=1,
                   label=f"기준선 {baseline_accuracy:.2%}")
        low = plot_data["Accuracy"].min()
        ax.set_ylim(low - 0.01, plot_data["Accuracy"].max() + 0.01)
        ax.set_ylabel("GroupKFold 대칭 OOF Accuracy")
        ax.set_title("PokeRogue 지식 피처 추가 효과 (쌍 그룹 5-fold, 대칭 확률)")
        ax.tick_params(axis="x", rotation=12)
        for bar, value in zip(bars, plot_data["Accuracy"]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.0012,
                    f"{value:.2%}", ha="center", va="bottom", fontsize=10)
        ax.legend(loc="lower right")
        ax.grid(axis="x", visible=False)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "01_feature_set_comparison.png", dpi=150, bbox_inches="tight")
        plt.show()
        """
    ),
    md(
        """
        ## 9. 전체 결합 모델의 피처 중요도

        전체 데이터로 학습한 모델에서 신규 피처가 어디에 자리 잡는지 확인합니다.
        """
    ),
    code(
        """
        X_full = feature_sets["F. 전체 결합"]
        full_model = make_estimator().fit(X_full, y)
        importance = (
            pd.DataFrame({
                "Feature": X_full.columns,
                "Importance": full_model.feature_importances_,
            })
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
        importance["IsNew"] = ~importance["Feature"].isin(FEATURE_COLUMNS)
        importance.to_csv(OUTPUT_DIR / "feature_importance_full.csv", index=False, encoding="utf-8-sig")

        top = importance.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(
            top["Feature"], top["Importance"],
            color=[COLOR_EMPHASIS if is_new else COLOR_BASE for is_new in top["IsNew"]],
            height=0.62,
        )
        ax.set_title("전체 결합 모델 피처 중요도 상위 15 (주황 = PokeRogue 신규 피처)")
        ax.set_xlabel("Random Forest Importance")
        for position, (value, _feature) in enumerate(zip(top["Importance"], top["Feature"])):
            ax.text(value + 0.001, position, f"{value:.3f}", va="center", fontsize=9)
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "02_full_model_importance.png", dpi=150, bbox_inches="tight")
        plt.show()
        display(importance.head(15))
        """
    ),
    md(
        """
        ## 10. 세대 보정 검증 — combat 라벨은 몇 세대 종족값인가

        레포트 §5의 26종 35항목(7세대 상향 + 크레세리아 9세대 하향)을 적용한
        **현행 종족값 마스터**로 기준 피처를 다시 만들어 비교합니다.

        가설: combat 라벨이 6세대 값으로 생성되었다면, 현행 값으로 바꾸는 것은
        라벨과 어긋난 정보가 되어 성능이 **떨어지거나 제자리**여야 합니다.
        """
    ),
    code(
        """
        stat_changes = pd.read_csv(DERIVED_DIR / "base_stat_changes_gen7plus.csv")
        master_current = master.copy()
        applied = 0
        for row in stat_changes.itertuples(index=False):
            mask = master_current["Name"] == row.name
            if mask.any():
                previous = master_current.loc[mask, row.stat].iloc[0]
                assert previous == row.gen6_value, (
                    f"{row.name} {row.stat}: 마스터 값 {previous} ≠ 기대 {row.gen6_value}"
                )
                master_current.loc[mask, row.stat] = row.current_value
                applied += mask.sum()
        print(f"세대 보정 적용: {applied}건 (기대 {len(stat_changes)}건)")

        X_current_gen = build_features(master_current, combats)
        oof_current = symmetric_oof_probability(X_current_gen)
        gen_metrics = pd.DataFrame([
            metric_row("6세대 종족값 (원본)", oof_by_set["A. 기준 11피처"], X_baseline.shape[1]),
            metric_row("현행 종족값 (26종 보정)", oof_current, X_current_gen.shape[1]),
        ])
        gen_metrics.to_csv(OUTPUT_DIR / "gen_stat_correction_metrics.csv", index=False, encoding="utf-8-sig")
        display(gen_metrics.style.format({
            "Accuracy": "{:.2%}", "ROC_AUC": "{:.4f}",
            "LogLoss": "{:.4f}", "BrierScore": "{:.4f}",
        }))
        """
    ),
    md(
        """
        ## 11. 최종 모델 저장

        전체 결합 세트로 학습한 모델을 별도 번들로 저장합니다.
        (앱 모델 `battle_refinement_outputs/pokemon_battle_app_model.joblib`은 건드리지 않습니다.)
        """
    ),
    code(
        """
        import sklearn
        import sys

        best_set_name = feature_set_metrics.loc[feature_set_metrics["Accuracy"].idxmax(), "FeatureSet"]
        bundle = {
            "model": full_model,
            "feature_columns": list(X_full.columns),
            "baseline_feature_columns": list(FEATURE_COLUMNS),
            "type_multipliers": TYPE_MULTIPLIERS,
            "ability_type_modifiers": ABILITY_TYPE_MODIFIERS,
            "knowledge_source": "pagefaultgames/pokerogue (beta, 2026-08-13) — 규칙 재구현, 코드 미복사",
            "report": "docs/pokerogue_knowledge_map.html",
            "evaluation": "pair-group GroupKFold(5) + symmetric OOF",
            "feature_set_metrics": feature_set_metrics.to_dict("records"),
            "best_feature_set": best_set_name,
            "training_rows": len(X_full),
            "random_state": RANDOM_STATE,
            "environment_versions": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
            },
        }
        model_path = OUTPUT_DIR / "pokemon_battle_pokerogue_model.joblib"
        joblib.dump(bundle, model_path, compress=3)
        print("저장:", model_path.relative_to(ROOT_DIR))
        print("최고 세트:", best_set_name)
        """
    ),
    md(
        """
        ## 12. 결론

        위 셀들의 실행 결과가 이 노트북의 결론입니다. 요약하면:

        - **A/B 비교표**(`feature_set_metrics.csv`)가 각 PokeRogue 지식 피처의
          기여도를 같은 평가 규약에서 보여줍니다.
        - **피처 중요도**(`feature_importance_full.csv`)에서 신규 피처의 상대적 위치를
          확인할 수 있습니다.
        - **세대 보정 실험**(`gen_stat_correction_metrics.csv`)은 combat 라벨이
          어느 세대 종족값과 정합한지에 대한 증거입니다.

        한계: combat 데이터에는 기술·아이템·레벨 기록이 없으므로, 여기서의 피처는
        모두 종족 단위 근사입니다. 표시 확률은 여전히 통계적 패턴이며
        게임 엔진의 확정 승률이 아닙니다 (난수 0.85–1.00, 급소 1/24 등 — 레포트 §4).
        """
    ),
]

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})
nbf.write(notebook, OUTPUT)
print(f"노트북 생성: {OUTPUT}")
