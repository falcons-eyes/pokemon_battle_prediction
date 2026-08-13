"""Build the executable Pokemon battle prediction lesson notebook."""

from pathlib import Path
import textwrap

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "pokemon_battle_prediction.ipynb"


def md(source: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(source).strip())


def code(source: str):
    return nbf.v4.new_code_cell(textwrap.dedent(source).strip())


cells = [
    md(
        """
        # 포켓몬 승부 예측 모델

        기존 EDA에서 만든 **파생변수 포함 데이터**와 Kaggle의 **combat 결과 데이터**를 결합해
        두 포켓몬 중 누가 이길지 예측합니다.

        이 노트북의 목표는 다음과 같습니다.

        1. 포켓몬 기본 능력치와 EDA 파생변수를 combat 데이터에 결합
        2. 단순 규칙과 머신러닝 모델의 성능 비교
        3. 같은 포켓몬 조합이 학습/검증에 동시에 들어가지 않는 누수 방지 평가
        4. combat 데이터의 순서 편향을 확인하고, 이를 완화한 대칭 예측 제공
        5. 한국어 이름과 로컬 이미지를 이용한 두 포켓몬 승부 예측 함수 제공

        > 주의: 이 모델은 실제 게임의 기술, 타입 상성, 레벨, 특성, 날씨를 모두 구현한 배틀
        > 시뮬레이터가 아닙니다. 주어진 통계형 combat 데이터의 승패 패턴을 학습합니다.
        """
    ),
    md("""## 1. 환경 설정과 데이터 경로"""),
    code(
        """
        from pathlib import Path
        import json
        import os
        import re
        import warnings

        import joblib
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        import numpy as np
        import pandas as pd
        import seaborn as sns
        from IPython.display import display
        from sklearn.base import clone
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            brier_score_loss,
            log_loss,
            roc_auc_score,
        )
        from sklearn.model_selection import GroupKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        warnings.filterwarnings("ignore", category=FutureWarning)
        pd.set_option("display.max_columns", 100)
        pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
        sns.set_theme(style="whitegrid", context="notebook")

        # 운영체제별 한글 폰트를 자동 선택합니다.
        available_fonts = {font.name for font in font_manager.fontManager.ttflist}
        korean_font_candidates = [
            "Apple SD Gothic Neo", "AppleGothic", "Nanum Gothic",
            "Malgun Gothic", "Arial Unicode MS",
        ]
        selected_korean_font = next(
            (font for font in korean_font_candidates if font in available_fonts),
            "DejaVu Sans",
        )
        plt.rcParams["font.family"] = selected_korean_font
        plt.rcParams["axes.unicode_minus"] = False
        print("그래프 한글 폰트:", selected_korean_font)


        def find_project_dir():
            # 저장 위치와 무관하게 프로젝트의 data 폴더를 탐색합니다.
            candidates = [Path.cwd(), *Path.cwd().parents]
            for root in candidates:
                direct = root / "data" / "pokemon_analysis_ready.csv"
                nested = root / "lessons" / "day6" / "data" / "pokemon_analysis_ready.csv"
                if direct.exists():
                    return root
                if nested.exists():
                    return root / "lessons" / "day6"
            raise FileNotFoundError("data/pokemon_analysis_ready.csv를 찾지 못했습니다.")


        DAY6_DIR = find_project_dir()
        DATA_DIR = DAY6_DIR / "data"
        KAGGLE_DIR = DATA_DIR / "kaggle_pokedex_pokemon_data"
        OUTPUT_DIR = DAY6_DIR / "battle_outputs"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        EDA_DATA_PATH = DATA_DIR / "pokemon_analysis_ready.csv"
        POKEMON_PATH = KAGGLE_DIR / "final_pokemon.csv"
        COMBAT_PATH = KAGGLE_DIR / "final_combats.csv"

        # 로컬 절대경로가 노트북 출력에 남지 않도록 저장소 기준 상대경로만 표시합니다.
        print("OUTPUT_DIR:", OUTPUT_DIR.name)
        """
    ),
    md(
        """
        ## 2. 데이터 불러오기와 ID 검증

        Kaggle combat의 포켓몬 ID는 전국도감 번호가 아니라, 기존 800행 데이터에서의
        **1부터 시작하는 행 번호**입니다. 이름이 완전히 일치하는지 먼저 검증한 뒤 결합합니다.
        """
    ),
    code(
        """
        eda = pd.read_csv(EDA_DATA_PATH)
        kaggle_pokemon = pd.read_csv(POKEMON_PATH)
        combats_raw = pd.read_csv(COMBAT_PATH)

        required_eda = {
            "Name", "Name_ko", "Image", "SpeedRatio", "PhysicalMobilityRatio",
            "DurabilityRatio", "OffenseRatio", "AttackBias", "DefenseBias",
            "SpeedPercentile", "AttackPercentile", "DefensePercentile",
            "TotalPercentile", "StatRange", "IsFlyingType", "IsMegaForm",
            "HasSecondaryType", "AttackStyle", "MobilityClass", "DominantStat",
        }
        required_combat = {"First_pokemon", "Second_pokemon", "Winner"}
        assert required_eda.issubset(eda.columns), "EDA 파생변수 컬럼이 부족합니다."
        assert required_combat.issubset(combats_raw.columns), "combat 컬럼 구성이 다릅니다."

        # Kaggle ID = 원본 800행 데이터의 1-based 행 번호
        eda_indexed = eda.copy()
        eda_indexed.insert(0, "KaggleID", np.arange(1, len(eda_indexed) + 1))
        kaggle_pokemon = kaggle_pokemon.rename(columns={"#": "KaggleID"})

        id_check = kaggle_pokemon[["KaggleID", "Name"]].merge(
            eda_indexed[["KaggleID", "Name"]],
            on="KaggleID",
            how="left",
            suffixes=("_kaggle", "_eda"),
            validate="one_to_one",
        )
        mismatches = id_check[id_check["Name_kaggle"] != id_check["Name_eda"]]
        assert mismatches.empty, f"ID-이름 불일치가 {len(mismatches)}건 있습니다."

        enrich_cols = [
            "KaggleID", "Name_ko", "Image", "Form_ko",
            "HasSecondaryType", "IsFlyingType", "FormOrder", "IsBaseForm",
            "IsFormVariant", "IsMegaForm", "IsPrimalForm", "StatAverage",
            "SpeedRatio", "PhysicalMobilityRatio", "DurabilityRatio",
            "OffenseRatio", "AttackBias", "DefenseBias", "SpeedPercentile",
            "AttackPercentile", "DefensePercentile", "TotalPercentile",
            "AttackStyle", "MobilityClass", "DominantStat", "StatRange",
        ]
        pokemon_master = kaggle_pokemon.merge(
            eda_indexed[enrich_cols], on="KaggleID", how="left", validate="one_to_one"
        )

        all_combat_ids = pd.Index(
            pd.concat([
                combats_raw["First_pokemon"],
                combats_raw["Second_pokemon"],
                combats_raw["Winner"],
            ]).unique()
        )
        missing_ids = all_combat_ids.difference(pokemon_master["KaggleID"])
        assert missing_ids.empty, f"포켓몬 테이블에 없는 combat ID: {missing_ids.tolist()}"

        print(f"파생변수 데이터: {eda.shape}")
        print(f"Kaggle 포켓몬 데이터: {kaggle_pokemon.shape}")
        print(f"Combat 원본: {combats_raw.shape}")
        print(f"결합 포켓몬 마스터: {pokemon_master.shape}")
        print(f"ID-이름 검증 결과: {len(id_check):,}건 모두 일치")
        display(pokemon_master.head(3))
        """
    ),
    md(
        """
        ## 3. Combat 정리와 타깃 생성

        완전히 같은 중복 행은 한 번만 사용합니다. 단, 같은 두 포켓몬의 결과가 서로 다른 경우는
        데이터가 가진 불확실성이므로 그대로 둡니다. 타깃 `FirstWins`는 첫 번째 포켓몬이 이기면 1,
        두 번째 포켓몬이 이기면 0입니다.
        """
    ),
    code(
        """
        duplicate_count = combats_raw.duplicated().sum()
        combats = combats_raw.drop_duplicates().reset_index(drop=True).copy()
        combats["FirstWins"] = (
            combats["Winner"] == combats["First_pokemon"]
        ).astype("int8")

        # 같은 두 포켓몬 조합은 순서와 무관하게 하나의 그룹으로 묶습니다.
        pair_low = combats[["First_pokemon", "Second_pokemon"]].min(axis=1)
        pair_high = combats[["First_pokemon", "Second_pokemon"]].max(axis=1)
        combats["PairGroup"] = pair_low.astype(str) + "_" + pair_high.astype(str)

        assert (
            (combats["Winner"] == combats["First_pokemon"])
            | (combats["Winner"] == combats["Second_pokemon"])
        ).all(), "Winner가 대전 참가자와 일치하지 않는 행이 있습니다."

        print(f"제거한 완전 중복 행: {duplicate_count:,}")
        print(f"학습용 combat 행: {len(combats):,}")
        print(f"고유한 포켓몬 조합: {combats['PairGroup'].nunique():,}")
        print(f"첫 번째 포켓몬 승률: {combats['FirstWins'].mean():.2%}")
        display(combats.head())
        """
    ),
    md(
        """
        ## 4. 전투용 파생변수 만들기

        승부는 두 포켓몬의 절대값보다 **차이**가 중요합니다. 모든 수치형 변수는
        `첫 번째 포켓몬 - 두 번째 포켓몬`으로 변환합니다.

        - 원래 능력치: HP, 공격, 방어, 특수공격, 특수방어, 스피드
        - 추가 정보: 키, 몸무게, 기본 경험치, 세대, 전설 여부
        - EDA 파생변수: 스피드 비중, 물리 기동성, 내구 비중, 공격 비중, 공격/방어 성향,
          백분위, 능력치 범위, 비행 타입 여부 등
        - 범주형 파생변수: 타입, 공격 스타일, 기동성 등급, 대표 능력치의 보유 여부 차이
        - 상대 관계 변수: 공격/상대 방어, 특수공격/상대 특수방어, 체급 대비 공격력
        - 타입 상성 변수: 양쪽이 사용할 수 있는 가장 유리한 타입 배율과 그 차이

        이 방식은 포켓몬 순서를 바꾸면 특성의 부호도 반대로 바뀌어 해석하기 쉽습니다.
        """
    ),
    code(
        """
        NUMERIC_COMPONENTS = [
            "HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed",
            "height", "weight", "base_experience", "Generation", "Legendary",
            "HasSecondaryType", "IsFlyingType", "IsMegaForm", "IsPrimalForm",
            "StatAverage", "SpeedRatio", "PhysicalMobilityRatio", "DurabilityRatio",
            "OffenseRatio", "AttackBias", "DefenseBias", "SpeedPercentile",
            "AttackPercentile", "DefensePercentile", "TotalPercentile", "StatRange",
        ]
        CATEGORICAL_COMPONENTS = [
            "Type 1", "Type 2", "AttackStyle", "MobilityClass", "DominantStat"
        ]
        pokemon_by_id = pokemon_master.set_index("KaggleID", drop=False)


        def safe_slug(value):
            return re.sub(r"[^0-9A-Za-z가-힣]+", "_", str(value)).strip("_")


        CATEGORY_LEVELS = {}
        for column in CATEGORICAL_COMPONENTS:
            CATEGORY_LEVELS[column] = sorted(
                pokemon_master[column].dropna().astype(str).unique().tolist()
            )


        # 6세대 이후의 표준 18타입 공격 상성입니다. 표에 없는 조합의 배율은 1입니다.
        TYPE_MULTIPLIERS = {
            "Normal": {"Rock": 0.5, "Ghost": 0.0, "Steel": 0.5},
            "Fire": {"Fire": 0.5, "Water": 0.5, "Grass": 2.0, "Ice": 2.0,
                     "Bug": 2.0, "Rock": 0.5, "Dragon": 0.5, "Steel": 2.0},
            "Water": {"Fire": 2.0, "Water": 0.5, "Grass": 0.5, "Ground": 2.0,
                      "Rock": 2.0, "Dragon": 0.5},
            "Electric": {"Water": 2.0, "Electric": 0.5, "Grass": 0.5,
                         "Ground": 0.0, "Flying": 2.0, "Dragon": 0.5},
            "Grass": {"Fire": 0.5, "Water": 2.0, "Grass": 0.5, "Poison": 0.5,
                      "Ground": 2.0, "Flying": 0.5, "Bug": 0.5, "Rock": 2.0,
                      "Dragon": 0.5, "Steel": 0.5},
            "Ice": {"Fire": 0.5, "Water": 0.5, "Grass": 2.0, "Ice": 0.5,
                    "Ground": 2.0, "Flying": 2.0, "Dragon": 2.0, "Steel": 0.5},
            "Fighting": {"Normal": 2.0, "Ice": 2.0, "Poison": 0.5, "Flying": 0.5,
                         "Psychic": 0.5, "Bug": 0.5, "Rock": 2.0, "Ghost": 0.0,
                         "Dark": 2.0, "Steel": 2.0, "Fairy": 0.5},
            "Poison": {"Grass": 2.0, "Poison": 0.5, "Ground": 0.5, "Rock": 0.5,
                       "Ghost": 0.5, "Steel": 0.0, "Fairy": 2.0},
            "Ground": {"Fire": 2.0, "Electric": 2.0, "Grass": 0.5, "Poison": 2.0,
                       "Flying": 0.0, "Bug": 0.5, "Rock": 2.0, "Steel": 2.0},
            "Flying": {"Electric": 0.5, "Grass": 2.0, "Fighting": 2.0,
                       "Bug": 2.0, "Rock": 0.5, "Steel": 0.5},
            "Psychic": {"Fighting": 2.0, "Poison": 2.0, "Psychic": 0.5,
                        "Dark": 0.0, "Steel": 0.5},
            "Bug": {"Fire": 0.5, "Grass": 2.0, "Fighting": 0.5, "Poison": 0.5,
                    "Flying": 0.5, "Psychic": 2.0, "Ghost": 0.5, "Dark": 2.0,
                    "Steel": 0.5, "Fairy": 0.5},
            "Rock": {"Fire": 2.0, "Ice": 2.0, "Fighting": 0.5, "Ground": 0.5,
                     "Flying": 2.0, "Bug": 2.0, "Steel": 0.5},
            "Ghost": {"Normal": 0.0, "Psychic": 2.0, "Ghost": 2.0, "Dark": 0.5},
            "Dragon": {"Dragon": 2.0, "Steel": 0.5, "Fairy": 0.0},
            "Dark": {"Fighting": 0.5, "Psychic": 2.0, "Ghost": 2.0,
                     "Dark": 0.5, "Fairy": 0.5},
            "Steel": {"Fire": 0.5, "Water": 0.5, "Electric": 0.5, "Ice": 2.0,
                      "Rock": 2.0, "Steel": 0.5, "Fairy": 2.0},
            "Fairy": {"Fire": 0.5, "Fighting": 2.0, "Poison": 0.5,
                      "Dragon": 2.0, "Dark": 2.0, "Steel": 0.5},
        }


        def best_type_multiplier(attacker, defender):
            attack_types = [attacker["Type 1"], attacker["Type 2"]]
            defend_types = [defender["Type 1"], defender["Type 2"]]
            choices = []
            for attack_type in attack_types:
                if pd.isna(attack_type):
                    continue
                multiplier = 1.0
                for defend_type in defend_types:
                    if pd.isna(defend_type):
                        continue
                    multiplier *= TYPE_MULTIPLIERS.get(attack_type, {}).get(defend_type, 1.0)
                choices.append(multiplier)
            return max(choices) if choices else 1.0


        def build_battle_features(battle_rows):
            # First_pokemon과 Second_pokemon ID에서 방향성 있는 차이 특성을 생성합니다.
            first = pokemon_by_id.loc[battle_rows["First_pokemon"].to_numpy()].reset_index(drop=True)
            second = pokemon_by_id.loc[battle_rows["Second_pokemon"].to_numpy()].reset_index(drop=True)
            features = {}

            for column in NUMERIC_COMPONENTS:
                first_values = pd.to_numeric(first[column], errors="coerce").fillna(0).astype(float)
                second_values = pd.to_numeric(second[column], errors="coerce").fillna(0).astype(float)
                features[f"{safe_slug(column)}_diff"] = first_values - second_values

            for column, levels in CATEGORY_LEVELS.items():
                first_values = first[column].fillna("없음").astype(str)
                second_values = second[column].fillna("없음").astype(str)
                for level in levels:
                    features[f"{safe_slug(column)}__{safe_slug(level)}_diff"] = (
                        first_values.eq(level).astype("int8")
                        - second_values.eq(level).astype("int8")
                    )

            # 능력치를 상대 포켓몬의 방어 능력과 직접 연결합니다.
            eps = 1e-6
            physical_ab = first["Attack"] / (second["Defense"] + eps)
            physical_ba = second["Attack"] / (first["Defense"] + eps)
            special_ab = first["Sp. Atk"] / (second["Sp. Def"] + eps)
            special_ba = second["Sp. Atk"] / (first["Sp. Def"] + eps)
            best_pressure_ab = np.maximum(physical_ab, special_ab)
            best_pressure_ba = np.maximum(physical_ba, special_ba)

            features["PhysicalPressure_diff"] = physical_ab - physical_ba
            features["SpecialPressure_diff"] = special_ab - special_ba
            features["BestPressure_diff"] = best_pressure_ab - best_pressure_ba
            features["BulkIndex_diff"] = (
                np.log1p(first["HP"] * (first["Defense"] + first["Sp. Def"]) / 2)
                - np.log1p(second["HP"] * (second["Defense"] + second["Sp. Def"]) / 2)
            )
            features["PowerToWeight_diff"] = (
                np.log1p((first["Attack"] + first["Sp. Atk"]) / (first["weight"] + 1))
                - np.log1p((second["Attack"] + second["Sp. Atk"]) / (second["weight"] + 1))
            )

            type_ab = np.array([
                best_type_multiplier(first.iloc[i], second.iloc[i])
                for i in range(len(first))
            ])
            type_ba = np.array([
                best_type_multiplier(second.iloc[i], first.iloc[i])
                for i in range(len(first))
            ])
            features["TypeEffectiveness_diff"] = type_ab - type_ba
            features["TypeLogAdvantage_diff"] = (
                np.log2(np.clip(type_ab, 0.25, None))
                - np.log2(np.clip(type_ba, 0.25, None))
            )
            features["SuperEffectiveOption_diff"] = (
                (type_ab > 1).astype(int) - (type_ba > 1).astype(int)
            )
            features["EffectivePressure_diff"] = (
                best_pressure_ab * type_ab - best_pressure_ba * type_ba
            )

            return pd.DataFrame(features, index=battle_rows.index).astype("float32")


        X = build_battle_features(combats)
        y = combats["FirstWins"].astype(int)
        groups = combats["PairGroup"]

        assert not X.isna().any().any(), "모델 특성에 결측값이 있습니다."
        assert len(X) == len(y) == len(groups)

        print(f"모델 입력 행/열: {X.shape}")
        print("원본 능력치 + EDA 파생변수 + 범주형 차이 특성을 모두 생성했습니다.")
        display(X.head(3))
        """
    ),
    md(
        """
        ## 5. 데이터 자체의 강한 규칙 확인

        combat 데이터에서는 스피드가 승패를 매우 강하게 결정합니다. 특히 **스피드가 같을 때
        항상 두 번째 포켓몬이 승리**하는 위치 편향이 있는지 확인합니다. 따라서 높은 정확도가
        곧 현실적인 포켓몬 배틀 시뮬레이션을 의미하지는 않습니다.
        """
    ),
    code(
        """
        ids = combats[["First_pokemon", "Second_pokemon"]]
        first_speed = pokemon_by_id.loc[ids["First_pokemon"], "Speed"].to_numpy()
        second_speed = pokemon_by_id.loc[ids["Second_pokemon"], "Speed"].to_numpy()

        speed_state = np.select(
            [first_speed > second_speed, first_speed < second_speed],
            ["첫 번째가 빠름", "두 번째가 빠름"],
            default="스피드 동률",
        )
        speed_analysis = (
            pd.DataFrame({"SpeedState": speed_state, "FirstWins": y})
            .groupby("SpeedState", as_index=False)
            .agg(대전수=("FirstWins", "size"), 첫번째_승률=("FirstWins", "mean"))
        )
        order = ["첫 번째가 빠름", "스피드 동률", "두 번째가 빠름"]
        speed_analysis["SpeedState"] = pd.Categorical(
            speed_analysis["SpeedState"], categories=order, ordered=True
        )
        speed_analysis = speed_analysis.sort_values("SpeedState")

        speed_rule_pred = (first_speed > second_speed).astype(int)
        speed_rule_accuracy = accuracy_score(y, speed_rule_pred)

        display(speed_analysis)
        print(f"단순 스피드 규칙 정확도: {speed_rule_accuracy:.2%}")

        fig, ax = plt.subplots(figsize=(8, 4.5))
        bars = ax.bar(
            speed_analysis["SpeedState"].astype(str),
            speed_analysis["첫번째_승률"],
            color=sns.color_palette("deep", 3),
        )
        ax.axhline(0.5, color="gray", linewidth=1, linestyle="--")
        ax.set(ylim=(0, 1), xlabel="스피드 비교", ylabel="첫 번째 포켓몬 승률")
        ax.set_title("Combat 데이터의 스피드 및 순서 편향")
        for bar, value, count in zip(
            bars, speed_analysis["첫번째_승률"], speed_analysis["대전수"]
        ):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                min(value + 0.035, 0.96),
                f"{value:.1%}\\n(n={count:,})",
                ha="center",
                va="bottom",
            )
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "01_speed_order_bias.png", dpi=150, bbox_inches="tight")
        plt.show()
        """
    ),
    md(
        """
        ## 6. 스피드 차이 구간별 정밀 EDA

        스피드가 비슷한 대전에서 다른 능력치가 더 중요해지는지 확인하기 위해 차이를
        `동률`, `1~5`, `6~10`, `11~20`, `21 이상`으로 나눕니다. 완전 동률은 승부 실력보다
        위치 규칙이므로 정밀 모델의 학습·평가에서는 제외합니다.
        """
    ),
    code(
        """
        speed_gap = np.abs(first_speed - second_speed)
        faster_id = np.where(
            first_speed > second_speed,
            combats["First_pokemon"].to_numpy(),
            combats["Second_pokemon"].to_numpy(),
        )
        faster_wins = np.where(
            speed_gap == 0,
            np.nan,
            (combats["Winner"].to_numpy() == faster_id).astype(float),
        )
        second_wins = (
            combats["Winner"].to_numpy() == combats["Second_pokemon"].to_numpy()
        ).astype(float)

        speed_band = pd.cut(
            speed_gap,
            bins=[-0.1, 0.5, 5.5, 10.5, 20.5, np.inf],
            labels=["동률", "1~5", "6~10", "11~20", "21 이상"],
        )
        speed_band_analysis = (
            pd.DataFrame({
                "SpeedBand": speed_band,
                "FasterWins": faster_wins,
                "SecondWins": second_wins,
            })
            .groupby("SpeedBand", observed=False, as_index=False)
            .agg(
                대전수=("SecondWins", "size"),
                빠른쪽_승률=("FasterWins", "mean"),
                두번째_승률=("SecondWins", "mean"),
            )
        )
        speed_band_analysis.to_csv(
            OUTPUT_DIR / "speed_gap_analysis.csv", index=False, encoding="utf-8-sig"
        )
        display(speed_band_analysis.style.format({
            "빠른쪽_승률": "{:.2%}", "두번째_승률": "{:.2%}"
        }, na_rep="해당 없음"))

        plot_speed_bands = speed_band_analysis.query("SpeedBand != '동률'")
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        bars = ax.bar(
            plot_speed_bands["SpeedBand"].astype(str),
            plot_speed_bands["빠른쪽_승률"],
            color="#4c78a8",
        )
        ax.set(
            ylim=(0.88, 1.0),
            xlabel="두 포켓몬의 스피드 차이",
            ylabel="더 빠른 포켓몬의 승률",
        )
        ax.set_title("스피드가 비슷해도 combat에서는 빠른 쪽이 거의 항상 승리")
        for bar, value, count in zip(
            bars, plot_speed_bands["빠른쪽_승률"], plot_speed_bands["대전수"]
        ):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.003,
                f"{value:.2%}\\n(n={count:,})",
                ha="center",
                va="bottom",
            )
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "03_speed_gap_diagnostics.png", dpi=150, bbox_inches="tight")
        plt.show()

        CLOSE_SPEED_THRESHOLD = 10
        close_mask = (speed_gap >= 1) & (speed_gap <= CLOSE_SPEED_THRESHOLD)
        tie_mask = speed_gap == 0
        print(f"스피드 유사 대전(차이 1~{CLOSE_SPEED_THRESHOLD}): {close_mask.sum():,}건")
        print(f"완전 동률로 별도 격리한 대전: {tie_mask.sum():,}건")
        """
    ),
    md(
        """
        ## 7. 전체 대전 누수 방지 교차검증

        무작위 행 분할을 하면 같은 두 포켓몬의 반복 대전이 학습과 검증에 동시에 들어갈 수 있습니다.
        여기서는 순서를 무시한 포켓몬 쌍을 그룹으로 지정한 5-fold `GroupKFold`를 사용합니다.

        비교 모델:

        - **Speed rule**: 더 빠른 포켓몬을 선택하는 강력한 기준선
        - **Logistic Regression**: 선형 관계를 보는 해석 가능한 기준 모델
        - **Random Forest**: 비선형 관계와 변수 간 상호작용을 학습하는 최종 후보

        `대칭 확률`은 A→B와 B→A를 모두 예측한 뒤 평균하여 포켓몬 입력 순서의 영향을 줄입니다.
        """
    ),
    code(
        """
        models = {
            "Logistic Regression": make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2_000, C=1.0, random_state=42),
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=120,
                min_samples_leaf=4,
                max_features="sqrt",
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            ),
        }


        def metric_row(model_name, probability, probability_kind):
            probability = np.clip(np.asarray(probability), 1e-6, 1 - 1e-6)
            prediction = (probability > 0.5).astype(int)
            return {
                "Model": model_name,
                "Probability": probability_kind,
                "Accuracy": accuracy_score(y, prediction),
                "ROC_AUC": roc_auc_score(y, probability),
                "LogLoss": log_loss(y, probability),
                "BrierScore": brier_score_loss(y, probability),
            }


        cv = GroupKFold(n_splits=5)
        cv_rows = []
        oof_probabilities = {}

        for model_name, estimator in models.items():
            oof_raw = np.zeros(len(X), dtype=float)
            oof_symmetric = np.zeros(len(X), dtype=float)

            for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y, groups), start=1):
                fitted = clone(estimator)
                fitted.fit(X.iloc[train_idx], y.iloc[train_idx])

                x_valid = X.iloc[valid_idx]
                prob_ab = fitted.predict_proba(x_valid)[:, 1]
                # 모든 특성이 A-B 차이이므로 -X는 B-A 순서와 같습니다.
                prob_ba = fitted.predict_proba(-x_valid)[:, 1]
                prob_symmetric = 0.5 * (prob_ab + (1.0 - prob_ba))

                oof_raw[valid_idx] = prob_ab
                oof_symmetric[valid_idx] = prob_symmetric
                print(f"{model_name:20s} fold {fold} 완료")

            oof_probabilities[(model_name, "원본 확률")] = oof_raw
            oof_probabilities[(model_name, "대칭 확률")] = oof_symmetric
            cv_rows.append(metric_row(model_name, oof_raw, "원본 확률"))
            cv_rows.append(metric_row(model_name, oof_symmetric, "대칭 확률"))

        # Speed rule은 확률 모델이 아니므로 정확도만 비교하고 나머지는 비워 둡니다.
        cv_rows.insert(0, {
            "Model": "Speed rule",
            "Probability": "결정 규칙",
            "Accuracy": speed_rule_accuracy,
            "ROC_AUC": np.nan,
            "LogLoss": np.nan,
            "BrierScore": np.nan,
        })

        cv_metrics = pd.DataFrame(cv_rows)
        cv_metrics.to_csv(OUTPUT_DIR / "model_cv_metrics.csv", index=False, encoding="utf-8-sig")
        display(cv_metrics.style.format({
            "Accuracy": "{:.2%}", "ROC_AUC": "{:.4f}",
            "LogLoss": "{:.4f}", "BrierScore": "{:.4f}",
        }))
        """
    ),
    code(
        """
        plot_data = cv_metrics.copy()
        plot_data["Label"] = plot_data["Model"] + "\\n" + plot_data["Probability"]

        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ["#7f8c8d", "#4c78a8", "#9ecae9", "#f58518", "#ffbf79"]
        bars = ax.bar(plot_data["Label"], plot_data["Accuracy"], color=colors)
        ax.axhline(
            speed_rule_accuracy, color="#7f8c8d", linestyle="--", linewidth=1,
            label=f"Speed rule {speed_rule_accuracy:.2%}"
        )
        ax.set(ylim=(0.75, 1.0), ylabel="GroupKFold Accuracy", xlabel="")
        ax.set_title("동일 포켓몬 조합을 분리한 모델 성능 비교")
        ax.tick_params(axis="x", rotation=0)
        for bar, value in zip(bars, plot_data["Accuracy"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2, value + 0.004,
                f"{value:.2%}", ha="center", va="bottom"
            )
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "02_model_comparison.png", dpi=150, bbox_inches="tight")
        plt.show()
        """
    ),
    md(
        """
        ## 8. 스피드 유사 대전 전용 정밀 모델

        스피드 차이가 1~10인 대전만 사용해 별도의 모델을 학습합니다. 세 특성 집합을 같은
        `GroupKFold` 조건에서 비교하여 EDA·상대관계·타입 상성 변수가 실제로 추가 정보를
        제공하는지 확인합니다.

        정확도는 이미 스피드 규칙이 매우 높으므로 거의 움직이지 않을 수 있습니다. 이런 경우
        승자를 맞힌 개수뿐 아니라 **ROC-AUC**가 상승하는지를 함께 봐야 승률 순위와 확신도의
        개선을 확인할 수 있습니다.
        """
    ),
    code(
        """
        X_close = X.loc[close_mask].reset_index(drop=True)
        y_close = y.loc[close_mask].reset_index(drop=True)
        groups_close = groups.loc[close_mask].reset_index(drop=True)

        raw_stat_columns = [
            "HP_diff", "Attack_diff", "Defense_diff", "Sp_Atk_diff",
            "Sp_Def_diff", "Speed_diff",
        ]
        close_feature_sets = {
            "스피드 규칙": ["Speed_diff"],
            "기본 6개 능력치": raw_stat_columns,
            "EDA+생물학+타입 상성": X.columns.tolist(),
        }
        precision_estimator = RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )

        close_cv_rows = []
        close_oof = {}
        close_cv = GroupKFold(n_splits=5)

        # 스피드 규칙은 원래 차이값 자체로 AUC를 계산합니다.
        speed_score = X_close["Speed_diff"].to_numpy()
        close_cv_rows.append({
            "FeatureSet": "스피드 규칙",
            "Accuracy": accuracy_score(y_close, speed_score > 0),
            "ROC_AUC": roc_auc_score(y_close, speed_score),
        })

        for feature_set_name in ["기본 6개 능력치", "EDA+생물학+타입 상성"]:
            columns = close_feature_sets[feature_set_name]
            probability = np.zeros(len(X_close), dtype=float)

            for train_idx, valid_idx in close_cv.split(X_close, y_close, groups_close):
                fitted = clone(precision_estimator)
                fitted.fit(X_close.loc[train_idx, columns], y_close.iloc[train_idx])
                x_valid = X_close.loc[valid_idx, columns]
                prob_ab = fitted.predict_proba(x_valid)[:, 1]
                prob_ba = fitted.predict_proba(-x_valid)[:, 1]
                probability[valid_idx] = 0.5 * (prob_ab + (1.0 - prob_ba))

            close_oof[feature_set_name] = probability
            close_cv_rows.append({
                "FeatureSet": feature_set_name,
                "Accuracy": accuracy_score(y_close, probability > 0.5),
                "ROC_AUC": roc_auc_score(y_close, probability),
            })

        close_cv_metrics = pd.DataFrame(close_cv_rows)
        close_cv_metrics.to_csv(
            OUTPUT_DIR / "close_speed_model_comparison.csv",
            index=False,
            encoding="utf-8-sig",
        )
        display(close_cv_metrics.style.format({
            "Accuracy": "{:.2%}", "ROC_AUC": "{:.4f}"
        }))

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        labels = ["스피드 규칙", "기본 능력치", "EDA+관계+타입"]
        colors = ["#7f8c8d", "#9ecae9", "#4c78a8"]
        for ax, metric, title, lower in [
            (axes[0], "Accuracy", "승자 분류 정확도", 0.94),
            (axes[1], "ROC_AUC", "승률 순위 구분력", 0.94),
        ]:
            values = close_cv_metrics[metric]
            bars = ax.bar(labels, values, color=colors)
            ax.set_ylim(lower, 1.0)
            ax.set_title(title)
            ax.tick_params(axis="x", rotation=0)
            for bar, value in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.002,
                    f"{value:.2%}" if metric == "Accuracy" else f"{value:.4f}",
                    ha="center",
                    va="bottom",
                )
        fig.suptitle("스피드 유사 대전(차이 1~10)의 정밀 특성 비교")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "04_close_speed_model_comparison.png", dpi=150, bbox_inches="tight")
        plt.show()
        """
    ),
    md(
        """
        ### 느린 포켓몬이 이긴 이변을 별도로 관찰

        유사 스피드 대전에서도 빠른 포켓몬이 대부분 이기기 때문에 단순 정확도만 보면 모델이
        모든 이변을 무시해도 높은 점수를 얻습니다. 따라서 빠른 포켓몬을 항상 앞에 놓고
        `SlowerWins`를 예측하는 별도의 진단 모델을 만들어 희소한 이변 신호를 측정합니다.

        `Average Precision`은 무작위 기준인 실제 이변 비율과 함께 해석합니다. 이 모델은 주 예측기라기보다
        다른 능력치가 스피드 규칙의 예외를 구분할 수 있는지 확인하는 분석 도구입니다.
        """
    ),
    code(
        """
        close_combats = combats.loc[close_mask].reset_index(drop=True)
        close_first_speed = first_speed[close_mask]
        close_second_speed = second_speed[close_mask]
        faster_first = close_first_speed > close_second_speed

        faster_slower_rows = pd.DataFrame({
            "First_pokemon": np.where(
                faster_first,
                close_combats["First_pokemon"],
                close_combats["Second_pokemon"],
            ),
            "Second_pokemon": np.where(
                faster_first,
                close_combats["Second_pokemon"],
                close_combats["First_pokemon"],
            ),
        })
        X_faster_vs_slower = build_battle_features(faster_slower_rows).reindex(
            columns=X.columns, fill_value=0
        )
        slower_wins = (
            close_combats["Winner"].to_numpy()
            == faster_slower_rows["Second_pokemon"].to_numpy()
        ).astype(int)

        upset_estimator = RandomForestClassifier(
            n_estimators=160,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
        upset_oof = np.zeros(len(X_faster_vs_slower), dtype=float)
        for train_idx, valid_idx in close_cv.split(
            X_faster_vs_slower, slower_wins, groups_close
        ):
            fitted = clone(upset_estimator)
            fitted.fit(X_faster_vs_slower.iloc[train_idx], slower_wins[train_idx])
            upset_oof[valid_idx] = fitted.predict_proba(
                X_faster_vs_slower.iloc[valid_idx]
            )[:, 1]

        upset_metrics = pd.DataFrame([{
            "CloseSpeedRows": len(slower_wins),
            "Upsets": int(slower_wins.sum()),
            "UpsetRate": slower_wins.mean(),
            "ROC_AUC": roc_auc_score(slower_wins, upset_oof),
            "AveragePrecision": average_precision_score(slower_wins, upset_oof),
            "RandomAveragePrecision": slower_wins.mean(),
        }])
        upset_metrics.to_csv(
            OUTPUT_DIR / "close_speed_upset_metrics.csv", index=False, encoding="utf-8-sig"
        )
        display(upset_metrics.style.format({
            "UpsetRate": "{:.2%}", "ROC_AUC": "{:.4f}",
            "AveragePrecision": "{:.4f}", "RandomAveragePrecision": "{:.4f}",
        }))

        final_upset_model = clone(upset_estimator).fit(X_faster_vs_slower, slower_wins)
        upset_importance = (
            pd.DataFrame({
                "Feature": X.columns,
                "Importance": final_upset_model.feature_importances_,
            })
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
        upset_importance.to_csv(
            OUTPUT_DIR / "close_speed_upset_feature_importance.csv",
            index=False,
            encoding="utf-8-sig",
        )

        FEATURE_LABEL_KO = {
            "Type_2__Ghost_diff": "보조타입 고스트 차이",
            "Type_1__Ghost_diff": "주타입 고스트 차이",
            "Type_2__Ground_diff": "보조타입 땅 차이",
            "Type_2__Flying_diff": "보조타입 비행 차이",
            "TypeEffectiveness_diff": "최적 타입 배율 차이",
            "TypeLogAdvantage_diff": "타입 상성 우위 차이",
            "EffectivePressure_diff": "타입 반영 공격 압박 차이",
            "PowerToWeight_diff": "체중 대비 공격력 차이",
            "AttackPercentile_diff": "공격 백분위 차이",
            "AttackBias_diff": "물리·특수 공격 성향 차이",
            "weight_diff": "체중 차이",
            "OffenseRatio_diff": "공격 능력 비중 차이",
            "IsFlyingType_diff": "비행 타입 여부 차이",
            "BulkIndex_diff": "생물학적 내구 지수 차이",
            "PhysicalPressure_diff": "물리 공격/상대 방어 차이",
            "SpecialPressure_diff": "특수공격/상대 특수방어 차이",
            "BestPressure_diff": "최적 공격 압박 차이",
            "SpeedPercentile_diff": "스피드 백분위 차이",
            "Speed_diff": "스피드 차이",
            "SpeedRatio_diff": "종합 능력 대비 스피드 차이",
            "MobilityClass__High_diff": "고기동성 여부 차이",
            "MobilityClass__Low_diff": "저기동성 여부 차이",
            "DurabilityRatio_diff": "내구 능력 비중 차이",
            "StatAverage_diff": "평균 능력치 차이",
            "TotalPercentile_diff": "종합 능력 백분위 차이",
            "PhysicalMobilityRatio_diff": "물리 기동성 차이",
            "base_experience_diff": "기본 경험치 차이",
            "Attack_diff": "공격력 차이",
        }

        top_upset = upset_importance.head(12).sort_values("Importance").copy()
        top_upset["Label"] = top_upset["Feature"].map(FEATURE_LABEL_KO).fillna(
            top_upset["Feature"]
        )
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.barh(top_upset["Label"], top_upset["Importance"], color="#f58518")
        ax.set(xlabel="이변 예측 변수 중요도", ylabel="")
        ax.set_title("스피드 유사 대전에서 느린 포켓몬의 승리를 설명하는 변수")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "05_close_speed_upset_importance.png", dpi=150, bbox_inches="tight")
        plt.show()
        """
    ),
    md(
        """
        ## 9. 2단계 하이브리드 검증

        - 스피드 차이 1~10: 스피드 유사 대전만 학습한 정밀 모델
        - 스피드 차이 11 이상: 전체 combat을 학습한 일반 모델
        - 스피드 완전 동률: combat의 위치 편향 때문에 성능 평가에서 제외

        전체 모델과 하이브리드 모델을 같은 OOF 예측으로 비교합니다.
        """
    ),
    code(
        """
        general_symmetric_oof = oof_probabilities[("Random Forest", "대칭 확률")]
        close_full_oof = close_oof["EDA+생물학+타입 상성"]
        hybrid_oof = general_symmetric_oof.copy()
        hybrid_oof[np.flatnonzero(close_mask)] = close_full_oof

        non_tie_mask = ~tie_mask
        hybrid_metrics = pd.DataFrame([
            {
                "Scope": "스피드 유사(1~10)",
                "Model": "전체 일반 모델",
                "Accuracy": accuracy_score(
                    y.loc[close_mask], general_symmetric_oof[close_mask] > 0.5
                ),
                "ROC_AUC": roc_auc_score(
                    y.loc[close_mask], general_symmetric_oof[close_mask]
                ),
            },
            {
                "Scope": "스피드 유사(1~10)",
                "Model": "유사 스피드 정밀 모델",
                "Accuracy": accuracy_score(y_close, close_full_oof > 0.5),
                "ROC_AUC": roc_auc_score(y_close, close_full_oof),
            },
            {
                "Scope": "전체(동률 제외)",
                "Model": "전체 일반 모델",
                "Accuracy": accuracy_score(
                    y.loc[non_tie_mask], general_symmetric_oof[non_tie_mask] > 0.5
                ),
                "ROC_AUC": roc_auc_score(
                    y.loc[non_tie_mask], general_symmetric_oof[non_tie_mask]
                ),
            },
            {
                "Scope": "전체(동률 제외)",
                "Model": "2단계 하이브리드",
                "Accuracy": accuracy_score(
                    y.loc[non_tie_mask], hybrid_oof[non_tie_mask] > 0.5
                ),
                "ROC_AUC": roc_auc_score(y.loc[non_tie_mask], hybrid_oof[non_tie_mask]),
            },
        ])
        hybrid_metrics.to_csv(
            OUTPUT_DIR / "hybrid_model_metrics.csv", index=False, encoding="utf-8-sig"
        )
        display(hybrid_metrics.style.format({
            "Accuracy": "{:.2%}", "ROC_AUC": "{:.4f}"
        }))
        """
    ),
    md(
        """
        ## 10. 최종 2단계 모델 학습과 저장

        전체 학습 데이터로 일반 모델을, 스피드 유사 데이터로 정밀 모델을 다시 학습합니다. 저장 파일에는 모델뿐 아니라
        입력 컬럼, 카테고리 수준, 포켓몬 마스터 테이블, 평가 지표도 함께 넣어 재사용성을 높입니다.
        제공된 외부 pickle 파일은 보안과 재현성 때문에 사용하지 않습니다.
        """
    ),
    code(
        """
        final_model = clone(models["Random Forest"])
        final_model.fit(X, y)
        final_close_model = clone(precision_estimator)
        final_close_model.fit(X_close, y_close)

        model_bundle = {
            "model": final_model,
            "close_speed_model": final_close_model,
            "upset_diagnostic_model": final_upset_model,
            "feature_columns": X.columns.tolist(),
            "numeric_components": NUMERIC_COMPONENTS,
            "categorical_components": CATEGORICAL_COMPONENTS,
            "category_levels": CATEGORY_LEVELS,
            "pokemon_master": pokemon_master,
            "cv_metrics": cv_metrics,
            "close_speed_cv_metrics": close_cv_metrics,
            "hybrid_metrics": hybrid_metrics,
            "close_speed_threshold": CLOSE_SPEED_THRESHOLD,
            "type_multipliers": TYPE_MULTIPLIERS,
            "training_rows": len(X),
            "close_speed_training_rows": len(X_close),
            "target_definition": "1 if First_pokemon wins else 0",
            "default_prediction": "two-stage symmetric probability",
            "random_state": 42,
        }
        MODEL_PATH = OUTPUT_DIR / "pokemon_battle_random_forest.joblib"
        joblib.dump(model_bundle, MODEL_PATH, compress=3)

        print("저장 완료:", MODEL_PATH.relative_to(DAY6_DIR))
        print(f"모델 입력 특성 수: {len(X.columns)}")
        print(f"정밀 모델 학습 행 수: {len(X_close):,}")
        """
    ),
    md("""## 11. 어떤 변수가 승패 예측에 중요했는가?"""),
    code(
        """
        feature_importance = (
            pd.DataFrame({
                "Feature": X.columns,
                "Importance": final_model.feature_importances_,
            })
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
        feature_importance.to_csv(
            OUTPUT_DIR / "feature_importance.csv", index=False, encoding="utf-8-sig"
        )

        top_features = feature_importance.head(15).sort_values("Importance").copy()
        top_features["Label"] = top_features["Feature"].map(FEATURE_LABEL_KO).fillna(
            top_features["Feature"]
        )
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(top_features["Label"], top_features["Importance"], color="#4c78a8")
        ax.set(xlabel="Random Forest importance", ylabel="")
        ax.set_title("승부 예측에 기여한 상위 15개 특성")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "06_feature_importance.png", dpi=150, bbox_inches="tight")
        plt.show()

        display(feature_importance.head(15))
        """
    ),
    md(
        """
        ## 12. 두 포켓몬의 2단계 승부 예측 함수

        한국어 이름 또는 영어 이름을 입력할 수 있습니다. 기본값인 `fair=True`는 스피드 차이가
        10 이하일 때 정밀 모델을 사용하며, A→B와 B→A 예측을 합쳐 입력 순서 편향을 완화합니다.
        `fair=False`로 설정하면 Kaggle combat의 위치 규칙까지 포함한 일반 모델의 원본 확률을
        확인할 수 있습니다.
        """
    ),
    code(
        """
        def find_pokemon(query):
            # Kaggle ID, 정확한 영어 이름, 정확한 한국어 이름 순으로 포켓몬을 찾습니다.
            if isinstance(query, (int, np.integer)):
                matched = pokemon_master[pokemon_master["KaggleID"] == int(query)]
            else:
                text = str(query).strip()
                exact = pokemon_master[
                    pokemon_master["Name"].str.casefold().eq(text.casefold())
                    | pokemon_master["Name_ko"].fillna("").eq(text)
                ]
                matched = exact

            if matched.empty:
                suggestions = pokemon_master[
                    pokemon_master["Name"].str.contains(str(query), case=False, na=False)
                    | pokemon_master["Name_ko"].fillna("").str.contains(str(query), case=False, na=False)
                ][["KaggleID", "Name", "Name_ko"]].head(10)
                raise ValueError(
                    f"'{query}'에 정확히 일치하는 포켓몬이 없습니다.\\n"
                    f"비슷한 후보:\\n{suggestions.to_string(index=False)}"
                )
            if len(matched) > 1:
                raise ValueError(
                    "여러 포켓몬이 같은 이름으로 검색되었습니다. KaggleID를 사용하세요.\\n"
                    + matched[["KaggleID", "Name", "Name_ko"]].to_string(index=False)
                )
            return matched.iloc[0]


        def predict_battle(first_query, second_query, fair=True):
            # 두 포켓몬의 승률과 핵심 능력치 차이를 반환합니다.
            first = find_pokemon(first_query)
            second = find_pokemon(second_query)
            speed_gap_value = abs(float(first["Speed"]) - float(second["Speed"]))
            use_close_model = speed_gap_value <= CLOSE_SPEED_THRESHOLD
            selected_model = final_close_model if use_close_model else final_model
            route = (
                f"유사 스피드 정밀 모델(차이 {speed_gap_value:.0f})"
                if use_close_model
                else f"전체 일반 모델(차이 {speed_gap_value:.0f})"
            )

            if first["KaggleID"] == second["KaggleID"]:
                fair_probability = 0.5
                raw_probability = 0.5
            else:
                row_ab = pd.DataFrame({
                    "First_pokemon": [first["KaggleID"]],
                    "Second_pokemon": [second["KaggleID"]],
                })
                row_ba = pd.DataFrame({
                    "First_pokemon": [second["KaggleID"]],
                    "Second_pokemon": [first["KaggleID"]],
                })
                x_ab = build_battle_features(row_ab).reindex(columns=X.columns, fill_value=0)
                x_ba = build_battle_features(row_ba).reindex(columns=X.columns, fill_value=0)
                raw_probability = final_model.predict_proba(x_ab)[:, 1][0]
                selected_ab = selected_model.predict_proba(x_ab)[:, 1][0]
                selected_ba = selected_model.predict_proba(x_ba)[:, 1][0]
                fair_probability = 0.5 * (selected_ab + (1.0 - selected_ba))

            first_probability = fair_probability if fair else raw_probability
            result = {
                "first": first,
                "second": second,
                "first_probability": float(first_probability),
                "second_probability": float(1.0 - first_probability),
                "mode": f"{route} · 순서 편향 완화" if fair else "Kaggle 원본 일반 모델",
                "speed_gap": speed_gap_value,
                "first_type_effect": best_type_multiplier(first, second),
                "second_type_effect": best_type_multiplier(second, first),
                "tie_warning": (
                    "스피드 동률은 원본 combat에 위치 편향이 있어 정밀 모델의 추정값입니다."
                    if speed_gap_value == 0 else None
                ),
            }
            return result


        def resolve_image_path(image_value):
            if pd.isna(image_value):
                return None
            path = Path(str(image_value))
            candidates = [path, DAY6_DIR / path, DATA_DIR / path.name]
            for candidate in candidates:
                if candidate.exists():
                    return candidate
            return None


        def show_battle_prediction(first_query, second_query, fair=True, save_path=None):
            result = predict_battle(first_query, second_query, fair=fair)
            first, second = result["first"], result["second"]
            probabilities = [result["first_probability"], result["second_probability"]]

            fig = plt.figure(figsize=(12, 4.8))
            grid = fig.add_gridspec(1, 3, width_ratios=[1, 1.7, 1])
            ax_first = fig.add_subplot(grid[0, 0])
            ax_chart = fig.add_subplot(grid[0, 1])
            ax_second = fig.add_subplot(grid[0, 2])

            for ax, pokemon, title in [
                (ax_first, first, f"{first['Name_ko']}\\n{first['Name']}"),
                (ax_second, second, f"{second['Name_ko']}\\n{second['Name']}"),
            ]:
                image_path = resolve_image_path(pokemon["Image"])
                if image_path:
                    ax.imshow(plt.imread(image_path))
                else:
                    ax.text(0.5, 0.5, "이미지 없음", ha="center", va="center")
                ax.set_title(title)
                ax.axis("off")

            labels = [str(first["Name_ko"]), str(second["Name_ko"])]
            bars = ax_chart.barh(labels, probabilities, color=["#4c78a8", "#f58518"])
            ax_chart.set_xlim(0, 1)
            ax_chart.axvline(0.5, color="gray", linestyle="--", linewidth=1)
            ax_chart.set_xlabel("예측 승률")
            ax_chart.set_title(f"승부 예측 · {result['mode']}")
            ax_chart.invert_yaxis()
            for bar, probability in zip(bars, probabilities):
                ax_chart.text(
                    min(probability + 0.02, 0.92),
                    bar.get_y() + bar.get_height() / 2,
                    f"{probability:.1%}",
                    va="center",
                )

            winner = first if probabilities[0] >= probabilities[1] else second
            fig.suptitle(f"예상 승자: {winner['Name_ko']} ({winner['Name']})", fontsize=15)
            fig.tight_layout()
            if save_path is not None:
                fig.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.show()
            return result


        # 사용 예시
        example_result = show_battle_prediction(
            "피카츄", "리자몽", fair=True,
            save_path=OUTPUT_DIR / "07_example_prediction.png",
        )
        print({
            "첫 번째": example_result["first"]["Name_ko"],
            "첫 번째 승률": f"{example_result['first_probability']:.1%}",
            "두 번째": example_result["second"]["Name_ko"],
            "두 번째 승률": f"{example_result['second_probability']:.1%}",
            "스피드 차이": example_result["speed_gap"],
            "적용 모델": example_result["mode"],
        })
        """
    ),
    md(
        """
        ## 13. 선택형 위젯 (선택 사항)

        `ipywidgets`가 설치된 Jupyter 환경에서는 드롭다운으로 두 포켓몬을 골라 즉시 결과를
        갱신할 수 있습니다. 위젯이 없어도 앞의 `show_battle_prediction()` 함수는 그대로 사용할 수 있습니다.
        """
    ),
    code(
        """
        try:
            if os.environ.get("CODEX_NOTEBOOK_BATCH") == "1":
                raise ImportError("배치 검증에서는 대화형 위젯을 건너뜁니다.")
            import ipywidgets as widgets
            from IPython.display import clear_output

            choices = {
                f"{row.Name_ko} ({row.Name}) · ID {row.KaggleID}": int(row.KaggleID)
                for row in pokemon_master.itertuples(index=False)
            }
            pikachu_id = int(find_pokemon("피카츄")["KaggleID"])
            charizard_id = int(find_pokemon("리자몽")["KaggleID"])

            first_dropdown = widgets.Dropdown(
                options=choices, value=pikachu_id, description="포켓몬 A:",
                layout=widgets.Layout(width="430px")
            )
            second_dropdown = widgets.Dropdown(
                options=choices, value=charizard_id, description="포켓몬 B:",
                layout=widgets.Layout(width="430px")
            )
            fair_checkbox = widgets.Checkbox(
                value=True, description="순서 편향 완화", indent=False
            )
            battle_output = widgets.Output()

            def refresh_prediction(change=None):
                with battle_output:
                    clear_output(wait=True)
                    show_battle_prediction(
                        first_dropdown.value,
                        second_dropdown.value,
                        fair=fair_checkbox.value,
                    )

            for control in (first_dropdown, second_dropdown, fair_checkbox):
                control.observe(refresh_prediction, names="value")

            display(widgets.VBox([
                widgets.HBox([first_dropdown, second_dropdown]),
                fair_checkbox,
                battle_output,
            ]))
            refresh_prediction()
        except ImportError:
            print("ipywidgets가 없어 선택형 UI를 생략합니다.")
        """
    ),
    md(
        """
        ## 14. 해석과 다음 단계

        - 이 데이터에서는 스피드 차이가 1~10이어도 빠른 포켓몬의 승률이 매우 높습니다. 따라서
          “스피드가 비슷하면 다른 생물학적 특성이 승부를 결정한다”는 가설은 이 combat 데이터만으로는
          강하게 확인되지 않습니다.
        - 다만 기본 능력치, EDA 비율·백분위·성향, 상대 공격/방어 관계, 체급, 타입 상성을 함께 넣어
          정밀 모델의 ROC-AUC와 희소한 이변 구분력을 별도로 측정했습니다.
        - 검증은 포켓몬 쌍 단위로 분리했으므로 동일 조합의 반복 대전으로 인한 누수를 줄였습니다.
        - 스피드 동률 시 두 번째 포켓몬이 항상 이기는 데이터 생성 규칙이 있으므로, 실사용 함수는
          입력 순서를 바꿔도 결과가 일관되도록 2단계 대칭 확률을 기본으로 사용합니다.
        - 타입 상성은 추가했지만 기술 타입, 레벨, 특성, 날씨, 선공기는 combat 데이터에 없습니다.
          생물학적 가설을 제대로 검증하려면 이런 정보가 포함된 실제 대전 로그가 필요합니다.

        생성 파일은 `battle_outputs/`에 저장됩니다.

        - `pokemon_battle_random_forest.joblib`: 최종 모델과 메타데이터
        - `model_cv_metrics.csv`: 교차검증 성능표
        - `speed_gap_analysis.csv`: 스피드 차이 구간별 승률
        - `close_speed_model_comparison.csv`: 유사 스피드 특성군 비교
        - `close_speed_upset_metrics.csv`: 느린 포켓몬 승리 진단 지표
        - `hybrid_model_metrics.csv`: 일반 모델과 2단계 모델 비교
        - `feature_importance.csv`: 변수 중요도
        - `01_speed_order_bias.png` ~ `07_example_prediction.png`: 분석 차트
        """
    ),
]


notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3",
            "mimetype": "text/x-python",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "pygments_lexer": "ipython3",
            "nbconvert_exporter": "python",
            "file_extension": ".py",
        },
    },
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, OUTPUT)
print(f"created: {OUTPUT}")
