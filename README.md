<p align="center">
  <img src="docs/assets/pokemon_logo.png" alt="Pokémon" width="340">
</p>

<h1 align="center">Poké Lab — 포켓몬 승부 예측</h1>

<p align="center">
  두 포켓몬을 고르면 <b>승률과 그 이유까지</b> 알려주는 데스크톱 배틀 연구소 🔬<br>
  데이터 수집 → EDA → 머신러닝 → 통계 검증의 전 과정이 한 저장소에 담겨 있습니다.
</p>

<p align="center">
  <img alt="Python 3.13" src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="PyQt6" src="https://img.shields.io/badge/GUI-PyQt6-41CD52?logo=qt&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="GroupKFold Accuracy 93.6%" src="https://img.shields.io/badge/GroupKFold%20Accuracy-93.6%25-f8d445">
  <img alt="License GPL-3.0" src="https://img.shields.io/badge/License-GPL--3.0-blue">
</p>

<p align="center">
  <img src="docs/screenshots/app_demo.gif" alt="Poké Lab 데모 — 리자몽과 거북왕을 선택해 예측하고, 위치를 교환해도 대칭 확률이 유지되는 모습" width="880">
</p>

<p align="center"><sub>
  리자몽 vs 거북왕을 골라 <b>BATTLE START</b> → 확률 바가 차오르고, <b>⇄ 위치 교환</b>을 눌러도 확률이 정확히 뒤집힙니다.
</sub></p>

| | |
| --- | --- |
| 🎯 **예측 정확도** | 93.5–93.6% (동일 조합 누수를 차단한 GroupKFold 검증) |
| ⚖️ **순서 편향 제거** | A/B·B/A 양방향 예측 평균으로 입력 순서 영향 제거 |
| 🧠 **게임 지식 반영** | 18타입 상성표 · 특성 면역 · PokeRogue AI 매치업 스코어 |
| 📊 **학습 데이터** | 포켓몬 697종 × 대전 기록 38,054건 (Kaggle combat) |
| 🇰🇷 **한국어 지원** | 전 종 한국어 이름·공식 이미지·한국어 특성명 |

## 데스크톱 앱 사용법

```bash
uv sync                                    # 의존성 설치
uv run python -m pokemon_battle_app.main   # 앱 실행
```

1. 상단 **A / B 콤보 박스**에서 포켓몬을 고릅니다 — 한국어 이름으로 검색됩니다 (예: "리자몽").
2. **BATTLE START**를 누르면 가운데에 승자와 확률, 하단에 확률 바가 표시됩니다.
3. 하단 탭에서 결과를 해석합니다.
   - **승부 요약**: 직접 대전 기록, 타입 최대 배율, 사용 모델
   - **판단 근거**: 어떤 변수가 확률을 얼마나 움직였는지 (중립 대체 기여도)
   - **해석 주의**: 이 확률이 의미하는 것과 의미하지 않는 것
4. **⇄ 위치 교환**으로 순서를 바꿔도 결과가 대칭임을 확인할 수 있습니다.

유용한 옵션:

```bash
uv run python -m pokemon_battle_app.main --screenshot shot.png   # 화면 캡처 후 종료
QT_QPA_PLATFORM=offscreen uv run python -m pokemon_battle_app.main --smoke-test  # 헤드리스 동작 확인
uv run python -m pokemon_battle_app.train_model                  # 현재 환경으로 앱 모델 재학습
```

> 표시되는 확률은 combat 데이터의 통계적 패턴입니다. 기술·아이템·레벨·급소(1/24)·
> 데미지 난수(0.85–1.00)까지 구현한 게임 엔진의 확정 승률이 아닙니다.

## 분석 파이프라인과 결과

```text
poketmon.ipynb ──► pokemon_eda.ipynb ──► pokemon_battle_prediction.ipynb
 (수집·정제)        (파생변수 22종·EDA)      (피처·모델·누수 방지 검증)
                                                    │
        pokemon_battle_app/  ◄── pokemon_battle_statistical_refinement.ipynb
         (PyQt6 데스크톱 앱)       (공선성·보정·앱 모델 확정)
                                                    │
                              pokemon_battle_pokerogue_features.ipynb
                               (PokeRogue 게임 지식 피처 실험)
```

### 1 · 탐색적 데이터 분석 — `pokemon_eda.ipynb`

800행(폼 포함)에 타입·폼·능력치 배분 파생변수 22종을 만들어 종족값 구조를 분석했습니다.

<p align="center">
  <img src="eda_outputs/04_type_stat_profiles.png" alt="타입별 능력치 프로파일" width="820">
</p>
<p align="center">
  <img src="eda_outputs/09_stat_pca.png" alt="능력치 PCA — 공격형/방어형/스피드형 전략 지도" width="820">
</p>

- 타입별로 뚜렷한 능력치 프로파일이 존재합니다 (강철=방어, 전기=스피드 등).
- PCA 2축(총량·배분 성향)만으로 전체 분산의 대부분이 설명됩니다 — "강한가"와
  "어디에 투자했는가"가 종족값의 두 기둥입니다.

**대표 포켓몬 30종 동적 비교** — 세대별 대표 포켓몬을 한 마리씩 순회하며
공식 일러스트와 Speed–Attack 공간 속 위치·백분위·공격 성향을 함께 보여줍니다.

<p align="center">
  <img src="eda_outputs/10_featured_pokemon_animation.gif" alt="대표 포켓몬 30종 동적 비교 — 일러스트와 Speed-Attack 산점도 위 위치를 순회" width="820">
</p>

- 전체 결과물: [`eda_outputs/`](eda_outputs/) · 요약 문서: [`docs/포켓몬_EDA_결과.md`](docs/포켓몬_EDA_결과.md)

### 2 · 승부 예측 모델 — `pokemon_battle_prediction.ipynb`

같은 포켓몬 조합이 학습/검증에 동시에 들어가지 않도록 **쌍 그룹 GroupKFold**로 평가하고,
combat 데이터의 First/Second 순서 편향을 진단해 **대칭 예측**으로 해소했습니다.

<p align="center">
  <img src="battle_outputs/02_model_comparison.png" alt="모델 성능 비교" width="820">
</p>
<p align="center">
  <img src="battle_outputs/06_feature_importance.png" alt="피처 중요도" width="820">
</p>

| 모델 | 확률 | Accuracy | ROC-AUC |
| --- | --- | --- | --- |
| 스피드 규칙 (빠른 쪽 승) | 결정 규칙 | 94.2% | — |
| Logistic Regression | 대칭 | 88.1% | 0.930 |
| Random Forest | 원본 | 95.4% | 0.992 |
| Random Forest | **대칭 (채택)** | 93.8% | 0.990 |

- 이 데이터에서는 "빠른 쪽이 이긴다"만으로 94.2%가 나올 만큼 **스피드가 지배적**입니다.
  모델의 가치는 나머지 접전 구간과 확률의 품질에 있습니다.
- 원본 확률이 더 높아 보이지만 입력 순서에 의존하는 점수입니다. 순서를 바꿔도 같은 답을
  주는 대칭 확률을 채택했습니다.

### 3 · 통계적 개선 — `pokemon_battle_statistical_refinement.ipynb`

<p align="center">
  <img src="battle_refinement_outputs/01_multicollinearity_heatmap.png" alt="다중공선성 히트맵" width="700">
</p>
<p align="center">
  <img src="battle_refinement_outputs/03_calibration_curve.png" alt="확률 보정 곡선" width="700">
</p>

| 피처 세트 | Accuracy | ROC-AUC | LogLoss |
| --- | --- | --- | --- |
| A. 원본 6개 (능력치 차이만) | 93.35% | 0.9747 | 0.189 |
| B. 공선성 축소 | 93.39% | 0.9763 | 0.185 |
| **C. 올바른 타입 (앱 채택)** | **93.53%** | **0.9812** | **0.171** |
| D. 타입 + 잠재 특성 | 93.42% | 0.9818 | 0.174 |

- 상관 높은 파생변수를 정리하고, 타입 상성을 정확한 18타입 표로 계산한 세트 C가
  proper scoring rule 기준 최선이었습니다.
- Sigmoid 보정은 이 데이터에서 이득이 없어 **보정 전 확률**을 앱에 채택했습니다
  (교차검증 근거: [`battle_refinement_outputs/calibration_metrics.csv`](battle_refinement_outputs/calibration_metrics.csv)).

### 4 · 게임 지식 피처 — `pokemon_battle_pokerogue_features.ipynb`

오픈소스 포켓몬 게임 [PokeRogue](https://github.com/pagefaultgames/pokerogue)의 전투
공식·데이터를 전수 조사한 뒤([교차 분석 레포트](docs/pokerogue_knowledge_map.html)),
게임 규칙을 피처로 재구현해 효과를 검증했습니다.

<p align="center">
  <img src="battle_pokerogue_outputs/01_feature_set_comparison.png" alt="PokeRogue 지식 피처 A/B 비교" width="820">
</p>
<p align="center">
  <img src="battle_pokerogue_outputs/02_full_model_importance.png" alt="전체 결합 모델 피처 중요도 — 매치업 스코어가 2~4위" width="820">
</p>

| 피처 세트 | Accuracy | ROC-AUC | LogLoss | Brier |
| --- | --- | --- | --- | --- |
| 기준 11피처 | 93.53% | 0.9812 | 0.171 | 0.0466 |
| +매치업 스코어 (AI 교체 판단식) | 93.40% | **0.9878** | **0.149** | 0.0431 |
| +로그 비율 log(Atk/Def) | **93.59%** | 0.9807 | 0.176 | 0.0469 |
| 전체 결합 | 93.56% | **0.9879** | 0.151 | **0.0430** |

- **매치업 스코어**(공격 상성과 방어 상성 역수를 분리, 스피드 우위 ×1.25)가 확률 품질을
  크게 끌어올렸습니다 — LogLoss −13%, Brier −8%. 피처 중요도에서도 스피드 다음 2~4위.
- 세대 검증: 현행(7·9세대 변경 반영) 종족값으로 바꾸면 정확도가 **떨어집니다**
  (93.53→93.40%). combat 라벨이 6세대 종족값과 정합한다는 실증입니다.
- 추출 데이터: [`data/pokerogue_derived/`](data/pokerogue_derived/) — starterCost 티어,
  전설 3분류, 특성 타입 배율, 세대별 종족값 변경 26종.

## 저장소 구조

- `pokemon_battle_app/`: 예측 백엔드, 타입 규칙, PyQt6 GUI, 모델 학습 코드
- `data/`: 원본 데이터, 한국어 이름, 로컬 이미지, Kaggle combat, PokeAPI 메타데이터
- `data/pokerogue_derived/`: PokeRogue에서 추출한 starterCost·전설 3분류·특성 배율·세대 변경 데이터
- `poketmon.ipynb` → `pokemon_eda.ipynb` → `pokemon_battle_prediction.ipynb` →
  `pokemon_battle_statistical_refinement.ipynb` → `pokemon_battle_pokerogue_features.ipynb`: 분석 파이프라인
- `eda_outputs/`, `battle_outputs/`, `battle_refinement_outputs/`, `battle_pokerogue_outputs/`: 결과물과 학습 모델
- `scripts/`: 분석 노트북 재생성 스크립트 (노트북과 항상 동기화)
- `tests/`: 예측 대칭성, 이미지, 특성 면역에 대한 백엔드 테스트
- `docs/`: EDA·생물학 문서, PokeRogue 교차 분석 레포트, 앱 스크린샷

## 검증

```bash
uv run python -m pytest -q
QT_QPA_PLATFORM=offscreen uv run python -m pokemon_battle_app.main --smoke-test
```

## 라이선스

**소스 코드는 [GPL-3.0](LICENSE)입니다.** GUI의 핵심 의존성인 PyQt6가 GPLv3(또는 상용)로
제공되므로, 결합 저작물의 배포 의무와 어긋나지 않도록 같은 라이선스를 채택했습니다.

**다음 자산은 GPL-3.0의 적용 대상이 아니며, 각 권리자의 소유입니다.**

- **포켓몬 이미지·로고·이름**: Pokémon 관련 상표와 일러스트의 권리는
  Nintendo·Creatures·GAME FREAK에 있습니다. 이 저장소는 비상업 팬 학습 프로젝트이며,
  이미지는 분석 과정에서 로컬 저장한 학습용 자산입니다. 재배포 전 원출처
  (포켓몬코리아, Wikimedia Commons)의 이용 조건을 확인하세요.
- **Kaggle combat 데이터**(`data/kaggle_pokedex_pokemon_data/`): 원 데이터셋의 이용
  조건을 따릅니다.
- **PokeRogue 파생 데이터**(`data/pokerogue_derived/`): 게임 규칙·수치(사실)를 소스에서
  파싱해 재기술한 것으로, AGPL-3.0 코드는 복사하지 않았습니다.
  상세는 [`data/pokerogue_derived/README.md`](data/pokerogue_derived/README.md).
