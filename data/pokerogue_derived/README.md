# PokeRogue 파생 데이터

추출일: 2026-08-13 · 출처: https://github.com/pagefaultgames/pokerogue (beta 브랜치)

게임 규칙·수치는 사실(fact)로서 저작권 대상이 아니며, 소스 코드는 복사하지 않고
값만 파싱해 재기술했다. 배경과 검증 과정은 `../../docs/pokerogue_knowledge_map.html` 참고.

- `species_flags_and_costs.csv`: 종족 1,084종의 세대·전설 3분류(sub_legendary/legendary/mythical)·
  starterCost(1~10, 인간 평가 실전 티어). 직접 값 572종 + 진화 체인 전파로 1,055종 커버.
- `evolution_edges.csv`: 진화 관계 489엣지 (parent_key → child_key).
- `ability_type_modifiers.csv`: 방어 시 특성에 의한 타입 피해 배율 17행
  (무효 0 · 반감 0.5 · 증폭 1.25). PokeAPI ability identifier 기준 —
  `pokemon_master_corrected_with_abilities.csv`의 `Abilities` 컬럼과 조인.
- `base_stat_changes_gen7plus.csv`: 우리 6세대 CSV와 현행 종족값이 다른 26종 35항목
  (7세대 상향 25종 + 크레세리아 9세대 하향). 교차 검증 실측 결과.

species_key는 pokerogue SpeciesId(예: MR_MIME) 형식이다. 이름 매칭 시
공백·마침표·하이픈 제거 + ♀/♂ → F/M 정규화로 우리 Name과 연결한다.
