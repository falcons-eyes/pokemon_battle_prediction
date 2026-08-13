# Kaggle Pokédex Pokémon Data

Downloaded with `kagglehub` from:

- Dataset: `lmno3418/pokedex-pokemon-data`
- Local directory: `lessons/day6/data/kaggle_pokedex_pokemon_data`
- Downloaded on: 2026-08-12

## Reproducible download

```python
from pathlib import Path
import kagglehub

output_dir = Path("lessons/day6/data/kaggle_pokedex_pokemon_data").resolve()
path = kagglehub.dataset_download(
    "lmno3418/pokedex-pokemon-data",
    output_dir=str(output_dir),
)
print("Path to dataset files:", path)
```

## Files

| File | Shape / size | Purpose |
|---|---:|---|
| `final_pokemon.csv` | 697 × 16 | Pokémon attributes including stats, height, weight, and base experience |
| `final_combats.csv` | 38,054 × 3 | First Pokémon, second Pokémon, and winner IDs |
| `train.csv` | 38,054 × 31 | Human-readable joined battle features |
| `train2.csv` | 38,054 × 29 | Numerically encoded joined features |
| `train3.csv` | 38,054 × 13 | Difference features with Pokémon IDs |
| `train4.csv` | 38,054 × 11 | Difference features with binary winner label |
| `pokemon_RandomForest_model.pkl` | about 85 MB | Publisher-provided pickle model; do not load unless the source is trusted |

## Target definition

In `train4.csv`:

- `Winner = 1`: the first Pokémon won.
- `Winner = 0`: the second Pokémon won.
- Class counts: 17,916 first wins and 20,138 second wins.

## Modeling cautions

- `final_combats.csv` contains 1,516 exact duplicate rows.
- There are 2,768 repeated unordered matchup groups, containing 5,682 rows.
- 77 matchup groups have conflicting observed winners.
- Split data by unordered Pokémon pair, not only by random row, to reduce train/test leakage.
- Validate the model using a pipeline fitted only on the training fold.
- Python pickle files can execute code while loading. The included `.pkl` was not opened or executed.
