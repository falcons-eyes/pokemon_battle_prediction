# Pokemon data sources

Accessed on 2026-08-12.

- `Pokemon.csv`: Original English-name dataset from the University of Arizona course site.
  - Source: http://www2.cs.arizona.edu/classes/cs120/fall17/ASSIGNMENTS/assg02/Pokemon.csv
- `pokemon_names_by_country.wikitext`: Raw table source fetched through the Fandom MediaWiki API.
  - Page: https://pokemon.fandom.com/ko/wiki/국가별_포켓몬_이름_목록
- `pokemon_names_by_country.csv`: Parsed country/language name table derived from the Wikitext source.
- `pokemon_with_korean_names.csv`: `Pokemon.csv` joined with the Korean name column by National Pokédex number.
- `pokemonkorea_pokedex.html`: Raw HTML saved from the Pokémon Korea Pokédex page.
  - Source: https://www.pokemonkorea.co.kr/pokedex
- `pokemonkorea_pokedex_images.csv`: Pokémon Korea list metadata, including Pokédex number, Korean form name, and original image URL.
- `pokemon_images/`: Locally downloaded Pokémon Korea image files used by the notebook.
- `pokemon_with_korean_names_and_images.csv`: Final 800-row dataset with Korean names, form labels, and notebook-relative local image paths.
- `pokemon_analysis_ready.csv`: Analysis-ready 800-row dataset containing all original fields plus 22 derived variables for type, form, stat allocation, percentile, and strategy comparisons.
- `kaggle_pokedex_pokemon_data/`: Kaggle battle-prediction dataset with 38,054 recorded matchups and 697 Pokémon attribute rows. See its local `README.md` before modeling.

The notebook `../poketmon.ipynb` downloads, parses, joins, validates, and saves these files.

Pokémon Korea does not expose separate list images for the three additional size variants of Pumpkaboo and Gourgeist in this dataset. Those six rows reuse the corresponding species' official base image.
