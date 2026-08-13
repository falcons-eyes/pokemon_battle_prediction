from pathlib import Path

import pytest

from pokemon_battle_app.backend import PokemonBattleService


@pytest.fixture(scope="module")
def service():
    return PokemonBattleService()


def test_assets_and_choices_load(service):
    assert len(service.choices()) == 697
    pikachu = service.find("피카츄")
    assert pikachu.name_en == "Pikachu"
    assert isinstance(pikachu.image_path, Path)
    assert pikachu.image_path.exists()


def test_prediction_is_position_invariant(service):
    marowak = service.find("텅구리")
    koffing = service.find("또가스")
    ab = service.predict(marowak.id, koffing.id)
    ba = service.predict(koffing.id, marowak.id)
    assert ab.first_probability == pytest.approx(ba.second_probability, abs=1e-12)
    assert ab.second_probability == pytest.approx(ba.first_probability, abs=1e-12)
    assert ab.winner_id == ba.winner_id


def test_same_pokemon_is_even(service):
    pikachu = service.find("Pikachu")
    prediction = service.predict(pikachu.id, pikachu.id)
    assert prediction.first_probability == 0.5
    assert prediction.second_probability == 0.5
    assert prediction.winner is None


def test_possible_ability_immunity_is_explained(service):
    prediction = service.predict(service.find("텅구리").id, service.find("또가스").id)
    assert any("무효" in message and "Ground" in message for message in prediction.warnings)
