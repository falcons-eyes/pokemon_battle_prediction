"""Application entry point: python -m pokemon_battle_app.main"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

from .backend import PokemonBattleService
from .gui import BattleWindow


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="포켓몬 승부 예측 PyQt 애플리케이션")
    parser.add_argument("--model", type=Path, help="다른 joblib 모델 번들 경로")
    parser.add_argument("--smoke-test", action="store_true", help="창을 생성하고 예측한 뒤 바로 종료")
    parser.add_argument("--screenshot", type=Path, help="GUI 스크린샷을 저장하고 종료")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Poké Lab Battle Analyzer")
    service = PokemonBattleService(args.model)
    window = BattleWindow(service)

    if args.smoke_test:
        app.processEvents()
        result = window.last_prediction
        if result is None:
            raise RuntimeError("초기 예측이 생성되지 않았습니다.")
        print(
            f"SMOKE OK: {result.first.name_ko} {result.first_probability:.4f} / "
            f"{result.second.name_ko} {result.second_probability:.4f}"
        )
        window.close()
        return 0

    if args.screenshot:
        destination = args.screenshot.expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        window.show()
        def save_and_quit() -> None:
            window.grab().save(str(destination), "PNG")
            print(f"스크린샷 저장: {destination}")
            app.quit()
        QTimer.singleShot(900, save_and_quit)
        return app.exec()

    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
