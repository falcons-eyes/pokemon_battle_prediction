"""Poké Lab 앱의 조작 흐름을 프레임 캡처해 README용 애니메이션 GIF를 만든다.

실행:
    QT_QPA_PLATFORM=offscreen uv run python scripts/capture_app_demo.py

시나리오: 기본 대진 → 리자몽/거북왕 선택 → BATTLE START(확률 바 애니메이션)
→ ⇄ 위치 교환으로 대칭 확인. 결과는 docs/screenshots/app_demo.gif.
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

from PIL import Image
from PyQt6.QtCore import QBuffer
from PyQt6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pokemon_battle_app.backend import PokemonBattleService  # noqa: E402
from pokemon_battle_app.gui import BattleWindow  # noqa: E402

OUTPUT = ROOT / "docs" / "screenshots" / "app_demo.gif"
TARGET_WIDTH = 880


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    service = PokemonBattleService()
    window = BattleWindow(service)
    window.show()

    frames: list[Image.Image] = []
    durations: list[int] = []

    def pump(milliseconds: int) -> None:
        deadline = time.monotonic() + milliseconds / 1000
        while time.monotonic() < deadline:
            app.processEvents()

    def grab(duration_ms: int) -> None:
        pump(30)
        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.ReadWrite)
        window.grab().save(buffer, "PNG")
        image = Image.open(io.BytesIO(bytes(buffer.data()))).convert("RGB")
        ratio = TARGET_WIDTH / image.width
        image = image.resize((TARGET_WIDTH, int(image.height * ratio)), Image.LANCZOS)
        frames.append(image)
        durations.append(duration_ms)

    def capture_animation(total_ms: int, step_ms: int) -> None:
        elapsed = 0
        while elapsed < total_ms:
            pump(step_ms)
            grab(step_ms)
            elapsed += step_ms

    # 1) 실행 직후 기본 대진 (텅구리 vs 또가스)
    pump(250)
    grab(1400)
    grab(900)

    # 2) 리자몽 vs 거북왕 선택 — 카드가 갱신되고 "대결 준비" 상태가 된다
    window.first_combo.setCurrentIndex(window._index_for_name(window.first_combo, "리자몽"))
    pump(80)
    grab(900)
    window.second_combo.setCurrentIndex(window._index_for_name(window.second_combo, "거북왕"))
    pump(80)
    grab(1100)

    # 3) BATTLE START — 확률 바 애니메이션(650ms)을 프레임으로 담는다
    window.predict_button.click()
    capture_animation(720, 60)
    grab(1600)
    grab(1200)

    # 4) ⇄ 위치 교환 — 순서를 바꿔도 대칭 확률
    window.swap_button.click()
    capture_animation(720, 60)
    grab(1700)
    grab(1400)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    quantized = [frame.quantize(colors=128, dither=Image.Dither.NONE) for frame in frames]
    quantized[0].save(
        OUTPUT,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"저장: {OUTPUT.relative_to(ROOT)} · 프레임 {len(frames)}개 · {OUTPUT.stat().st_size / 1e6:.2f}MB")
    window.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
