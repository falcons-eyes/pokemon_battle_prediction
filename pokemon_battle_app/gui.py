"""PyQt6 user interface for the local Pokemon battle predictor."""

from __future__ import annotations

from html import escape

from PyQt6.QtCore import QEasingCurve, Qt, QVariantAnimation
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QCompleter,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .backend import BattlePrediction, PokemonBattleService, PokemonView, STAT_COLUMNS


TYPE_COLORS = {
    "Normal": "#a8a878", "Fire": "#f08030", "Water": "#6890f0",
    "Electric": "#f8d030", "Grass": "#78c850", "Ice": "#98d8d8",
    "Fighting": "#c03028", "Poison": "#a040a0", "Ground": "#e0c068",
    "Flying": "#a890f0", "Psychic": "#f85888", "Bug": "#a8b820",
    "Rock": "#b8a038", "Ghost": "#705898", "Dragon": "#7038f8",
    "Dark": "#705848", "Steel": "#b8b8d0", "Fairy": "#ee99ac",
}
STAT_LABELS = {
    "HP": "HP", "Attack": "공격", "Defense": "방어",
    "Sp. Atk": "특공", "Sp. Def": "특방", "Speed": "스피드",
}


class ProbabilityBar(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._value = 0.5
        self._first_name = "A"
        self._second_name = "B"
        self.setMinimumHeight(54)
        self.animation = QVariantAnimation(self)
        self.animation.setDuration(650)
        self.animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.animation.valueChanged.connect(self._on_value)

    def _on_value(self, value) -> None:
        self._value = float(value)
        self.update()

    def set_result(self, probability: float, first_name: str, second_name: str, animate=True) -> None:
        self._first_name, self._second_name = first_name, second_name
        if not animate:
            self._value = probability
            self.update()
            return
        self.animation.stop()
        self.animation.setStartValue(self._value)
        self.animation.setEndValue(probability)
        self.animation.start()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(1, 1, -1, -1)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#df4058"))
        painter.drawRoundedRect(rect, 12, 12)
        first_width = int(rect.width() * self._value)
        left = rect.adjusted(0, 0, -(rect.width() - first_width), 0)
        painter.setBrush(QColor("#36a9e1"))
        painter.drawRoundedRect(left, 12, 12)
        painter.setPen(QPen(QColor("#fff5c3"), 2))
        painter.drawLine(rect.left() + first_width, rect.top() + 4, rect.left() + first_width, rect.bottom() - 4)
        painter.setFont(QFont("Arial", 11, QFont.Weight.Bold))
        painter.setPen(QColor("white"))
        painter.drawText(rect.adjusted(14, 0, -14, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                         f"{self._first_name}  {self._value:.1%}")
        painter.drawText(rect.adjusted(14, 0, -14, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                         f"{1-self._value:.1%}  {self._second_name}")


class PokemonCard(QFrame):
    def __init__(self, side: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("pokemonCard")
        self.setMinimumWidth(330)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 15, 18, 15)
        layout.setSpacing(7)

        self.side_label = QLabel(f"PLAYER {side}")
        self.side_label.setObjectName("eyebrow")
        self.name_label = QLabel("—")
        self.name_label.setObjectName("pokemonName")
        self.name_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.english_label = QLabel("—")
        self.english_label.setObjectName("muted")
        self.english_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumHeight(185)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.type_row = QHBoxLayout()
        self.type_row.addStretch()
        self.type_labels = [QLabel(), QLabel()]
        for label in self.type_labels:
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setFixedHeight(25)
            self.type_row.addWidget(label)
        self.type_row.addStretch()

        layout.addWidget(self.side_label)
        layout.addWidget(self.name_label)
        layout.addWidget(self.english_label)
        layout.addWidget(self.image_label, 1)
        layout.addLayout(self.type_row)

        stat_frame = QFrame()
        stat_frame.setObjectName("statFrame")
        grid = QGridLayout(stat_frame)
        grid.setContentsMargins(10, 7, 10, 7)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(3)
        self.stat_values: dict[str, QLabel] = {}
        for index, stat in enumerate(STAT_COLUMNS):
            row, col = divmod(index, 3)
            cell = QHBoxLayout()
            name = QLabel(STAT_LABELS[stat])
            name.setObjectName("statName")
            value = QLabel("—")
            value.setObjectName("statValue")
            value.setAlignment(Qt.AlignmentFlag.AlignRight)
            self.stat_values[stat] = value
            cell.addWidget(name)
            cell.addStretch()
            cell.addWidget(value)
            grid.addLayout(cell, row, col)
        layout.addWidget(stat_frame)
        self.ability_label = QLabel("특성  —")
        self.ability_label.setObjectName("muted")
        self.ability_label.setWordWrap(True)
        self.ability_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.ability_label)

    def set_pokemon(self, pokemon: PokemonView) -> None:
        self.name_label.setText(pokemon.name_ko)
        self.english_label.setText(f"{pokemon.name_en.upper()} · DATA ID {pokemon.id:03d}")
        if pokemon.image_path:
            pixmap = QPixmap(str(pokemon.image_path))
            self.image_label.setPixmap(pixmap.scaled(
                230, 190, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            ))
        else:
            self.image_label.setText("NO IMAGE")
        for index, label in enumerate(self.type_labels):
            if index < len(pokemon.types):
                poke_type = pokemon.types[index]
                label.setText(f"  {poke_type.upper()}  ")
                color = TYPE_COLORS.get(poke_type, "#718096")
                label.setStyleSheet(
                    f"background:{color}; color:#101625; border:2px solid #101625; "
                    "border-radius:8px; font-weight:900; padding:2px 7px;"
                )
                label.show()
            else:
                label.hide()
        for stat, label in self.stat_values.items():
            label.setText(str(int(pokemon.stats[stat])))
        abilities = " · ".join(pokemon.abilities_ko or pokemon.abilities) or "정보 없음"
        self.ability_label.setText(f"특성 후보  {abilities}")


class BattleWindow(QMainWindow):
    def __init__(self, service: PokemonBattleService) -> None:
        super().__init__()
        self.service = service
        self.last_prediction: BattlePrediction | None = None
        self.setWindowTitle("Poké Lab — 포켓몬 승부 예측")
        self.resize(1240, 900)
        self.setMinimumSize(1040, 760)
        self._build_ui()
        self._apply_style()
        self._populate_choices()
        self._set_defaults()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        page = QVBoxLayout(root)
        page.setContentsMargins(24, 20, 24, 22)
        page.setSpacing(12)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        eyebrow = QLabel("COMBAT MODEL / TYPE-AWARE / LOCAL")
        eyebrow.setObjectName("eyebrow")
        title = QLabel("POKÉ LAB  //  BATTLE ANALYZER")
        title.setObjectName("title")
        title_box.addWidget(eyebrow)
        title_box.addWidget(title)
        header.addLayout(title_box)
        header.addStretch()
        status = QLabel(f"● MODEL READY  ·  {len(self.service.choices())} POKÉMON")
        status.setObjectName("status")
        header.addWidget(status)
        page.addLayout(header)

        selector_frame = QFrame()
        selector_frame.setObjectName("selectorFrame")
        selector = QHBoxLayout(selector_frame)
        selector.setContentsMargins(15, 12, 15, 12)
        self.first_combo = self._make_combo("PLAYER A를 선택하세요")
        self.second_combo = self._make_combo("PLAYER B를 선택하세요")
        self.swap_button = QPushButton("⇄  위치 교환")
        self.swap_button.setObjectName("secondaryButton")
        self.swap_button.clicked.connect(self.swap_players)
        selector.addWidget(QLabel("A"))
        selector.addWidget(self.first_combo, 1)
        selector.addWidget(self.swap_button)
        selector.addWidget(QLabel("B"))
        selector.addWidget(self.second_combo, 1)
        page.addWidget(selector_frame)

        arena = QHBoxLayout()
        arena.setSpacing(14)
        self.first_card = PokemonCard("A")
        self.second_card = PokemonCard("B")
        center = QFrame()
        center.setObjectName("versusFrame")
        center.setFixedWidth(200)
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(12, 16, 12, 16)
        center_layout.addStretch()
        versus = QLabel("VS")
        versus.setObjectName("versus")
        versus.setAlignment(Qt.AlignmentFlag.AlignCenter)
        center_layout.addWidget(versus)
        self.winner_label = QLabel("대결 준비")
        self.winner_label.setObjectName("winner")
        self.winner_label.setWordWrap(True)
        self.winner_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        center_layout.addWidget(self.winner_label)
        self.predict_button = QPushButton("BATTLE START")
        self.predict_button.setObjectName("battleButton")
        self.predict_button.clicked.connect(self.run_prediction)
        center_layout.addWidget(self.predict_button)
        center_layout.addStretch()
        arena.addWidget(self.first_card, 1)
        arena.addWidget(center)
        arena.addWidget(self.second_card, 1)
        page.addLayout(arena, 5)

        self.probability_bar = ProbabilityBar()
        page.addWidget(self.probability_bar)

        self.tabs = QTabWidget()
        self.tabs.setMinimumHeight(190)
        self.summary_browser = self._make_browser()
        self.evidence_browser = self._make_browser()
        self.warning_browser = self._make_browser()
        self.tabs.addTab(self.summary_browser, "승부 요약")
        self.tabs.addTab(self.evidence_browser, "판단 근거")
        self.tabs.addTab(self.warning_browser, "해석 주의")
        page.addWidget(self.tabs, 3)

        self.first_combo.currentIndexChanged.connect(self._selection_changed)
        self.second_combo.currentIndexChanged.connect(self._selection_changed)

    def _make_combo(self, placeholder: str) -> QComboBox:
        combo = QComboBox()
        combo.setEditable(True)
        combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        combo.setPlaceholderText(placeholder)
        combo.setMaxVisibleItems(14)
        return combo

    @staticmethod
    def _make_browser() -> QTextBrowser:
        browser = QTextBrowser()
        browser.setOpenExternalLinks(False)
        return browser

    def _populate_choices(self) -> None:
        choices = self.service.choices()
        for combo in (self.first_combo, self.second_combo):
            combo.blockSignals(True)
            combo.clear()
            for pokemon in choices:
                combo.addItem(pokemon.display_name, pokemon.id)
            completer = QCompleter([p.display_name for p in choices], combo)
            completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
            completer.setFilterMode(Qt.MatchFlag.MatchContains)
            combo.setCompleter(completer)
            combo.blockSignals(False)

    def _index_for_name(self, combo: QComboBox, name: str) -> int:
        pokemon = self.service.find(name)
        return combo.findData(pokemon.id)

    def _set_defaults(self) -> None:
        self.first_combo.setCurrentIndex(self._index_for_name(self.first_combo, "텅구리"))
        self.second_combo.setCurrentIndex(self._index_for_name(self.second_combo, "또가스"))
        self._selection_changed()
        self.run_prediction()

    def _selected(self, combo: QComboBox) -> PokemonView | None:
        pokemon_id = combo.currentData()
        return self.service.pokemon(pokemon_id) if pokemon_id is not None else None

    def _selection_changed(self) -> None:
        first, second = self._selected(self.first_combo), self._selected(self.second_combo)
        if first:
            self.first_card.set_pokemon(first)
        if second:
            self.second_card.set_pokemon(second)
        self.winner_label.setText("대결 준비")

    def swap_players(self) -> None:
        first_id, second_id = self.first_combo.currentData(), self.second_combo.currentData()
        if first_id is None or second_id is None:
            return
        self.first_combo.setCurrentIndex(self.first_combo.findData(second_id))
        self.second_combo.setCurrentIndex(self.second_combo.findData(first_id))
        self.run_prediction()

    def run_prediction(self) -> None:
        first, second = self._selected(self.first_combo), self._selected(self.second_combo)
        if not first or not second:
            return
        try:
            prediction = self.service.predict(first.id, second.id)
        except Exception as exc:
            QMessageBox.critical(self, "예측 오류", str(exc))
            return
        self.last_prediction = prediction
        self._render_prediction(prediction)

    def _render_prediction(self, result: BattlePrediction) -> None:
        self.probability_bar.set_result(
            result.first_probability, result.first.name_ko, result.second.name_ko
        )
        winner = result.winner
        if winner is None:
            self.winner_label.setText("무승부\n50 : 50")
        else:
            win_probability = max(result.first_probability, result.second_probability)
            self.winner_label.setText(f"WINNER\n{winner.name_ko}\n{win_probability:.1%}")

        direct = (
            f"직접 대전 기록 {result.direct_battles}건 · "
            f"{result.first.name_ko} {result.direct_first_wins}승 / "
            f"{result.second.name_ko} {result.direct_second_wins}승"
            if result.direct_battles else "combat 데이터에 두 포켓몬의 직접 대전 기록이 없습니다."
        )
        self.summary_browser.setHtml(f"""
            <h3>{escape(result.first.name_ko)} <span style='color:#36a9e1'>{result.first_probability:.1%}</span>
            &nbsp; vs &nbsp; {escape(result.second.name_ko)} <span style='color:#df4058'>{result.second_probability:.1%}</span></h3>
            <p>{escape(direct)}</p>
            <p>타입 최대 배율: {escape(result.first.name_ko)} ×{result.type_effect_first:g} / 
            {escape(result.second.name_ko)} ×{result.type_effect_second:g}</p>
            <p style='color:#8291ac'>사용 모델: {escape(result.model_name)} · 대칭 평균 확률 {result.raw_first_probability:.1%}</p>
        """)

        rows = []
        for item in result.evidence[:7]:
            direction = result.first.name_ko if item.probability_points > 0 else result.second.name_ko
            color = "#36a9e1" if item.probability_points > 0 else "#df4058"
            rows.append(
                f"<tr><td>{escape(item.label)}</td><td>{item.value:+.2f}</td>"
                f"<td style='color:{color}'>{escape(direction)} 쪽 {abs(item.probability_points):.2f}%p</td></tr>"
            )
        self.evidence_browser.setHtml(
            "<h3>한 변수씩 중립화했을 때의 국소 확률 변화</h3>"
            "<table cellspacing='7'><tr><th align='left'>요인</th><th>차이값</th><th align='left'>영향 방향</th></tr>"
            + "".join(rows) + "</table>"
            "<p style='color:#8291ac'>각 값은 인과효과가 아니라 현재 매치업 주변에서의 모델 민감도입니다.</p>"
        )
        warning_items = "".join(f"<li>{escape(text)}</li>" for text in result.warnings)
        ability_note = (
            f"특성 후보 반영 타입 배율: {result.first.name_ko} ×{result.ability_type_effect_first:g} / "
            f"{result.second.name_ko} ×{result.ability_type_effect_second:g}"
        )
        self.warning_browser.setHtml(
            f"<h3>도메인 해석 체크</h3><p>{escape(ability_note)}</p><ul>{warning_items}</ul>"
        )

    def _apply_style(self) -> None:
        self.setStyleSheet("""
            QWidget#root { background: #0b1020; color: #f5f0dc; }
            QWidget { font-family: 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif; font-size: 13px; }
            QLabel#title { color: #f8d445; font-size: 25px; font-weight: 900; letter-spacing: 1px; }
            QLabel#eyebrow { color: #55d6be; font-size: 11px; font-weight: 800; letter-spacing: 2px; }
            QLabel#status { color: #55d6be; background: #111a30; border: 1px solid #28405f; border-radius: 12px; padding: 8px 13px; font-weight: 700; }
            QFrame#selectorFrame, QFrame#pokemonCard, QFrame#versusFrame { background: #131c31; border: 2px solid #263b5a; border-radius: 14px; }
            QFrame#pokemonCard { border-bottom: 5px solid #f8d445; }
            QLabel#pokemonName { font-size: 24px; font-weight: 900; color: #ffffff; }
            QLabel#muted { color: #91a0ba; font-size: 12px; }
            QFrame#statFrame { background: #0e1628; border: 1px solid #263b5a; border-radius: 9px; }
            QLabel#statName { color: #91a0ba; font-size: 11px; }
            QLabel#statValue { color: #f8d445; font-size: 14px; font-weight: 900; }
            QLabel#versus { color: #f8d445; font-size: 56px; font-weight: 1000; font-style: italic; }
            QLabel#winner { color: white; font-size: 18px; font-weight: 900; padding: 8px; }
            QComboBox { background: #0e1628; color: white; border: 2px solid #31496b; border-radius: 8px; padding: 8px 10px; min-height: 20px; }
            QComboBox:focus { border-color: #f8d445; }
            QComboBox QAbstractItemView { background: #121b2f; color: white; selection-background-color: #2b73a7; border: 1px solid #31496b; }
            QPushButton#battleButton { color: #111625; background: #f8d445; border: 0; border-bottom: 4px solid #b89416; border-radius: 9px; padding: 13px 12px; font-weight: 1000; }
            QPushButton#battleButton:hover { background: #ffe66c; }
            QPushButton#battleButton:pressed { border-bottom: 1px solid #b89416; padding-top: 16px; }
            QPushButton#secondaryButton { color: #e8edf8; background: #1a2942; border: 1px solid #3b5579; border-radius: 8px; padding: 8px 13px; font-weight: 800; }
            QTabWidget::pane { background: #111a2d; border: 1px solid #2a3d5c; border-radius: 8px; top: -1px; }
            QTabBar::tab { color: #91a0ba; background: #0d1526; padding: 8px 18px; border: 1px solid #263b5a; }
            QTabBar::tab:selected { color: #101625; background: #f8d445; font-weight: 900; }
            QTextBrowser { color: #dfe6f3; background: transparent; border: 0; padding: 6px; }
            QScrollBar:vertical { background: #0e1628; width: 10px; }
            QScrollBar::handle:vertical { background: #31496b; border-radius: 5px; }
        """)
