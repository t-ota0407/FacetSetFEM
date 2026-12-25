"""領域のページ（導電率と名前）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QFormLayout, QGroupBox, QLabel, QLineEdit, QPushButton, QVBoxLayout

from ...i18n import tr
from ..state import TISSUE_HINTS
from ..widgets import MixedValueSpinBox
from .base import ScrollPage

if TYPE_CHECKING:
    from ..main_window import MainWindow

#: 複数の領域を選んだとき、見出しに PID を並べる上限（それ以上は「ほか n」）
MAX_LISTED_PIDS = 12


class RegionPage(ScrollPage):
    """領域（PID）への σ 割り当て（SPEC §6.2 の手順 2）。"""

    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        #: 編集している領域。ツリーで複数選ぶと 2 つ以上になり、σ をまとめて入れられる
        self.pids: list[int] = []

        layout = self.body_layout
        layout.addWidget(QLabel("<b>" + tr("Region") + "</b>"))
        form = QFormLayout()
        self.pid_label = QLabel("-")
        self.pid_label.setWordWrap(True)
        self.name_edit = QLineEdit()
        self.sigma_spin = MixedValueSpinBox()
        self.sigma_spin.setDecimals(6)
        self.sigma_spin.setRange(0.0, 1000.0)
        self.sigma_spin.setSingleStep(0.01)
        self.sigma_spin.setSuffix(" S/m")
        # σ = 0 は未設定を表す（Session.open_mesh）。「0 S/m」と出すと入れた値に見える
        self.sigma_spin.set_floor_text(tr("not set"))
        form.addRow("PID", self.pid_label)
        form.addRow(tr("Name"), self.name_edit)
        form.addRow(tr("Conductivity σ"), self.sigma_spin)
        layout.addLayout(form)
        hint = QLabel(tr("Ctrl / Shift + click in the tree to set σ for several regions at once."))
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #666;")
        layout.addWidget(hint)

        hints = QGroupBox(tr("Typical tissue conductivities [S/m]"))
        hints_layout = QVBoxLayout(hints)
        for name, value in TISSUE_HINTS.items():
            button = QPushButton(f"{name}: {value}")
            button.clicked.connect(
                lambda _checked=False, n=name, v=value: self._apply_hint(n, v)
            )
            hints_layout.addWidget(button)
        layout.addWidget(hints)
        layout.addStretch(1)

        self.name_edit.editingFinished.connect(self._commit)
        self.sigma_spin.valueChanged.connect(self._commit)

    @property
    def pid(self) -> int | None:
        """1 つだけ選んでいるときの PID（複数・未選択なら None）。"""
        return self.pids[0] if len(self.pids) == 1 else None

    def bind(self, pids: int | list[int]) -> None:
        """編集する領域を決める。複数なら σ をまとめて入れる。

        - σ がそろっていればその値を、ばらばらなら「値がそろっていません」を出す。
          入れた値は選んだ全部に入る
        - **名前は複数選択の間は変えられない。** 名前は領域を見分けるためのもので、
          まとめて同じにすると区別がつかなくなる（組織の目安のボタンは例外。同じ組織を
          まとめて選ぶ使い方なので、名前もそろえてよい）
        """
        pids = [pids] if isinstance(pids, int) else list(pids)
        self.pids = []  # コミットを抑えてから値を入れる
        session = self.window.session
        many = len(pids) > 1
        if many:
            shown = ", ".join(str(p) for p in pids[:MAX_LISTED_PIDS])
            more = (
                tr(" and {n} more", n=len(pids) - MAX_LISTED_PIDS)
                if len(pids) > MAX_LISTED_PIDS
                else ""
            )
            self.pid_label.setText(
                tr("{n} regions selected ({pids}{more})", n=len(pids), pids=shown, more=more)
            )
        else:
            self.pid_label.setText(str(pids[0]) if pids else "-")
        self.name_edit.setEnabled(not many)
        self.name_edit.setPlaceholderText(tr("(cannot change with several selected)") if many else "")
        self.name_edit.setText("" if many or not pids else session.region_name(pids[0]))
        sigmas = {session.conductivity_of(p) for p in pids}
        if len(sigmas) == 1:
            self.sigma_spin.set_value(sigmas.pop())
        elif sigmas:
            self.sigma_spin.set_mixed()
        self.pids = pids

    def _apply_hint(self, name: str, value: float) -> None:
        if not self.pids:
            return
        # 欄を書き直すのはボタンのときだけ（打っている途中に書き直すと文字が消える）
        self.sigma_spin.set_value(value)
        if self.pid is not None:
            self.name_edit.setText(name)
        self._set(value, name)

    def _commit(self) -> None:
        if not self.pids:
            return
        value = self.sigma_spin.value()
        if value < self.sigma_spin.floor:
            return  # 「値がそろっていません」のまま。何も入れない
        # 複数選択では名前を変えない（欄は空で押せない）
        self._set(value, self.name_edit.text() if self.pid is not None else None)

    def _set(self, sigma: float, name: str | None) -> None:
        """選んだ全部に σ（と名前）を入れる。まとめて 1 手で戻せる。"""
        label = ", ".join(str(p) for p in self.pids)
        self.window.checkpoint(tr("Change settings of region {pids}", pids=label))
        for pid in self.pids:
            self.window.session.set_conductivity(pid, sigma, name)
        self.window.refresh_tree()
