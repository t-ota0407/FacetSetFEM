"""メッシュのページ（読み込みの概要）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QLabel, QPlainTextEdit

from ...i18n import tr
from ..summary import mesh_summary
from .base import ScrollPage

if TYPE_CHECKING:
    from ..main_window import MainWindow


class MeshPage(ScrollPage):
    """メッシュの概要（SPEC §6.2 の手順 1 の読み込みレポート）。"""

    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        layout = self.body_layout
        layout.addWidget(QLabel("<b>" + tr("Mesh") + "</b>"))
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        layout.addWidget(self.text)

    def reload(self) -> None:
        if self.window.session.mesh is None:
            self.text.setPlainText(tr("(no model is open)"))
        else:
            self.text.setPlainText(mesh_summary(self.window.session))
