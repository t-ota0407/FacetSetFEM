"""結果のページ（表示する量・断面・流線・統計）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
)

from ...i18n import N_, tr
from ..fields import DEFAULT_RESULT_FIELD, NODAL_VALUE_WARNING, SHAPE_FIELD, field_by_key
from ..summary import STALE_COLOR, result_summary, stale_result_message
from .base import ScrollPage

if TYPE_CHECKING:
    from ..main_window import MainWindow

COLORMAPS = ["viridis", "plasma", "coolwarm", "turbo", "gray"]

#: 稜線・節点を既定で出す上限（表示する三角形の枚数）。
#:
#: これを超えると線が潰れて灰色の塊になり、形が**かえって見えなくなる**。
#: 実測で頭部モデルの外表面は 87,812 面。手動で入れることは妨げない
EDGE_LIMIT = 30_000

#: 結果ページのボタンの文言。形状表示と、その前に見ていた結果の表示を行き来する
SHOW_SHAPE_LABEL = N_("Back to shape view")

SHOW_RESULT_LABEL = N_("Back to result view")

#: 3D ビューの表示モード（表示名, 内部名）
VIEW_MODES = [
    (N_("Whole body"), "volume"),
    (N_("Slice"), "slice"),
    (N_("Clip"), "clip"),
    (N_("Isosurface"), "isosurface"),
]


class ResultPage(ScrollPage):
    """結果の表示設定（SPEC §6.2 の手順 6）。"""

    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        self._loading = False
        #: 稜線の既定を決めたときのモデル（開き直したときだけ入れ直す）
        self._mesh_key = None
        #: 「形状表示に戻す」を押す前の見方（表示量・表示モード・流線）。
        #: 覚えている間はボタンが「結果の表示に戻す」になる
        self._saved_view: dict | None = None

        layout = self.body_layout
        layout.addWidget(QLabel("<b>" + tr("Display") + "</b>"))
        # 結果を出したときから条件が変わっていたら、ページの先頭で知らせる
        self.stale_label = QLabel("")
        self.stale_label.setWordWrap(True)
        self.stale_label.setStyleSheet(
            f"color: {STALE_COLOR}; background: #fff3e6; border: 1px solid {STALE_COLOR};"
            " padding: 6px;"
        )
        self.stale_label.setVisible(False)
        layout.addWidget(self.stale_label)
        form = QFormLayout()
        self.field = QComboBox()
        self.mode = QComboBox()
        for label, key in VIEW_MODES:
            self.mode.addItem(tr(label), key)
        self.cmap = QComboBox()
        self.cmap.addItems(COLORMAPS)
        form.addRow(tr("Quantity"), self.field)
        form.addRow(tr("View mode"), self.mode)
        form.addRow(tr("Colour map"), self.cmap)
        layout.addLayout(form)

        self.shape_button = QPushButton(tr(SHOW_SHAPE_LABEL))
        self.shape_button.clicked.connect(self.toggle_shape)
        layout.addWidget(self.shape_button)

        self.fit_range = QCheckBox(tr("Fit the colour range to the shown regions"))
        self.edges = QCheckBox(tr("Show element edges"))
        self.nodes = QCheckBox(tr("Show nodes"))
        self.nodes.setToolTip(
            tr("Draws nodes as points. On fine meshes they merge, so zoom in.")
        )
        layout.addWidget(self.fit_range)
        layout.addWidget(self.edges)
        layout.addWidget(self.nodes)

        slice_box = self.slice_box = QGroupBox(tr("Slice / clip"))
        slice_layout = QVBoxLayout(slice_box)
        self.slice_normal = QComboBox()
        self.slice_normal.addItems(["x", "y", "z"])
        self.slice_position = QSlider(Qt.Orientation.Horizontal)
        self.slice_position.setRange(0, 100)
        self.slice_position.setValue(50)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("Normal")))
        row.addWidget(self.slice_normal)
        slice_layout.addLayout(row)
        slice_layout.addWidget(QLabel(tr("Position")))
        slice_layout.addWidget(self.slice_position)
        layout.addWidget(slice_box)

        iso_box = self.iso_box = QGroupBox(tr("Isosurface"))
        iso_layout = QVBoxLayout(iso_box)
        self.iso_level = QSlider(Qt.Orientation.Horizontal)
        self.iso_level.setRange(0, 100)
        self.iso_level.setValue(50)
        iso_layout.addWidget(QLabel(tr("Threshold (fraction of the value range)")))
        iso_layout.addWidget(self.iso_level)
        # 等値面を出している間だけ、しきい値の実際の値を出す。以前はステータスバーに
        # 出していて、全体表示に戻しても次のメッセージまで残っていた
        self.iso_value = QLabel("")
        iso_layout.addWidget(self.iso_value)
        layout.addWidget(iso_box)

        stream_box = self.stream_box = QGroupBox(tr("Streamlines"))
        stream_layout = QVBoxLayout(stream_box)
        self.streamlines = QCheckBox(tr("Overlay current streamlines"))
        self.n_seeds = QSpinBox()
        self.n_seeds.setRange(1, 500)
        self.n_seeds.setValue(24)
        stream_layout.addWidget(self.streamlines)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("Count")))
        row.addWidget(self.n_seeds)
        stream_layout.addLayout(row)
        layout.addWidget(stream_box)

        self.note = QLabel(tr(NODAL_VALUE_WARNING))
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: #a05000;")
        layout.addWidget(self.note)

        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        layout.addWidget(self.summary, stretch=1)

        for widget in (self.field, self.mode, self.cmap, self.slice_normal):
            widget.currentTextChanged.connect(self._refresh)
        self.edges.toggled.connect(self._refresh)
        self.nodes.toggled.connect(self._refresh)
        self.fit_range.toggled.connect(self._refresh)
        self.streamlines.toggled.connect(self._refresh)
        self.slice_position.valueChanged.connect(self._refresh)
        self.iso_level.valueChanged.connect(self._refresh)
        self.n_seeds.valueChanged.connect(self._refresh)
        # 形状表示の間に見方を自分で選び直したら、覚えていた見方は捨てる
        # （もう別の見方に移っている）。稜線やカラーマップは見方に含めない
        self.field.currentIndexChanged.connect(self._forget_saved_view)
        self.mode.currentIndexChanged.connect(self._forget_saved_view)
        # 断面・クリップを選んだとき、法線を変えたときは、それが見える向きに視点を向ける
        self.mode.currentIndexChanged.connect(self._face_section)
        self.mode.currentIndexChanged.connect(self._update_enabled)
        self.streamlines.toggled.connect(self._update_enabled)
        self.slice_normal.currentIndexChanged.connect(self._face_section)
        self.streamlines.toggled.connect(self._forget_saved_view)
        self._update_shape_button()
        self._update_enabled()

    def reload(self) -> None:
        session = self.window.session
        if session.solution is None:
            self._saved_view = None  # モデルを開き直して結果が無くなった
        self._loading = True
        self._apply_size_defaults()
        previous = self.field.currentData()
        self.field.clear()
        for f in session.scene.available_fields():
            self.field.addItem(tr(f.label), f.key)
        if previous is not None:
            index = self.field.findData(previous)
            if index >= 0:
                self.field.setCurrentIndex(index)
        self.summary.setPlainText(
            result_summary(session) if session.study is not None else ""
        )
        self._loading = False
        self._update_shape_button()
        self._update_enabled()
        self.update_part_controls()

    def _apply_size_defaults(self) -> None:
        """モデルを開き直したとき、規模に合わせて稜線の既定を決める。

        細かいメッシュで稜線を全部描くと**線が潰れて灰色の塊になり、
        形がかえって見えなくなる**。小さいモデルでは出したほうが分かりやすい。
        ユーザが切り替えたあとは触らない（開き直すまで保つ）。
        """
        mesh = self.window.session.mesh
        source = None if mesh is None else (mesh.source, mesh.n_nodes)
        if source == self._mesh_key:
            return
        self._mesh_key = source
        if mesh is None:
            return
        try:
            n_triangles = len(mesh.surface_triangles())
        except Exception:  # noqa: BLE001 - 抽出できないメッシュは既定のまま
            return
        self.edges.setChecked(n_triangles <= EDGE_LIMIT)
        self.nodes.setChecked(False)

    def show_result_field(self) -> None:
        """解いた直後に、色分けを電流密度へ切り替える。

        形だけ見ていた状態から結果の表示へ自然に移る。すでに別の量を選んで
        いるときは、その選択を尊重して何もしない。
        """
        # 新しい結果が出た。形状表示の前に見ていたのは古い結果の見方なので捨てる
        self._saved_view = None
        if self.field.currentData() == SHAPE_FIELD:
            index = self.field.findData(DEFAULT_RESULT_FIELD)
            if index >= 0:
                self.field.setCurrentIndex(index)
        self._update_shape_button()

    def show_iso_level(self, text: str) -> None:
        """等値面のしきい値の実際の値（等値面を出していないときは空）。"""
        self.iso_value.setText(text)

    def show_staleness(self, changes: list[str]) -> None:
        """結果が古い条件のものなら帯を出す（`MainWindow.refresh_result_status` から）。"""
        self.stale_label.setText(f"⚠ {stale_result_message(changes)}" if changes else "")
        self.stale_label.setVisible(bool(changes))

    def _view(self) -> dict:
        """いまの見方（形状表示との行き来で覚えて戻すもの）。"""
        return {
            "field": self.field.currentData(),
            "mode": self.mode.currentData(),
            "streamlines": self.streamlines.isChecked(),
        }

    def _is_plain_shape(self) -> bool:
        """色分けなし・全体表示・流線なし（解く前の見た目）か。"""
        return self._view() == {"field": SHAPE_FIELD, "mode": "volume", "streamlines": False}

    def _apply_view(self, view: dict) -> None:
        """見方をまとめて変え、描き直しは 1 回だけにする（1 つずつだと 3 回走る）。"""
        self._loading = True
        try:
            index = self.field.findData(view["field"])
            self.field.setCurrentIndex(index if index >= 0 else 0)
            self.mode.setCurrentIndex(max(self.mode.findData(view["mode"]), 0))
            self.streamlines.setChecked(view["streamlines"])
        finally:
            self._loading = False
        self._update_shape_button()
        self.window.refresh_view()

    def toggle_shape(self) -> None:
        """ボタン 1 つで、形状表示と、その前に見ていた結果の表示を行き来する。"""
        if self._saved_view is not None:
            self.show_saved_view()
        else:
            self.show_shape()

    def show_shape(self) -> None:
        """解く前の見た目（色分けなし・全体表示・流線なし）に戻す。

        結果は捨てない（表示を切り替えるだけ）。**直前の見方（表示量・表示モード・流線）を
        覚えておき**、ボタンの「結果の表示に戻す」でそのまま戻れるようにする。
        カラーマップ・稜線・断面の位置などは見方の好みなので触らない。
        """
        if not self._is_plain_shape():
            self._saved_view = self._view()
        self._apply_view({"field": SHAPE_FIELD, "mode": "volume", "streamlines": False})

    def show_saved_view(self) -> None:
        """「形状表示に戻す」を押す前の見方に戻す。解き直しは要らない。"""
        view, self._saved_view = self._saved_view, None
        if view is not None:
            self._apply_view(view)

    def _update_enabled(self, *_args) -> None:
        """いまの表示モードで効く欄だけを押せるようにする。

        以前は全体表示の間も断面や等値面のスライダーが動かせ、動かしても何も変わらなかった。
        押せない欄には、どうすれば使えるかをツールチップで出す。
        """
        mode = self.mode.currentData()
        solved = self.window.session.solution is not None
        for box, on, hint in (
            (self.slice_box, mode in ("slice", "clip"), tr("Available in the Slice or Clip view mode.")),
            (self.iso_box, mode == "isosurface", tr("Available in the Isosurface view mode.")),
            (self.stream_box, solved, tr("Available after solving (Run → Solve, F5).")),
        ):
            box.setEnabled(on)
            box.setToolTip("" if on else hint)
        self.n_seeds.setEnabled(self.streamlines.isChecked())

    def update_part_controls(self) -> None:
        """領域の見せ方を変えたとき。色の範囲の切り替えは、隠した・透かした領域があるときだけ効く。"""
        customised = self.window.session.mesh is not None and self.window.session.scene.regions_customised()
        self.fit_range.setEnabled(customised)
        self.fit_range.setToolTip(
            tr(
                "Normally the colour range covers the whole model, so the same colour means the\n"
                "same value everywhere. Turn this on to use only the regions that are not hidden\n"
                "(e.g. to look inside the brain when the skin has much larger values)."
            )
            if customised
            else tr("Available when some regions are transparent or hidden (eye icons in the tree).")
        )

    def _face_section(self, *_args) -> None:
        mode = self.mode.currentData()
        if self._loading:
            return
        if mode in ("slice", "clip"):
            self.window.view.view_section(mode, self.slice_normal.currentText())
        else:
            self.window.view.leave_section()

    def _forget_saved_view(self, *_args) -> None:
        if self._loading:
            return
        self._saved_view = None
        self._update_shape_button()

    def _update_shape_button(self) -> None:
        if self._saved_view is not None:
            field = field_by_key(self._saved_view["field"])
            name = tr(field.label) if field is not None else self._saved_view["field"]
            self.shape_button.setText(tr(SHOW_RESULT_LABEL))
            self.shape_button.setToolTip(
                tr("Go back to the view before the shape view ({name}). No need to solve again.", name=name)
            )
            self.shape_button.setEnabled(True)
            return
        self.shape_button.setText(tr(SHOW_SHAPE_LABEL))
        self.shape_button.setToolTip(
            tr(
                "Turn off colouring, show the whole body and remove streamlines. The result is kept;\n"
                "press again to go back to the previous view."
            )
        )
        # すでに解く前の見た目なら、押しても何も変わらない
        self.shape_button.setEnabled(not self._is_plain_shape())

    def options(self) -> dict:
        return {
            "field": self.field.currentData() or SHAPE_FIELD,
            "mode": self.mode.currentData() or "volume",
            "cmap": self.cmap.currentText(),
            "edges": self.edges.isChecked(),
            "fit_range": self.fit_range.isChecked(),
            "nodes": self.nodes.isChecked(),
            "slice_normal": self.slice_normal.currentText(),
            "slice_position": self.slice_position.value() / 100.0,
            "iso_level": self.iso_level.value() / 100.0,
            "streamlines": self.streamlines.isChecked(),
            "n_seeds": self.n_seeds.value(),
        }

    def _refresh(self) -> None:
        if not self._loading:
            self.window.refresh_view()
