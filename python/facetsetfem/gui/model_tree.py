"""モデルツリー（SPEC §6.1）。

メッシュ・領域・電極・解析設定・結果を並べ、選んだ項目のページを右側に開くための入口になる。
2 列目の目のアイコンで、領域と電極の見せ方（表示 / 半透明 / 非表示）を切り替える。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QItemSelectionModel, QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QMenu, QTreeWidget, QTreeWidgetItem

from ..i18n import tr
from .scene import HIDDEN, TRANSPARENT, VISIBLE
from .summary import STALE_COLOR

if TYPE_CHECKING:
    from .state import Session

__all__ = ["ROLE_KEY", "ROLE_KIND", "ModelTree", "part_view_icon"]

#: ツリーの項目種別
ROLE_KIND = Qt.ItemDataRole.UserRole
#: 項目の鍵（領域なら PID、電極なら名前。ほかの種類は None）
ROLE_KEY = Qt.ItemDataRole.UserRole + 1


class ModelTree(QTreeWidget):
    """モデルツリー。2 列目に領域・電極の見せ方（表示 / 半透明 / 非表示）の目のアイコンを出す。

    **目の列をクリックしても選択を変えない。** 見せ方を変えるたびに、右のページが
    その項目に切り替わったり、複数選択が外れたりすると使いにくい。押したら
    見せ方だけを切り替えて `viewsChanged` を出す（描き直しはメインウィンドウが行う）。
    """

    #: 目の列（列番号）
    VIEW_COLUMN = 1

    #: 目のアイコンを押したときの切り替わる順
    _NEXT_VIEW = {VISIBLE: TRANSPARENT, TRANSPARENT: HIDDEN, HIDDEN: VISIBLE}

    #: 領域・電極の見せ方を変えた
    viewsChanged = Signal()

    def __init__(self, session: Session, parent=None) -> None:
        super().__init__(parent)
        self._session = session
        #: 「結果」の項目（結果が古いことを出す。`show_staleness`）
        self.result_item: QTreeWidgetItem | None = None
        # 2 列目は領域・電極の見せ方（表示 / 半透明 / 非表示）。目のアイコンを押すと切り替わる
        self.setColumnCount(2)
        self.setHeaderLabels([tr("Model"), ""])
        header = self.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._part_view_menu)
        self.setMinimumWidth(260)
        # 領域は Ctrl / Shift + クリックで複数選べる（σ をまとめて入れる）
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)

    # --- 作り直す -----------------------------------------------------------

    def rebuild(self) -> None:
        """いまの解析条件で作り直す。選んでいた項目は選び直す（ページは選び直さない）。"""
        selected = self._selected_keys()
        current = self.currentItem()
        current_key = None if current is None else self.item_key(current)
        self._build()
        self._restore_selection(selected, current_key)

    def _build(self) -> None:
        self.clear()
        self.result_item = None
        study = self._session.study
        if study is None:
            return

        mesh_item = QTreeWidgetItem([tr("Mesh (unit: {unit})", unit=study.length_unit)])
        mesh_item.setData(0, ROLE_KIND, "mesh")
        self.addTopLevelItem(mesh_item)

        regions = QTreeWidgetItem([tr("Regions (PID)")])
        regions.setData(0, ROLE_KIND, "regions")
        for m in study.materials:
            label = f"{m.pid}"
            if m.name:
                label += f" {m.name}"
            label = (
                tr("{label}   σ = {sigma:g} S/m", label=label, sigma=m.sigma)
                if m.sigma > 0
                else tr("{label}   σ not set", label=label)
            )
            child = QTreeWidgetItem([label])
            child.setData(0, ROLE_KIND, "region")
            child.setData(0, ROLE_KEY, m.pid)
            self._show_part_view(child, self._session.scene.region_view(m.pid))
            regions.addChild(child)
        self.addTopLevelItem(regions)
        regions.setExpanded(True)

        electrodes = QTreeWidgetItem([tr("Electrodes")])
        electrodes.setData(0, ROLE_KIND, "electrodes")
        for e in study.electrodes:
            child = QTreeWidgetItem(
                [tr("{name}   {role}   {ma:g} mA", name=e.name, role=e.role, ma=e.current * 1e3)]
            )
            child.setData(0, ROLE_KIND, "electrode")
            child.setData(0, ROLE_KEY, e.name)
            self._show_part_view(child, self._session.scene.electrode_view(e.name))
            electrodes.addChild(child)
        self.addTopLevelItem(electrodes)
        electrodes.setExpanded(True)

        solver_item = QTreeWidgetItem([tr("Solver settings")])
        solver_item.setData(0, ROLE_KIND, "solver")
        self.addTopLevelItem(solver_item)

        result_item = QTreeWidgetItem([tr("Results")])
        result_item.setData(0, ROLE_KIND, "result")
        self.addTopLevelItem(result_item)
        self.result_item = result_item

    def _restore_selection(self, keys: list[tuple], current_key: tuple | None) -> None:
        """作り直したツリーで、同じ項目を選び直す（ページは選び直さない）。

        ツリーは編集のたびに作り直すので、そのままだと選択が消える。複数の領域を
        選んで σ を入れた直後に選択が消えると、続けて直せない。
        """
        if not keys:
            return
        wanted = set(keys)
        with QSignalBlocker(self):
            for item in self.items():
                key = self.item_key(item)
                if key == current_key:
                    self.setCurrentItem(item, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
                if key in wanted:
                    item.setSelected(True)

    def show_staleness(self, stale: bool, tooltip: str) -> None:
        """「結果」の項目に、結果が古い条件のものかどうかを出す。"""
        item = self.result_item
        if item is not None:
            item.setText(0, tr("Results (conditions have changed)") if stale else tr("Results"))
            item.setToolTip(0, tooltip)
            item.setForeground(0, QBrush(QColor(STALE_COLOR)) if stale else QBrush())

    # --- 項目と選択 ---------------------------------------------------------

    def items(self):
        """ツリーの項目を上から順に全部（入れ子も含む）。"""
        stack = [self.topLevelItem(i) for i in reversed(range(self.topLevelItemCount()))]
        while stack:
            item = stack.pop()
            yield item
            stack.extend(item.child(i) for i in reversed(range(item.childCount())))

    @staticmethod
    def item_key(item) -> tuple:
        return (item.data(0, ROLE_KIND), item.data(0, ROLE_KEY))

    def _selected_keys(self) -> list[tuple]:
        return [self.item_key(i) for i in self.selectedItems()]

    def select(self, kind: str, key) -> None:
        """ツリーの項目を選ぶ（選択が変わるので、その項目のページが開く）。"""
        for item in self.items():
            if self.item_key(item) == (kind, key):
                self.setCurrentItem(item)
                return

    def deselect(self) -> None:
        """選択を外す（`itemSelectionChanged` は出さない）。"""
        with QSignalBlocker(self):
            self.clearSelection()

    def settle_selection(self) -> tuple[str, list] | None:
        """選んだ項目の `(種類, 鍵の一覧)`。領域だけは複数選べる。何も選んでいなければ None。

        **種類を混ぜて選ばせない。** 領域と電極を一緒に選んでも、まとめてできる操作が
        無い。クリックした項目（current）と同じ種類だけを残す。
        """
        items = self.selectedItems()
        if not items:
            return None
        current = self.currentItem()
        if current is None or current not in items:
            current = items[-1]
        kind = current.data(0, ROLE_KIND)
        if kind == "region":
            keep = [i for i in items if i.data(0, ROLE_KIND) == "region"]
        else:
            keep = [current]
        if len(keep) != len(items):
            with QSignalBlocker(self):
                for item in items:
                    item.setSelected(item in keep)
        keys = [i.data(0, ROLE_KEY) for i in keep]
        # 領域は選んだ順ではなく PID 順
        return kind, sorted(keys) if kind == "region" else keys

    def highlighted(self) -> tuple[list[int] | None, str | None]:
        """ツリーで選んでいる領域（複数可）か電極。"""
        items = self.selectedItems()
        pids = [i.data(0, ROLE_KEY) for i in items if i.data(0, ROLE_KIND) == "region"]
        names = [i.data(0, ROLE_KEY) for i in items if i.data(0, ROLE_KIND) == "electrode"]
        if names and self._session.electrode(names[0]) is not None:
            return None, names[0]
        return (sorted(pids) or None), None

    # --- 領域・電極ごとの見せ方（SPEC §6.3「パーツごとの表示」）---------------

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt の規約
        index = self.indexAt(event.position().toPoint())
        item = self.itemFromIndex(index) if index.isValid() else None
        if (
            item is not None
            and index.column() == self.VIEW_COLUMN
            and event.button() == Qt.MouseButton.LeftButton
            and not item.icon(self.VIEW_COLUMN).isNull()
        ):
            self._cycle_part_view(item)
            event.accept()
            return
        super().mousePressEvent(event)

    def _show_part_view(self, item, state: str) -> None:
        item.setIcon(self.VIEW_COLUMN, part_view_icon(state))
        item.setToolTip(
            self.VIEW_COLUMN,
            {
                VISIBLE: tr("Shown (click: transparent)"),
                TRANSPARENT: tr("Transparent (click: hidden)"),
                HIDDEN: tr("Hidden (click: shown)"),
            }[state],
        )

    def _part_items(self, item) -> list:
        """見せ方を変える対象。押した項目が複数選択の中なら、選んでいる同じ種類の全部。"""
        kind = item.data(0, ROLE_KIND)
        selected = self.selectedItems()
        if item in selected:
            return [i for i in selected if i.data(0, ROLE_KIND) == kind]
        return [item]

    def _part_view_of(self, item) -> str:
        key = item.data(0, ROLE_KEY)
        if item.data(0, ROLE_KIND) == "region":
            return self._session.scene.region_view(key)
        return self._session.scene.electrode_view(key)

    def set_part_view(self, items, state: str) -> None:
        """領域・電極の見せ方を変えて描き直す（見方の好みなので Undo の対象にしない）。"""
        regions = [i.data(0, ROLE_KEY) for i in items if i.data(0, ROLE_KIND) == "region"]
        electrodes = [i.data(0, ROLE_KEY) for i in items if i.data(0, ROLE_KIND) == "electrode"]
        if not regions and not electrodes:
            return
        self._session.scene.set_region_view(regions, state)
        self._session.scene.set_electrode_view(electrodes, state)
        for item in items:
            if item.data(0, ROLE_KIND) in ("region", "electrode"):
                self._show_part_view(item, state)
        self.viewsChanged.emit()

    def _cycle_part_view(self, item) -> None:
        """目のアイコンを押した。表示 → 半透明 → 非表示 → 表示 の順に切り替える。"""
        if item.data(0, ROLE_KIND) not in ("region", "electrode"):
            return
        self.set_part_view(self._part_items(item), self._NEXT_VIEW[self._part_view_of(item)])

    def _part_view_menu(self, pos) -> None:
        """領域・電極の右クリックメニュー（表示・半透明・非表示、これだけ表示、すべて表示）。"""
        item = self.itemAt(pos)
        if item is None or item.data(0, ROLE_KIND) not in ("region", "electrode"):
            return
        kind = item.data(0, ROLE_KIND)
        targets = self._part_items(item)
        siblings = [i for i in self.items() if i.data(0, ROLE_KIND) == kind]
        menu = QMenu(self)
        for state, label in (
            (VISIBLE, tr("Show")),
            (TRANSPARENT, tr("Transparent")),
            (HIDDEN, tr("Hide")),
        ):
            action = menu.addAction(part_view_icon(state), label)
            action.triggered.connect(lambda _c=False, s=state: self.set_part_view(targets, s))
        menu.addSeparator()
        only = menu.addAction(tr("Show only these") if len(targets) > 1 else tr("Show only this"))
        only.triggered.connect(lambda: self.show_only(targets, siblings))
        every = menu.addAction(tr("Show all regions") if kind == "region" else tr("Show all electrodes"))
        every.triggered.connect(lambda: self.set_part_view(siblings, VISIBLE))
        menu.exec(self.viewport().mapToGlobal(pos))

    def show_only(self, targets, siblings) -> None:
        """`siblings` のうち `targets` だけを表示し、残りを非表示にする。"""
        others = [i for i in siblings if i not in targets]
        self._session.scene.set_region_view(
            [i.data(0, ROLE_KEY) for i in others if i.data(0, ROLE_KIND) == "region"], HIDDEN
        )
        self._session.scene.set_electrode_view(
            [i.data(0, ROLE_KEY) for i in others if i.data(0, ROLE_KIND) == "electrode"], HIDDEN
        )
        for i in others:
            self._show_part_view(i, HIDDEN)
        self.set_part_view(targets, VISIBLE)


_VIEW_ICONS: dict[str, QIcon] = {}


def part_view_icon(state: str) -> QIcon:
    """見せ方のアイコン（目）。表示は濃く、半透明は薄く、非表示は斜線入り。"""
    if state in _VIEW_ICONS:
        return _VIEW_ICONS[state]
    size = 32
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    colour = {
        "visible": QColor(40, 44, 52),
        "transparent": QColor(40, 44, 52, 110),
        "hidden": QColor(150, 150, 150),
    }[state]
    painter.setPen(QPen(colour, 2.6))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(QRectF(3, 9, 26, 14))
    if state != "hidden":
        painter.setBrush(colour)
        painter.drawEllipse(QPointF(16, 16), 4.5, 4.5)
    else:
        painter.drawLine(QPointF(6, 27), QPointF(26, 5))
    painter.end()
    _VIEW_ICONS[state] = QIcon(pixmap)
    return _VIEW_ICONS[state]
