"""メインウィンドウ（SPEC §6.1 / §6.2）。

```
┌──────────────────────────────────────────────────────────┐
│ メニュー / ツールバー                                      │
├──────────────┬───────────────────────────┬───────────────┤
│ モデルツリー  │      3D ビュー (PyVista)   │ プロパティ     │
├──────────────┴───────────────────────────┴───────────────┤
│ ログ / 収束曲線 / 保存則チェック結果                        │
└──────────────────────────────────────────────────────────┘
```

**GUI にロジックは置かない**（SPEC §7）。状態は [`Session`] が持ち、
ここはその表示と編集だけを担当する。部品は別のファイルに分けてあり、ここはそれらをつなぐ:

- `model_tree.py`: 左のモデルツリー（選択と、領域・電極の見せ方）
- `view3d.py`: 中央の 3D ビュー（描画・視点・カラーバー）。`picking.py` は体表面を選ぶマウス操作
- `pages.py`: 右のプロパティパネルの各ページ
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import read_nastran, wedge_order_choices
from ..i18n import LANGUAGES, N_, language, set_language, tr
from .busy import BusyOverlay, busy_scope, run_in_thread
from .model_tree import ROLE_KEY, ROLE_KIND, ModelTree
from .pages import ElectrodePage, MeshPage, RegionPage, ResultPage, SolverPage
from .picking import SurfacePicking
from .solver_thread import SolverThread
from .state import Session
from .summary import (
    REGION_STATS_COLUMNS,
    STALE_COLOR,
    mesh_summary,
    region_stats_rows,
    result_summary,
    stale_result_message,
)
from .view3d import View3D
from .widgets import ConvergencePlot, UnitSelector

__all__ = ["MainWindow"]

#: これを超えたら「大きなモデル」とみなし、ローディングを待たずに出す。
#:
#: 実測（RTX A6000 / 20 コア）で、35.9 万節点だと領域を選び直すだけで 0.98 秒、
#: 1.5 万節点なら 0.05 秒。10 万節点あたりが「待たされたと感じる」境目にあたる。
BIG_MODEL_NODES = 100_000

#: VTU の保存ダイアログで選ぶファイルの種類。五面体（CPENTA）の節点の並び → 表示名（SPEC §5.5）。
#: 開く ParaView の版で正しい並びが変わる（VTK 9.7 で約束が変わった）。並びの名前と既定は
#: Rust 側にあり（`wedge_order_choices()`）、ここに置くのは表示名だけ
VTU_WEDGE_FILTERS = {
    "vtk9.7": N_("VTU for ParaView 6.2 or later (*.vtu)"),
    "vtk9.6": N_("VTU for ParaView 6.1 or earlier (*.vtu)"),
}
#: 五面体が無いときのファイルの種類（並びはどれでも同じなので選ばせない）
VTU_FILTER = "VTU (*.vtu)"


def vtu_save_filters(session: Session) -> tuple[list[str], list[str | None], str]:
    """VTU の保存ダイアログのファイルの種類 `(表示名, 五面体の並び, 初期選択)`（SPEC §5.5）。

    五面体を含むときだけ、開く ParaView の版（＝五面体の節点の並び）を選ばせる。
    """
    if not session.has_wedges():
        return [VTU_FILTER], [None], VTU_FILTER
    orders: list[str | None] = list(wedge_order_choices())
    filters = [tr(VTU_WEDGE_FILTERS[order]) for order in orders]
    return filters, orders, filters[orders.index(session.vtu_wedge_order())]


#: 編集メニューの「元に戻す: …」に出す操作名の長さの上限（文字数）。全文はツールチップに出す
HISTORY_LABEL_LIMIT = 24


def elide(text: str, limit: int) -> str:
    """`limit` 文字を超えたら末尾を「…」にして切る。"""
    return text if len(text) <= limit else text[: limit - 1] + "…"


def status_line(message: str, limit: int = 200) -> str:
    """ステータスバーに出す 1 行（ログの複数行のメッセージから要点を取る）。

    「エラー:」「求解失敗:」のように 1 行目が見出しだけのメッセージは、2 行目の
    中身と続けて出す。以前は 1 行目だけを出していて、ステータスバーに
    「エラー:」とだけ残り、何が起きたのか分からなかった。
    """
    lines = [line.strip() for line in message.splitlines() if line.strip()]
    if not lines:
        return ""
    head = lines[0]
    if head.endswith((":", "：")) and len(lines) > 1:
        head = f"{head} {lines[1]}"
    return head[:limit]


class MainWindow(QMainWindow):
    """FacetSetFEM の GUI。"""

    def __init__(self, session: Session | None = None) -> None:
        super().__init__()
        self.session = session or Session()
        self.solver: SolverThread | None = None
        #: 閉じるときに、求解中・保存していない変更を確かめるか（テストでは切る）
        self.ask_before_closing = True

        self.setWindowTitle("FacetSetFEM")
        self.resize(1400, 900)
        self._build_ui()
        self._build_menus()
        # 重い処理の間に出すローディング（SPEC §6.4）。3D ビューの上に重ねるため、
        # 子ウィジェットではなくウィンドウに貼りつく別ウィンドウとして作る
        self.overlay = BusyOverlay(self)
        self.refresh_all()
        self._refresh_history_actions()

    # --- 処理中の表示（SPEC §6.4）-------------------------------------------

    def busy(self, message: str, detail: str | None = None, wait_ms: int | None = None):
        """メインスレッドを塞ぐ処理を囲む。区切りで `scope.step()` を呼ぶ。

        VTK と Qt は他スレッドから触れないので、描画まわりはここを使う。
        小さなモデルでは、200 ms 以内に終わる処理に対して何も表示されない。

        `wait_ms` を渡すと、出すまでの待ちをその値にする。**段階の区切りが
        こまやかで、ふつうは一瞬で終わる処理**（電極のクリックなど）に使う。
        大きなモデルでも毎回光らせずに済み、本当に待たされるときだけ出る。
        """
        delay = self._reveal_delay() if wait_ms is None else wait_ms
        return busy_scope(self.overlay, message, self._detail(detail), delay)

    def run_busy(self, message: str, work, detail: str | None = None):
        """GIL を手放す処理（読み込み・書き出し）をワーカースレッドで走らせて待つ。

        呼び出し側から見ると同期関数のままなので、例外はそのまま飛んでくる。
        """
        return run_in_thread(
            self.overlay, message, work, self._detail(detail), self._reveal_delay()
        )

    def _reveal_delay(self) -> int | None:
        """ローディングを出すまでの待ち。大きなモデルでは待たない。

        ちらつきを避けるための 200 ms の猶予は、**速いと分かっているときだけ**
        意味がある。大きなモデルでは領域を選び直すだけでも 1 秒近くかかり、
        しかもその間は画面を更新する隙が無いので、猶予を置くと処理の最後に
        一瞬だけ光って終わる（いちばん見せたい間に出ない）。
        """
        mesh = self.session.mesh
        if mesh is not None and mesh.n_nodes >= BIG_MODEL_NODES:
            return 0
        return None

    def _detail(self, detail: str | None) -> str:
        """補足行。指定が無ければモデルの規模を出す（待ち時間の目安になる）。"""
        if detail is not None:
            return detail
        mesh = self.session.mesh
        if mesh is None:
            return ""
        return tr("{nodes:,} nodes / {elements:,} elements", nodes=mesh.n_nodes, elements=mesh.n_elements)

    # --- UI の構築 ---------------------------------------------------------

    def _build_ui(self) -> None:
        self.tree = ModelTree(self.session)
        self.tree.itemSelectionChanged.connect(self._on_tree_selection_changed)
        self.tree.viewsChanged.connect(self._on_part_views_changed)

        self.view = View3D(self, self.session, self.log)
        self.plotter = self.view.plotter
        self.picking = SurfacePicking(self.view)

        self.pages = QStackedWidget()
        self.page_mesh = MeshPage(self)
        self.page_region = RegionPage(self)
        self.page_electrode = ElectrodePage(self)
        self.page_solver = SolverPage(self)
        self.page_result = ResultPage(self)
        for page in (
            self.page_mesh,
            self.page_region,
            self.page_electrode,
            self.page_solver,
            self.page_result,
        ):
            self.pages.addWidget(page)
        self.pages.setMinimumWidth(320)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.tree)
        splitter.addWidget(self.plotter.interactor)
        splitter.addWidget(self.pages)
        splitter.setStretchFactor(1, 1)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.convergence = ConvergencePlot()
        self.checks_view = QPlainTextEdit()
        self.checks_view.setReadOnly(True)

        self.stats_table = QTableWidget()
        self.stats_table.setColumnCount(len(REGION_STATS_COLUMNS))
        self.stats_table.setHorizontalHeaderLabels([tr(c) for c in REGION_STATS_COLUMNS])
        self.stats_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.stats_table.verticalHeader().setVisible(False)  # 行番号は PID の列と紛らわしい

        self.bottom = QTabWidget()
        self.bottom.addTab(self.log_view, tr("Log"))
        self.bottom.addTab(self.convergence, tr("Convergence"))
        self.bottom.addTab(self.checks_view, tr("Conservation checks"))
        self.bottom.addTab(self.stats_table, tr("Region statistics"))
        self.bottom.setMaximumHeight(240)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(splitter, stretch=1)
        layout.addWidget(self.bottom)
        self.setCentralWidget(central)
        self.statusBar().showMessage(tr("Open a model to begin"))
        # 結果が古い条件のものなら、ステータスバーの右端に出し続ける（一時メッセージに消されない）
        self.stale_status = QLabel("")
        self.stale_status.setStyleSheet(f"color: {STALE_COLOR}; font-weight: bold;")
        self.stale_status.setVisible(False)
        self.statusBar().addPermanentWidget(self.stale_status)

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu(tr("&File"))
        self._add_action(file_menu, tr("Open model..."), self.open_mesh_dialog, "Ctrl+O")
        self._add_action(file_menu, tr("Open case..."), self.open_case_dialog)
        file_menu.addSeparator()
        self._add_action(file_menu, tr("Save case..."), self.save_case_dialog, "Ctrl+S")
        self._add_action(
            file_menu,
            tr("Export mesh with electrodes to Nastran..."),
            self.export_nastran_dialog,
        )
        file_menu.addSeparator()
        self._add_action(file_menu, tr("Export results to VTU..."), self.export_vtu_dialog)
        self._add_action(
            file_menu, tr("Export nodal results to CSV..."), self.export_nodes_csv_dialog
        )
        self._add_action(
            file_menu, tr("Export element results to CSV..."), self.export_elements_csv_dialog
        )
        self._add_action(
            file_menu, tr("Export region statistics to CSV..."), self.export_region_stats_dialog
        )
        self._add_action(
            file_menu, tr("Export convergence history to CSV..."), self.export_convergence_dialog
        )
        self._add_action(
            file_menu, tr("Export run summary to JSON..."), self.export_summary_dialog
        )
        self._add_action(file_menu, tr("Screenshot..."), self.screenshot_dialog)
        file_menu.addSeparator()
        self._add_action(file_menu, tr("Exit"), self.close)

        edit_menu = self.menuBar().addMenu(tr("&Edit"))
        # 「元に戻す: …」は長いと切って出すので、全文はツールチップで見せる
        edit_menu.setToolTipsVisible(True)
        self.action_undo = self._add_action(edit_menu, tr("Undo"), self.undo, "Ctrl+Z")
        self.action_redo = self._add_action(edit_menu, tr("Redo"), self.redo, "Ctrl+Y")
        self._refresh_history_actions()

        run_menu = self.menuBar().addMenu(tr("&Run"))
        self._add_action(run_menu, tr("Check consistency"), self.check_consistency, "Ctrl+K")
        self._add_action(run_menu, tr("Solve"), self.start_solve, "F5")
        self.action_cancel = self._add_action(run_menu, tr("Cancel"), self.cancel_solve)
        self.action_cancel.setEnabled(False)
        run_menu.addSeparator()
        self._add_action(run_menu, tr("Parameter study..."), self.open_sweep_dialog)

        electrode_menu = self.menuBar().addMenu(tr("E&lectrodes"))
        self._add_action(electrode_menu, tr("Add electrode"), self.add_electrode)
        self._add_action(electrode_menu, tr("Delete selected electrode"), self.remove_selected_electrode)

        # 表示言語（SPEC §6.6）。選ぶと設定に残り、次に起動したときから効く
        view_menu = self.menuBar().addMenu(tr("&View"))
        language_menu = view_menu.addMenu(tr("Language"))
        self.language_actions = {}
        for code, name in LANGUAGES:
            action = QAction(name, self)
            action.setCheckable(True)
            action.setChecked(code == language())
            action.triggered.connect(lambda _checked=False, c=code: self.choose_language(c))
            language_menu.addAction(action)
            self.language_actions[code] = action

    def _add_action(self, menu, text, slot, shortcut: str | None = None) -> QAction:
        action = QAction(text, self)
        action.triggered.connect(slot)
        if shortcut:
            action.setShortcut(shortcut)
        menu.addAction(action)
        return action

    # --- 表示言語（SPEC §6.6）----------------------------------------------

    def choose_language(self, code: str) -> None:
        """表示言語を選んだ。設定に保存し、次に起動したときから反映する。

        開いているウィンドウの文言は作ったときに訳してあるので、その場では変えない
        （全ページを作り直す仕組みに見合わない）。知らせは選んだ言語で出す。
        """
        from .language import save_language

        for c, action in self.language_actions.items():
            action.setChecked(c == code)
        if code == language():
            save_language(code)
            return
        save_language(code)
        current = language()
        set_language(code)
        try:
            title, text = tr("Language"), tr(
                "The display language will change the next time you start FacetSetFEM."
            )
        finally:
            set_language(current)
        QMessageBox.information(self, title, text)

    # --- ログ ---------------------------------------------------------------

    def log(self, message: str, status: bool = True) -> None:
        """ログに足す。`status` が真ならステータスバーにも要点を 1 行で出す。"""
        self.log_view.appendPlainText(message)
        if status:
            self.statusBar().showMessage(status_line(message))

    def show_error(self, exc: Exception) -> None:
        text = str(exc)
        self.log(tr("Error:") + "\n" + text)
        QMessageBox.critical(self, tr("Error"), text)

    # --- ファイル操作 -------------------------------------------------------

    def open_mesh_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Open model"), "", tr("Nastran bulk data (*.bdf *.nas);;All files (*)")
        )
        if path:
            self.open_mesh_asking_unit(path)

    def open_mesh_asking_unit(self, path: str | Path) -> None:
        """長さ単位を選ばせてからメッシュを読む（SPEC §3.2）。

        Nastran ファイルには単位情報が無い。**単位を黙って決めてはいけない**ので、
        ファイルを開く経路は（コマンドラインの引数を含めて）すべてここを通す。
        """
        try:
            # SPEC §3.2: 単位の選択前に寸法を見せたいので、一度そのままの値（m）で読む。
            # 選ばれた単位へは付け替えるだけにして、ファイルを 2 回パースしない
            as_metre = self.run_busy(
                tr("Checking the size"),
                lambda: read_nastran(path, length_unit="m"),
                Path(path).name,
            )
            box = as_metre.bounding_box()
            extent = tuple(hi - lo for lo, hi in zip(*box))
        except Exception as exc:  # noqa: BLE001
            self.show_error(exc)
            return

        dialog = UnitSelector(extent, self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        unit = dialog.length_unit
        self.open_mesh(path, unit, lambda: as_metre.with_length_unit(unit))

    def open_mesh(self, path: str | Path, length_unit: str, loaded=None) -> None:
        """メッシュを読み込む（テストからも呼べるようダイアログを挟まない）。

        `loaded` は読み込み済みのメッシュを返す関数（ワーカースレッドで呼ぶ）。
        """
        try:
            self.run_busy(
                tr("Reading the mesh"),
                lambda: self.session.open_mesh(
                    path, length_unit, None if loaded is None else loaded()
                ),
                Path(path).name,
            )
        except Exception as exc:  # noqa: BLE001
            self.show_error(exc)
            return
        self._show_opened(tr("Loaded: {path}", path=path))

    def open_case_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Open case"), "", tr("Case files (*.yaml *.yml);;All files (*)")
        )
        if path:
            self.open_case(path)

    def open_case(self, path: str | Path) -> None:
        try:
            self.run_busy(
                tr("Reading the case"),
                lambda: self.session.open_case(path),
                Path(path).name,
            )
        except Exception as exc:  # noqa: BLE001
            self.show_error(exc)
            return
        self._show_opened(tr("Opened the case: {path}", path=path))

    def _show_opened(self, message: str) -> None:
        """モデルかケースを開いた直後。前のモデルの表示と計算を片づけ、新しいモデルを出す。"""
        self._clear_solve_output()
        self.log(message)
        self._drop_outdated_solve()
        self.log(mesh_summary(self.session), status=False)
        self._leave_edited_item()
        self.refresh_all()
        self._refresh_history_actions()

    def _clear_solve_output(self) -> None:
        """下のタブの、前の求解の収束曲線と保存則の結果を消す。"""
        self.convergence.clear()
        self.checks_view.clear()

    def save_case_dialog(self) -> bool:
        """保存先を選ばせて保存する。やめた・保存できなかったら False。"""
        path, _ = QFileDialog.getSaveFileName(
            self, tr("Save case"), "case.yaml", tr("Case files (*.yaml)")
        )
        return bool(path) and self.save_case(path)

    def save_case(self, path: str | Path) -> bool:
        """ケースを保存する。保存できたら True。"""
        try:
            self.session.save_case(path)
        except Exception as exc:  # noqa: BLE001
            self.show_error(exc)
            return False
        self.log(tr("Saved the case: {path}", path=path))
        return True

    def export_vtu_dialog(self) -> None:
        if self.session.solution is None:
            QMessageBox.information(self, tr("Export VTU"), tr("Solve first (Run → Solve, F5)."))
            return
        filters, orders, selected = vtu_save_filters(self.session)
        path, chosen = QFileDialog.getSaveFileName(
            self, tr("Export to VTU"), "result.vtu", ";;".join(filters), selected
        )
        if path:
            self.export_vtu(path, orders[filters.index(chosen)] if chosen in filters else None)

    def export_vtu(self, path: str | Path, wedge_order: str | None = None) -> None:
        """結果を VTU に書く。`wedge_order` は五面体の節点の並び（省けばセッションの既定。SPEC §5.5）。"""
        try:
            self.run_busy(
                tr("Writing the VTU"),
                lambda: self.session.write_vtu(path, wedge_order),
                Path(path).name,
            )
        except Exception as exc:  # noqa: BLE001
            self.show_error(exc)
            return
        self.log(tr("Wrote the VTU: {path}", path=path))
        self._warn_if_stale()

    def export_region_stats_dialog(self) -> None:
        self._export_dialog(
            tr("Export region statistics"),
            "region_stats.csv",
            "CSV (*.csv)",
            self.session.write_region_stats_csv,
        )

    def export_nodes_csv_dialog(self) -> None:
        self._export_dialog(
            tr("Export nodal results"),
            "nodes.csv",
            "CSV (*.csv)",
            self.session.write_nodes_csv,
        )

    def export_elements_csv_dialog(self) -> None:
        self._export_dialog(
            tr("Export element results"),
            "elements.csv",
            "CSV (*.csv)",
            self.session.write_elements_csv,
        )

    def export_nastran_dialog(self) -> None:
        if self.session.study is None:
            QMessageBox.information(
                self, tr("Export to Nastran"), tr("Open a model first (File → Open model).")
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("Export to Nastran"), "mesh_with_electrodes.bdf", "Nastran (*.bdf *.nas)"
        )
        if path:
            self.export_nastran(path)

    def export_nastran(self, path: str | Path) -> None:
        """電極を含めたメッシュを書き出し、電極ごとに振った PID をログに出す。"""
        try:
            pids = self.run_busy(
                tr("Writing the Nastran file"),
                lambda: self.session.export_nastran(path),
                Path(path).name,
            )
        except Exception as exc:  # noqa: BLE001
            self.show_error(exc)
            return
        self.log(tr("Wrote the Nastran file: {path}", path=path))
        for name, pid in pids:
            self.log(tr("  Electrode {name}: PSHELL PID={pid}", name=name, pid=pid), status=False)

    def export_convergence_dialog(self) -> None:
        self._export_dialog(
            tr("Export convergence history"),
            "convergence.csv",
            "CSV (*.csv)",
            self.session.write_convergence_csv,
        )

    def export_summary_dialog(self) -> None:
        self._export_dialog(
            tr("Export run summary"),
            "summary.json",
            "JSON (*.json)",
            self.session.write_summary_json,
        )

    def _export_dialog(self, title: str, default: str, filters: str, writer) -> None:
        if self.session.solution is None:
            QMessageBox.information(self, title, tr("Solve first (Run → Solve, F5)."))
            return
        path, _ = QFileDialog.getSaveFileName(self, title, default, filters)
        if not path:
            return
        try:
            self.run_busy(tr("Writing"), lambda: writer(path), Path(path).name)
        except Exception as exc:  # noqa: BLE001
            self.show_error(exc)
            return
        self.log(tr("Wrote: {path}", path=path))
        self._warn_if_stale()

    def screenshot_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, tr("Screenshot"), "view.png", "PNG (*.png)")
        if path:
            self.screenshot(path)

    def screenshot(self, path: str | Path) -> None:
        # 画面の取り込みは OpenGL コンテキストを持つメインスレッドでしかできない
        with self.busy(tr("Saving the screenshot"), Path(path).name):
            self.plotter.screenshot(str(path))
        self.log(tr("Saved the screenshot: {path}", path=path))

    # --- パラメータスタディ（SPEC §8 M7）-------------------------------------

    def open_sweep_dialog(self) -> None:
        """パラメータを振って一括で解くダイアログを開く。"""
        if self.session.study is None:
            self.log(tr("Open a model or a case first"))
            return
        from .sweep_dialog import SweepDialog

        SweepDialog(self).exec()

    # --- 電極 ---------------------------------------------------------------

    def add_electrode(self) -> None:
        if self.session.study is None:
            return
        existing = {e.name for e in self.session.study.electrodes}
        index = len(existing) + 1
        while f"E{index}" in existing:
            index += 1
        role = "anode" if not existing else "cathode"
        self.checkpoint(tr("Add electrode {name}", name=f"E{index}"))
        self.session.add_electrode(f"E{index}", role=role)
        self.refresh_tree()
        self.log(tr("Added electrode {name} ({role})", name=f"E{index}", role=role))
        # 追加した電極を選んで、そのページを開く。以前は選択が前の項目のままで、
        # 追加した電極をツリーで探して選び直す必要があった
        self.tree.select("electrode", f"E{index}")

    def remove_selected_electrode(self) -> None:
        item = self.tree.currentItem()
        if item is None or item.data(0, ROLE_KIND) != "electrode":
            return
        name = item.data(0, ROLE_KEY)
        self.checkpoint(tr("Delete electrode {name}", name=name))
        self.session.remove_electrode(name)
        self.refresh_tree()
        self._show_selection()  # 消した電極は選び直せないので、メッシュのページに戻る
        self.log(tr("Deleted electrode {name}", name=name))

    def refresh_electrode_highlight(self, name: str | None) -> None:
        """電極の強調表示だけを描き直す。

        3D ビュー全体の作り直しは 35 万節点で 1 秒、4 百万四面体では 3 秒以上かかる。
        電極面を選んでいる間はそこだけが変わるので、名前付きアクタを差し替える。
        """
        if self.session.mesh is None:
            return
        if self.picking.is_painting:
            # 筆でなぞっている最中はローディングを挟まない。
            # 1 なぞりごとに `processEvents` を回すと、そのぶん筆が遅れる
            self.view.draw_electrode_highlight(name)
            return
        with self.busy(tr("Drawing the electrode faces")):
            self.view.draw_electrode_highlight(name)

    # --- 元に戻す / やり直す（SPEC §8 M7）-----------------------------------

    def undo(self) -> None:
        label = self.session.undo()
        if not label:
            return
        self._refresh_after_history()
        self.log(tr("Undone: {what}", what=label))

    def redo(self) -> None:
        label = self.session.redo()
        if not label:
            return
        self._refresh_after_history()
        self.log(tr("Redone: {what}", what=label))

    def apply_element_order(self) -> None:
        """解析条件の要素の次数に合わせてメッシュを入れ替え、描き直す（SPEC §2.3）。

        2 次に上げるのは大きなモデルで時間がかかるので、ローディングを出して別スレッドで行う。
        """
        try:
            changed = self.run_busy(
                tr("Changing the element order"), self.session.sync_element_order
            )
        except Exception as exc:  # noqa: BLE001
            self.show_error(exc)
            return
        if changed:
            mesh = self.session.mesh
            self.log(
                tr(
                    "Element order {order}: {n:,} nodes",
                    order=mesh.element_order,
                    n=mesh.n_nodes,
                )
            )
            self._clear_solve_output()
            self._drop_outdated_solve()
            self.refresh_all()
            self.page_solver.reload()
        self._refresh_history_actions()

    def _refresh_after_history(self) -> None:
        """Undo / Redo の後。ツリーと、開いているページを戻した条件で読み直す。

        以前は `refresh_all` だけで、開いているページは戻す前の値を出したまま
        （電流を戻しても欄は古い値）、戻した操作で消えた電極のページも出たままだった。
        要素の次数が戻ったときは、メッシュも戻した次数に入れ替える。
        """
        changed = False
        if self.session.element_order_out_of_sync():
            try:
                changed = self.run_busy(
                    tr("Changing the element order"), self.session.sync_element_order
                )
            except Exception as exc:  # noqa: BLE001
                self.show_error(exc)
        if changed:
            self._drop_outdated_solve()
            self._clear_solve_output()
            self.page_mesh.reload()
        with self.busy(tr("Building the view")):
            self.refresh_tree()
            self.page_result.reload()
            self.refresh_stats_table()
            self._show_selection()
        self._refresh_history_actions()

    def _show_selection(self) -> None:
        """ツリーでいま選ばれている項目のページを開き直し、3D ビューを描き直す。

        選んでいた項目が無くなっていたら（削除した電極、Undo で消えた電極）、
        メッシュのページに戻る。**消えた電極のページを出したままにしない**——以前は
        削除した電極の名前と設定が右のパネルに残り、赤い強調表示も消えなかった。
        """
        if self.tree.selectedItems():
            self._on_tree_selection_changed()
            return
        self._leave_edited_item()
        self.refresh_view()

    def _leave_edited_item(self) -> None:
        """編集中の項目から離れてメッシュのページに戻る（項目が消えたとき・開き直したとき）。"""
        # ツリーの選択も外す。残すと、開き直したモデルで同じ PID の項目が選ばれたまま
        # （ページはメッシュなのにツリーは領域）になる
        self.tree.deselect()
        self.page_electrode.unbind()
        self.page_mesh.reload()
        self.pages.setCurrentWidget(self.page_mesh)

    def checkpoint(self, label: str) -> None:
        """編集を始める前に呼ぶ。同じ名前の編集が続いている間はまとめられる。"""
        self.session.checkpoint(label)
        self._refresh_history_actions()

    def _refresh_history_actions(self) -> None:
        """メニューに「何を戻すのか」を出す。押せるかどうかもここで決める。"""
        undo, redo = self.session.can_undo(), self.session.can_redo()
        self.action_undo.setEnabled(undo)
        self.action_redo.setEnabled(redo)
        for action, verb, enabled, label in (
            (self.action_undo, tr("Undo"), undo, self.session.undo_label()),
            (self.action_redo, tr("Redo"), redo, self.session.redo_label()),
        ):
            # **操作名は切って出す。** 記録の名前には選んだ PID が全部入る（62 領域を
            # まとめて選ぶと「領域 1, 2, 3, …, 62 の設定を変更」）ので、そのまま出すと
            # メニューが際限なく横に伸びた。記録の名前そのものは短くしない（同じ名前の
            # 編集を 1 手にまとめる判定に使っている）。全文はツールチップとステータスバーに
            full = f"{verb}: {label}" if enabled else verb
            action.setText(
                f"{verb}: {elide(label, HISTORY_LABEL_LIMIT)}" if enabled else verb
            )
            action.setToolTip(full)
            action.setStatusTip(full if enabled else "")

    # --- 実行 ---------------------------------------------------------------

    def check_consistency(self) -> list[str] | None:
        """整合性チェック（SPEC §6.2 の手順 4）。不備があれば全部を一覧で出して None。"""
        try:
            problems, warnings = self.run_busy(
                tr("Checking consistency"), self.session.problems
            )
        except Exception as exc:  # noqa: BLE001
            self.show_error(exc)
            return None
        if problems:
            self._show_problems(problems)
            return None
        if warnings:
            self.log(tr("Consistency check: {n} warnings", n=len(warnings)))
            for w in warnings:
                self.log("  " + tr("[Warning] {text}", text=w))
        else:
            self.log(tr("Consistency check: no problems"))
        for info in self.session.electrode_info():
            self.log(
                "  "
                + tr(
                    "Electrode {name} ({role}): {n} faces, area {mm2:.1f} mm², "
                    "current density {j:.4g} A/m²",
                    name=info["name"], role=info["role"], n=info["n_faces"],
                    mm2=info["area"] * 1e6, j=info["current_density"],
                )
            )
        return warnings

    def _show_problems(self, problems: list[str]) -> None:
        """解く前に直すところを、全部まとめて見せる（ログにも残す）。

        以前は 1 件目だけをダイアログに出していて、直しては F5 を押すことを
        不備の数だけ繰り返した。
        """
        self.log(tr("Consistency check: {n} things to fix", n=len(problems)))
        for p in problems:
            self.log("  " + p.replace("\n", "\n  "))
        numbered = "\n\n".join(f"{i}. {p}" for i, p in enumerate(problems, start=1))
        QMessageBox.warning(
            self,
            tr("Consistency check"),
            tr("Fix {n} things before solving.", n=len(problems)) + "\n\n" + numbered,
        )

    def start_solve(self) -> None:
        if self._solve_is_outdated():
            self._stop_solver()  # 前のモデルの計算。止まるのを待ってから解く
        if self.solver is not None and self.solver.isRunning():
            return
        try:
            problems, _warnings = self.run_busy(
                tr("Checking consistency"), self.session.problems
            )
            if problems:
                self._show_problems(problems)
                return
            case, study = self.run_busy(tr("Assembling the analysis"), self.session.prepare_solve)
            case.validate()
        except Exception as exc:  # noqa: BLE001
            self.show_error(exc)
            return

        self.convergence.clear()
        self.convergence.set_tolerance(self.session.study.solver.tolerance)
        self.bottom.setCurrentWidget(self.convergence)
        self.log(tr("Started solving"))
        self.action_cancel.setEnabled(True)

        self.solver = SolverThread(case, study, self, mesh=self.session.mesh)
        self.solver.progressed.connect(self._on_progress)
        self.solver.succeeded.connect(self._on_solved)
        self.solver.failed.connect(self._on_solve_failed)
        self.solver.cancelled.connect(self._on_solve_cancelled)
        self.solver.finished.connect(lambda: self.action_cancel.setEnabled(False))
        self.solver.start()

    def cancel_solve(self) -> None:
        if self.solver is not None:
            self.solver.cancel()
            self.log(tr("Requested cancellation"))

    def _solve_is_outdated(self) -> bool:
        """求解を始めた後に、メッシュが入れ替わったか（別のモデルを開いた・次数を変えた）。"""
        return self.solver is not None and self.solver.mesh is not self.session.mesh

    def _drop_outdated_solve(self) -> None:
        """メッシュを入れ替えた直後に呼ぶ。前のメッシュの計算が走っていたら止める。

        以前は計算を続け、終わったときに**前のモデルの結果を新しいモデルに貼っていた**
        （節点の数も合わない）。結果は受け取らない（`_on_solved`）。
        """
        if self._solve_is_outdated() and self.solver.isRunning():
            self.solver.cancel()
            self.log(tr("The model changed while solving, so that solve was cancelled"))

    def _on_progress(self, iteration: int, residual: float) -> None:
        if self._solve_is_outdated():
            return
        self.statusBar().showMessage(
            tr("Iteration {n}   relative residual {r:.3e}", n=iteration, r=residual)
        )
        self.convergence.append(residual)

    def _on_solved(self, solution) -> None:
        if self._solve_is_outdated():
            return
        # solve 自体はワーカースレッドだが、結果の取り込み（領域統計・表示用データの
        # 作り直し）はメインスレッドで、規模によっては数秒かかる
        with self.busy(tr("Loading the results")) as scope:
            self._take_solution(scope, solution)

    def _take_solution(self, scope, solution) -> None:
        self.session.set_solution(solution, self.solver.study)
        self.convergence.set_history(solution.history)
        self.checks_view.setPlainText(result_summary(self.session))
        scope.step(tr("Computing region statistics"))
        self.refresh_stats_table()
        self.bottom.setCurrentWidget(self.checks_view)
        self.log(
            tr(
                "Solved: {n} iterations, relative residual {r:.3e}, R = {ohm:.4g} Ω",
                n=solution.iterations, r=solution.residual, ohm=solution.impedance,
            )
        )
        # 完全電極モデルの電極は、板の電位と縁の集中を残す（SPEC §2.5）
        for e in solution.electrodes:
            if e["contact_impedance"] is not None:
                self.log(
                    "  "
                    + tr(
                        "{name}: plate {u:.6g} V, current density into the skin max {peak:.4g} A/m² "
                        "(mean {mean:.4g} A/m²)",
                        name=e["name"],
                        u=e["potential"],
                        peak=e["peak_current_density"],
                        mean=abs(e["mean_current_density"]),
                    )
                )
        for w in solution.warnings:
            self.log("  " + tr("[Warning] {text}", text=w))
        self.refresh_tree()
        self.page_result.reload()
        self.page_result.show_result_field()
        self.refresh_view()

    def _on_solve_failed(self, message: str) -> None:
        if self._solve_is_outdated():
            return
        self.log(tr("Solve failed:") + "\n" + message)
        QMessageBox.warning(self, tr("Solve"), message)

    def _on_solve_cancelled(self) -> None:
        """利用者が中断した。**失敗ではない**ので警告のダイアログは出さない。

        以前は失敗と同じ扱いで、「求解失敗」とログに残り、警告のダイアログも出ていた。
        """
        if self._solve_is_outdated():
            return  # 止めた理由は `_drop_outdated_solve` が知らせてある
        kept = (
            tr("the previous result is kept")
            if self.session.solution is not None
            else tr("there is no result")
        )
        self.log(tr("Solving was cancelled ({kept})", kept=kept))

    # --- 閉じる -------------------------------------------------------------

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt の規約
        """求解中なら止めてから、保存していない変更があれば確かめてから閉じる。

        以前は何も確かめずに閉じ、求解中だとスレッドが走ったままウィンドウが
        破棄されてプロセスが異常終了していた（終了コード 127）。
        """
        if self.ask_before_closing and not self._confirm_close():
            event.ignore()
            return
        self._stop_solver()
        super().closeEvent(event)

    def _confirm_close(self) -> bool:
        """閉じてよいか利用者に確かめる。やめるなら False。"""
        buttons = QMessageBox.StandardButton
        if self.solver is not None and self.solver.isRunning():
            answer = QMessageBox.question(
                self,
                tr("Solving"),
                tr("A solve is running. Cancel it and exit?"),
                buttons.Yes | buttons.No,
                buttons.No,
            )
            if answer != buttons.Yes:
                return False
        if self.session.is_modified():
            answer = QMessageBox.question(
                self,
                tr("Unsaved changes"),
                tr("The analysis settings have unsaved changes. Save them to a case file?"),
                buttons.Save | buttons.Discard | buttons.Cancel,
                buttons.Save,
            )
            if answer == buttons.Cancel:
                return False
            if answer == buttons.Save and not self.save_case_dialog():
                return False
        return True

    def _stop_solver(self) -> None:
        """走っている求解を止め、スレッドが終わるまで待つ（次の反復で止まる）。"""
        if self.solver is None or not self.solver.isRunning():
            return
        self.solver.cancel()
        self.run_busy(tr("Stopping the calculation"), self.solver.wait)

    # --- 表示 ---------------------------------------------------------------

    def refresh_all(self) -> None:
        # 全体をひとまとめに囲む。中の refresh_view も同じローディングを使うので、
        # 途中で消えて出直すような瞬きが起きない
        with self.busy(tr("Building the view")):
            self.refresh_tree()
            # 以前はメッシュページを読み直しておらず、起動直後と読み込み直後は
            # 右のパネルが空のままだった（ツリーをクリックするまで何も出ない）
            self.page_mesh.reload()
            self.page_result.reload()
            self.refresh_stats_table()
            self.refresh_view()

    def refresh_stats_table(self) -> None:
        """領域統計の表を作り直す（SPEC §5.2）。"""
        try:
            rows = region_stats_rows(self.session)
        except Exception:  # noqa: BLE001 - まだ解いていない場合など
            rows = []
        self.stats_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                self.stats_table.setItem(r, c, QTableWidgetItem(value))
        self.stats_table.resizeColumnsToContents()

    def refresh_tree(self) -> None:
        # 編集はほぼすべてここを通るので、結果が古くなったかもここで見直す
        self.tree.rebuild()
        self.refresh_result_status()

    def refresh_result_status(self) -> None:
        """結果を出したときから条件が変わっていたら、古い結果だと知らせる。

        結果は消さない（解き直すまで見比べられる）。代わりに、結果ページの帯・
        ステータスバー・ツリーの「結果」の 3 か所に、何が変わったかを出す。
        条件を戻せば（Undo を含む）知らせも消える。
        """
        changes = self.session.changes_since_solve()
        text = stale_result_message(changes)
        self.page_result.show_staleness(changes)
        self.stale_status.setText(
            tr("⚠ Results are for old conditions (F5 to solve again)") if changes else ""
        )
        self.stale_status.setToolTip(text)
        self.stale_status.setVisible(bool(changes))
        self.tree.show_staleness(bool(changes), text)

    def _warn_if_stale(self) -> None:
        """古い結果を書き出したら、そうだとログに残す（書き出したもの自体は正しい）。"""
        changes = self.session.changes_since_solve()
        if changes:
            self.log(
                "  "
                + tr(
                    "[Note] The exported result is for the conditions at the time of solving, "
                    "which differ from the current ones ({changes})",
                    changes=tr(", ").join(changes),
                )
            )

    def _on_tree_selection_changed(self) -> None:
        """ツリーの選択が変わった。選んだ項目のページを開き、3D ビューで強調する。"""
        selection = self.tree.settle_selection()
        if selection is None:
            return
        kind, keys = selection
        if kind != "electrode":
            # 電極のページを離れたら、体表面のクリック選択も終える。掛けたままだと、
            # 領域を見ている間の 3D ビューのクリックが、見えていない電極にパッチを足す
            self.page_electrode.stop_picking()
        if kind == "region":
            self.page_region.bind(keys)
            self.pages.setCurrentWidget(self.page_region)
            self.refresh_view(highlight_pid=keys)
            return
        if kind == "electrode":
            self.page_electrode.bind(keys[0])
            self.pages.setCurrentWidget(self.page_electrode)
            self.refresh_view(highlight_electrode=keys[0])
            return
        page = {"solver": self.page_solver, "result": self.page_result}.get(kind, self.page_mesh)
        page.reload()
        self.pages.setCurrentWidget(page)
        self.refresh_view()

    def _on_part_views_changed(self) -> None:
        """ツリーで領域・電極の見せ方（表示 / 半透明 / 非表示）を変えた。"""
        self.page_result.update_part_controls()
        self.refresh_view()

    def refresh_view(
        self,
        highlight_pid: int | list[int] | None = None,
        highlight_electrode: str | None = None,
    ) -> None:
        """3D ビューを描き直す。`highlight_pid` は 1 つでも複数（ツリーの複数選択）でもよい。

        VTK は他スレッドから触れないのでメインスレッドで行う。代わりに段階ごとに
        `scope.step()` で表示を進める（SPEC §6.4）。
        """
        if self.session.mesh is None:
            return
        if highlight_pid is None and highlight_electrode is None:
            # 何も指定されなければ、ツリーで選んでいる項目の強調を保つ。以前は結果の
            # 取り込みや表示の設定の変更で描き直すたびに、選んでいる電極・領域の強調が
            # 消えていた（ツリーでは選ばれたまま）
            highlight_pid, highlight_electrode = self.tree.highlighted()
        if isinstance(highlight_pid, int):
            highlight_pid = [highlight_pid]
        with self.busy(tr("Preparing the mesh")) as scope:
            iso_text = self.view.draw(
                scope, self.page_result.options(), highlight_pid, highlight_electrode
            )
            self.page_result.show_iso_level(iso_text)
