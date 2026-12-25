"""ソルバのページ（前処理・収束判定・要素の次数）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QComboBox, QFormLayout, QLabel, QLineEdit, QSpinBox

from ... import backend_choices, describe_gpus, preconditioner_choices
from ...i18n import tr
from ..summary import STALE_COLOR
from .base import ScrollPage

if TYPE_CHECKING:
    from ..main_window import MainWindow


def tolerance_problem(text: str) -> str | None:
    """収束判定の入力の不備（無ければ None）。範囲はコアの検証（`Case::validate`）と同じ。"""
    try:
        value = float(text)
    except ValueError:
        return tr(
            'Cannot read "{text}" as a number. Enter a value such as 1e-10. The previous value was restored.',
            text=text.strip(),
        )
    if not 0.0 < value < 1.0:
        return tr(
            "The tolerance {value:g} is out of range. Use a relative residual between 0 and 1 "
            "(default 1e-10). The previous value was restored.",
            value=value,
        )
    return None


class SolverPage(ScrollPage):
    """ソルバ設定（SPEC §4.3）。"""

    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        self._loading = False

        layout = self.body_layout
        layout.addWidget(QLabel("<b>" + tr("Solver settings") + "</b>"))
        form = QFormLayout()
        self.tolerance = QLineEdit()
        self.max_iterations = QSpinBox()
        self.max_iterations.setRange(1, 10_000_000)
        self.preconditioner = QComboBox()
        self.preconditioner.addItems(preconditioner_choices())
        self.backend = QComboBox()
        self.backend.addItems(backend_choices())
        self.reference = QComboBox()
        self.reference.addItems(["zero_mean", "cathode_mean"])
        # 要素の次数（SPEC §2.3）。2 は 1 次の四面体メッシュを 2 次に上げて解く
        self.element_order = QComboBox()
        self.element_order.addItems(
            [tr("1 (first-order elements)"), tr("2 (second-order elements)")]
        )
        form.addRow(tr("Element order"), self.element_order)
        form.addRow(tr("Relative residual tolerance"), self.tolerance)
        form.addRow(tr("Maximum iterations"), self.max_iterations)
        form.addRow(tr("Preconditioner"), self.preconditioner)
        form.addRow(tr("Compute backend"), self.backend)
        form.addRow(tr("Potential reference"), self.reference)
        layout.addLayout(form)
        # 収束判定が読めない・範囲外のとき、その場で理由を出す（値は元に戻す）
        self.tolerance_error = QLabel("")
        self.tolerance_error.setWordWrap(True)
        self.tolerance_error.setStyleSheet(f"color: {STALE_COLOR};")
        self.tolerance_error.setVisible(False)
        layout.addWidget(self.tolerance_error)
        self.element_order_note = QLabel(
            tr(
                "Second order adds a node at the middle of every edge of the tetrahedral mesh "
                "(about 7-8 times as many nodes). The potential becomes quadratic inside each "
                "element, so the field is more accurate on the same mesh. Electrodes and regions "
                "stay as they are (SPEC §2.3)."
            )
        )
        self.element_order_note.setWordWrap(True)
        layout.addWidget(self.element_order_note)
        layout.addWidget(
            QLabel(
                tr(
                    "The gauge is fixed by projection (zero mean).\n"
                    "Pinning a single node distorts the solution and is not used (SPEC §2.2)."
                )
            )
        )
        # どのバックエンドでも答えはビット単位で同じ（CLAUDE.md 設計原則 1）。
        # 迷わせないよう、そのことと GPU の有無をここに書いておく
        self.environment = QLabel(describe_gpus())
        self.environment.setWordWrap(True)
        layout.addWidget(
            QLabel(
                tr(
                    "Changing the backend does not change a single bit of the result (only the speed).\n"
                    "The preconditioner is different: it changes the iteration path, so the answer\n"
                    "varies within the tolerance. amg (algebraic multigrid) makes the iteration count\n"
                    "almost independent of mesh fineness, but each iteration costs more. It pays off\n"
                    "on fine meshes (SPEC §4.5)."
                )
            )
        )
        layout.addWidget(self.environment)
        layout.addStretch(1)

        self.tolerance.editingFinished.connect(self._commit)
        self.max_iterations.valueChanged.connect(self._commit)
        self.preconditioner.currentTextChanged.connect(self._commit)
        self.backend.currentTextChanged.connect(self._commit)
        self.reference.currentTextChanged.connect(self._commit)
        self.element_order.currentIndexChanged.connect(self._commit_element_order)

    def reload(self) -> None:
        study = self.window.session.study
        if study is None:
            return
        self._loading = True
        self.tolerance_error.setVisible(False)
        self.tolerance.setText(f"{study.solver.tolerance:g}")
        self.max_iterations.setValue(study.solver.max_iterations)
        # ケースファイルに選択肢に無い値（`node:<ID>` の基準電位など）が入っていたときに、
        # 黙って既定値へ戻さない。戻すと、ほかの項目を触った時点で上書きされて消える
        for combo, value in (
            (self.preconditioner, study.solver.preconditioner),
            (self.backend, study.solver.backend),
            (self.reference, study.output.reference_potential),
        ):
            if combo.findText(value) < 0:
                combo.addItem(value)
            combo.setCurrentText(value)
        # もともと 2 次のメッシュ（10 節点の CTETRA）は 1 次に下げられないので選ばせない
        from_file = self.window.session.file_element_order()
        self.element_order.setCurrentIndex(max(study.element_order, from_file) - 1)
        self.element_order.setEnabled(from_file == 1)
        self._loading = False

    def _commit(self) -> None:
        study = self.window.session.study
        if study is None or self._loading:
            return
        self.window.checkpoint(tr("Change solver settings"))
        problem = tolerance_problem(self.tolerance.text())
        if problem is None:
            study.solver.tolerance = float(self.tolerance.text())
        else:
            # 以前は負の値や 1 以上も黙って受け付け（F5 を押すまで何も言わない）、
            # 数値でなければ黙って元に戻していた
            self.tolerance.setText(f"{study.solver.tolerance:g}")
        self.tolerance_error.setText(problem or "")
        self.tolerance_error.setVisible(problem is not None)
        study.solver.max_iterations = self.max_iterations.value()
        study.solver.preconditioner = self.preconditioner.currentText()
        study.solver.backend = self.backend.currentText()
        study.output.reference_potential = self.reference.currentText()
        # ツリーは作り直さないので、結果が古くなったかをここで見直す
        self.window.refresh_result_status()

    def _commit_element_order(self) -> None:
        """要素の次数を変える。メッシュを入れ替えるので、結果は捨てて描き直す。"""
        study = self.window.session.study
        if study is None or self._loading:
            return
        order = self.element_order.currentIndex() + 1
        if order == study.element_order:
            return
        self.window.checkpoint(tr("Change the element order"))
        study.element_order = order
        self.window.apply_element_order()
