"""プロパティパネルのページの土台。"""

from __future__ import annotations

from PySide6.QtWidgets import QFrame, QScrollArea, QVBoxLayout, QWidget


class ScrollPage(QScrollArea):
    """プロパティパネルのページの土台。**縦に収まらなければスクロールする。**

    以前はふつうのウィジェットで、中身がパネルの高さに収まらないと、Qt が欄を
    押しつぶす（結果ページで「古い結果」の帯が出ると法線の欄が潰れた）か、
    ウィンドウの最小の高さが中身に引っぱられて**ウィンドウが勝手に縦に伸びた**
    （電極ページで矩形を選んでパッチを置くと 900 px を超え、1100 × 700 に
    縮めようとしても 894 px より低くならなかった）。ページの中身は `body_layout` に並べる。
    """

    def __init__(self) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        self.setWidget(body)
        self.body_layout = QVBoxLayout(body)
