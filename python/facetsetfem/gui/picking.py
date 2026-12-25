"""3D ビューで体表面を選ぶマウス操作（SPEC §11.1）。

左クリック（動かさない）  = いまのモードで 1 回塗る / 消す
左ドラッグ                = これまで通り回転する
Shift + 左ドラッグ        = 塗る
Alt + 左ドラッグ          = 消す

**ドラッグをそのまま塗りに使ってはいけない。** 回転を奪うと、頭の反対側に
電極を置くために毎回モードを切り替えることになる。修飾キーを押している間
だけ塗るなら、道具を持ち替えずに回しながら塗れる。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vtkmodules.vtkRenderingCore import vtkWorldPointPicker

if TYPE_CHECKING:
    from .view3d import View3D

__all__ = ["SurfacePicking"]


class SurfacePicking:
    """体表面の点を、クリック・ドラッグで拾う。`MainWindow.picking` として使う。"""

    #: これ以上動いたらクリックではなくドラッグとみなす [px]
    DRAG_THRESHOLD = 3

    def __init__(self, view: View3D) -> None:
        self._view = view
        self._on_pick = None  # (point, erase|None) -> None
        self._on_hover = None  # (point|None) -> None
        self._on_stroke_end = None  # () -> None
        self._observers: list[int] = []
        self._world_picker = None
        self._painting: str | bool = False
        self._press_position = (0, 0)
        self._left_down = False
        self._rotating = False

    def begin(self, on_pick, on_hover=None, on_stroke_end=None) -> None:
        """3D ビューのクリックで体表面の点を拾うモードに入る。

        - `on_pick(点, 消すか)`: 塗る・置く。クリックなら 2 つ目は None（いまのモードに従う）
        - `on_hover(点 | None)`: ボタンを押さずに動いた。モデルの外なら None
        - `on_stroke_end()`: 1 なぞりが終わった

        入ったままもう一度呼んでもよい（受け手だけが替わる）。ビューを描き直しても
        （`plotter.clear()`）モードは続く。観測はアクタではなくマウスの入り口に付けている。
        """
        self._on_pick = on_pick
        self._on_hover = on_hover
        self._on_stroke_end = on_stroke_end
        self._connect()

    def end(self) -> None:
        """クリック選択を終え、通常の操作に戻す。"""
        self._on_pick = None
        self._on_hover = None
        self._on_stroke_end = None
        self._disconnect()

    @property
    def is_active(self) -> bool:
        """クリック選択のモードに入っているか。"""
        return self._on_pick is not None

    @property
    def is_painting(self) -> bool:
        """いま筆でなぞっている最中か。"""
        return bool(self._painting)

    def _connect(self) -> None:
        """マウスのイベントを受け取り始める（受け取っていれば何もしない）。

        **VTK のイベントを自前で拾う。** PyVista の `enable_point_picking` は
        クリック 1 回しか扱えず、ドラッグで塗る・ホバーで予告するができない。
        ピック自体は世界座標ピッカー（深度バッファ）で行う——既定のセルピッカーは
        表示中のメッシュに光線を飛ばすので、411 万セルの頭部モデルでは
        1 クリック 2.6 秒かかる。深度バッファからの逆変換なら 0.01 秒で、
        ずれは実測 0.4〜1.8 mm。**選んだ点は最寄りの面を決めるためだけに使い、
        電極の広がりは半径（cm 級）が決める**ので、この差は効かない（SPEC §11.1）。
        """
        if self._observers:
            return
        self._world_picker = vtkWorldPointPicker()
        iren = self._view.plotter.iren.interactor
        # 優先度を上げて、回転などの既定の操作より先に受け取る
        self._observers = [
            iren.AddObserver("LeftButtonPressEvent", self._on_mouse_press, 10.0),
            iren.AddObserver("MouseMoveEvent", self._on_mouse_move, 10.0),
            iren.AddObserver("LeftButtonReleaseEvent", self._on_mouse_release, 10.0),
        ]

    def _disconnect(self) -> None:
        """イベントを既定の処理に返し、途中の操作と予告の表示を片づける。"""
        iren = self._view.plotter.iren.interactor
        for tag in self._observers:
            iren.RemoveObserver(tag)
        self._observers = []
        self._painting = False
        self._left_down = False
        self._rotating = False
        self._view.clear_paint_preview()

    # --- マウスの扱い -------------------------------------------------------

    def _on_mouse_press(self, iren, _event) -> None:
        """左ボタンを押した。**ここではまだ回転を始めさせない。**

        VTK の既定のスタイルは押した瞬間に回転を開始し、そのときイベントの
        フォーカスを掴んでしまう。すると「離した」がこちらに届かず、
        **動かさずに離す＝クリック**を見分けられない。いったん押下を受け止め、
        実際に動いたと分かった時点で回転を始めさせる。
        """
        self._press_position = self._mouse_position()
        self._left_down = True
        self._rotating = False
        mode = self._paint_mode(iren)
        self._painting = mode or False
        if mode is not None:
            point = self._pick_world_point()
            if point is not None:
                self._on_pick(point, mode == "erase")
        self._abort(iren, 0)

    def _on_mouse_move(self, iren, _event) -> None:
        if self._painting:
            point = self._pick_world_point()
            if point is not None:
                self._on_pick(point, self._painting == "erase")
            self._abort(iren, 1)
            return
        if self._left_down:
            if not self._rotating and self._moved_enough():
                # ドラッグと分かった。ここから既定の回転を始めてもらう
                self._rotating = True
                self._view.clear_paint_preview()
                iren.GetInteractorStyle().OnLeftButtonDown()
            if not self._rotating:
                self._abort(iren, 1)
            return
        if self._on_hover is not None:
            self._on_hover(self._pick_world_point())

    def _on_mouse_release(self, iren, _event) -> None:
        was_painting, rotating = self._painting, self._rotating
        self._left_down = False
        self._painting = False
        self._rotating = False
        if rotating:
            return  # 回転はスタイルに任せる
        self._abort(iren, 2)
        if was_painting:
            # ストロークの間は強調表示だけを更新している。
            # 離した時点で面積・電流密度・一覧をまとめて作り直す
            if self._on_stroke_end is not None:
                self._on_stroke_end()
            return
        # 動かさずに離したならクリック。いまのモードで 1 回置く
        if not self._moved_enough():
            point = self._pick_world_point()
            if point is not None:
                self._on_pick(point, None)

    def _abort(self, iren, index: int) -> None:
        """このイベントを既定の処理（回転など）に渡さない。"""
        iren.GetCommand(self._observers[index]).SetAbortFlag(1)

    def _moved_enough(self) -> bool:
        x0, y0 = self._press_position
        x1, y1 = self._mouse_position()
        return max(abs(x1 - x0), abs(y1 - y0)) > self.DRAG_THRESHOLD

    def _mouse_position(self):
        iren = self._view.plotter.iren.interactor
        return iren.GetEventPosition()

    def _pick_world_point(self):
        """カーソルの下の点（世界座標）。モデルの上でなければ None。"""
        if self._world_picker is None:
            return None
        x, y = self._mouse_position()
        self._world_picker.Pick(x, y, 0, self._view.plotter.renderer)
        point = self._world_picker.GetPickPosition()
        return point if self._view.session.faces.is_on_the_model(point) else None

    @staticmethod
    def _paint_mode(iren) -> str | None:
        """修飾キーから塗り方を決める。押していなければ None。"""
        if iren.GetShiftKey():
            return "add"
        if iren.GetAltKey():
            return "erase"
        return None
