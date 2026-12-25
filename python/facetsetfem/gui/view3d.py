"""3D ビュー（SPEC §6.3）。

PyVista のプロッタを 1 つ持ち、体・断面・電極などを描く・視点を決める・カラーバーを置く。
**何を描くか**（面と、面に貼る値）は `scene.py` が Qt に依らず組み立て、ここは
**どう描くか**（色・不透明度・重ねる順・視点）だけを決める。右側のページやツリーは知らない。

VTK の癖（`clear()` が光源も消す、法線が無いと陰影が付かない、など）は SPEC §6.3 の
「何をどう描くか」にまとめてある。描画を触る前に読むこと。
"""

from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING, Callable

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkTextActor

from ..i18n import tr
from .fields import SHAPE_FIELD, field_by_key
from .scene import HIDDEN, TRANSPARENT, VISIBLE

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

    from .state import Session

__all__ = ["View3D", "scalar_bar_title"]

#: 色分けしないときの配色。**色は物理量のためにとっておく**ので、形は無彩色で見せる
SURFACE_COLOR = "#d7d9dc"
EDGE_COLOR = "#3a3f45"
NODE_COLOR = "#1b1e21"
NODE_SIZE = 4

#: 選択中の領域の色（無彩色の中で目を引くように）
REGION_COLOR = "#f08a24"

#: 電極の縁の色（役割ごと）。選んでいる電極は面を赤で塗り、ほかの電極は縁だけを描く
ELECTRODE_OUTLINE_COLORS = {"anode": "#c62828", "cathode": "#1e56b8"}

#: 体表面に出ていない領域を選んだとき、外側をどれだけ透かすか
BURIED_OPACITY = 0.25

#: カラーバーの体裁。横置きだと窓が狭いときに数字が重なって読めなくなる。
#: 位置と大きさは**カラーバー専用の描画領域**（`SCALAR_BAR_STRIP`）に対する割合
SCALAR_BAR = {
    "vertical": True,
    "position_x": 0.18,
    "position_y": 0.1,
    "width": 0.22,
    "height": 0.72,
    "n_labels": 5,
    "fmt": "%.3g",
    "title_font_size": 14,
    "label_font_size": 12,
    "unconstrained_font_size": True,
    "color": "#1b1e21",
}

#: カラーバーを出している間、3D ビューの右端のこの幅 [px] をカラーバー専用にする。
#: 以前はモデルと同じ描画領域に重ねていて、モデルの右側にかぶり、途中の目盛りが
#: 暗い色のモデルの上で読めなかった（窓が狭いとバーがモデルを横切った）
SCALAR_BAR_STRIP_PX = 130


def scalar_bar_title(key: str) -> str:
    """カラーバーの見出し。量と単位を 2 行に分ける（`"|J| [A/m2]"` → `"J\\n[A/m2]"`）。

    1 行だと細い帯に収まらず端が切れる。VTK の既定のフォントには日本語が無いので、
    見出しは表示量の鍵（英字）から作る。**縦棒は落とす**——VTK の既定のフォントでは
    `|` が描かれず、しかも複数行の左寄せが崩れる（実測）。大きさであることは
    結果ページの表示量の名前で分かる。
    """
    name, bracket, unit = key.partition(" [")
    name = name.replace("|", "").strip()
    # 帯に収まる長さ（"power density" の 13 文字）を超える名前は語の切れ目で折り返す
    # （"electrode current density" は 1 行だと "density" が帯の外に切れた）
    name = "\n".join(textwrap.wrap(name, width=SCALAR_BAR_TITLE_WIDTH)) or name
    return f"{name}\n[{unit}" if bracket else name


#: カラーバーの見出しの 1 行の文字数の上限
SCALAR_BAR_TITLE_WIDTH = 13

#: 値で色分けしているときの陰影。**色は値を表すので、陰影で色を変えすぎない。**
#: 形状表示と同じ強い陰影だと、光の当たらない側面が真っ黒に近くなり、同じ値でも
#: 面の向きで違う色に見えた。環境光を足して暗くなりすぎないようにし、形が読める
#: だけの陰影を残す
SCALAR_LIGHTING = {"ambient": 0.45, "diffuse": 0.55, "specular": 0.0}

#: 背景。うっすら階調をつけると、白いモデルの輪郭が背景に溶けない
BACKGROUND_BOTTOM = "#e9edf2"
BACKGROUND_TOP = "#fdfdfe"

#: 半透明にした領域・電極の不透明度（ツリーの見せ方の列。SPEC §6.3「パーツごとの表示」）
PART_TRANSPARENT_OPACITY = 0.3
PART_TRANSPARENT_LINE_OPACITY = 0.35

#: 断面スライスを出している間、体の外形をこの不透明度で薄く重ねる。板だけだと、
#: どこを切った断面なのか分からなかった
SECTION_CONTEXT_OPACITY = 0.12

#: 流線を重ねている間の外表面の不透明度。流線は体の中を通るので、外表面が
#: 不透明だと 1 本も見えない（以前は「重ねる」を入れても何も変わらなかった）
STREAMLINE_SURFACE_OPACITY = 0.3


def draw_on_top(actor) -> None:
    """体表面にぴったり重ねる面（電極・予告）を、奥行きの比較で必ず手前に出す。

    同じ高さの面どうしはどちらが描かれるかが決まらず（z-fighting）、塗りの予告が
    上面では体表面に負けて見えず、側面でだけ見えていた（2026-09 に実機で見つけた）。
    """
    mapper = actor.GetMapper()
    mapper.SetResolveCoincidentTopologyToPolygonOffset()
    mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2.0, -2.0)


class View3D:
    """3D ビュー。`MainWindow.view` として使う（ウィジェットは `plotter.interactor`）。"""

    #: 電極の強調表示に付ける名前。同じ名前で足し直すと差し替えになる
    ELECTRODE_ACTOR = "electrode-highlight"
    #: 塗る前の予告表示に付ける名前
    PREVIEW_ACTOR = "paint-preview"
    #: 置く前の電極の輪郭に付ける名前
    OUTLINE_ACTOR = "patch-outline"

    def __init__(self, parent: QWidget, session: Session, log: Callable[[str], None]) -> None:
        from pyvistaqt import QtInteractor

        self.session = session
        self._log = log
        #: 視点を合わせたメッシュ（`Session.mesh_serial`）。開き直したときだけ合わせ直す
        self._framed_mesh: int | None = None
        #: 合わせたときの描画領域と視点。帯の出入りで合わせ直してよいかの判断に使う
        self._framed_viewport: tuple | None = None
        self._framed_camera: tuple | None = None
        #: 断面・クリップを選ぶ前の視点（やめたときに戻す）
        self._camera_before_section: tuple | None = None

        self.plotter = QtInteractor(parent)
        # **ライトを明示的に置く。** pyvistaqt の描画器は光源を 1 つも持たず
        # （自動生成も切れている）、そのままだと陰影が付かないので、
        # どんな形も**のっぺりした影絵**になる。単体の Plotter と同じ
        # 三点照明キットを入れると、白一色でも形が読める
        self.plotter.enable_lightkit()
        self.plotter.set_background(BACKGROUND_BOTTOM, top=BACKGROUND_TOP)
        # 半透明の領域が何枚も重なっても前後を正しく描く（半透明の物が無ければ効かない）
        self.plotter.enable_depth_peeling()
        # カラーバー専用の描画領域（`_make_room_for_scalar_bar`）。背景はモデル側とそろえ、
        # マウス操作は受けない（受けると、ここでドラッグしたときに何も無い視点が回る）
        self._scalar_bar_renderer = vtkRenderer()
        self._scalar_bar_renderer.SetViewport(0.0, 0.0, 0.0, 0.0)
        self._scalar_bar_renderer.SetInteractive(False)
        self._scalar_bar_renderer.GradientBackgroundOn()
        self._scalar_bar_renderer.SetBackground(pv.Color(BACKGROUND_BOTTOM).float_rgb)
        self._scalar_bar_renderer.SetBackground2(pv.Color(BACKGROUND_TOP).float_rgb)
        self.plotter.ren_win.AddRenderer(self._scalar_bar_renderer)

    # --- 描く ---------------------------------------------------------------

    def draw(
        self,
        scope,
        options: dict,
        highlight_pids: list[int] | None = None,
        highlight_electrode: str | None = None,
    ) -> str:
        """ビューを描き直す。`options` は結果ページの表示の設定（`ResultPage.options`）。

        等値面を描いたときは、しきい値の説明を返す（結果ページに出す）。それ以外は空文字。

        描く順は、体（層ごと）→ 節点 → 流線 → 断面のときの体の外形 → 選んだ領域 → 電極。
        重ねる順が見え方を決めるので、足す順は変えないこと。
        """
        self.plotter.clear()
        # **clear() は光源も消す。** 置き直さないと以降ずっと陰影が付かず、
        # どんな形も影絵になる（気づきにくいので、描き直しのたびに入れ直す）
        self.plotter.enable_lightkit()
        mode = options["mode"]

        # **体積メッシュではなく外表面を描く**（SPEC §6.3）。
        # 頭部モデルで 2.7 秒 → 0.09 秒。しかも法線が付くので形が読める。
        # 断面・クリップ・等値面が空だったときの代わりの表示もこれで足りる
        surface = self.session.scene.display_surface(options["field"])
        target, scalars, iso_text = self._view_target(scope, options, surface)
        # 領域ごとに表示・半透明・非表示を選んでいれば、描く面を領域で分ける
        customised = self.session.scene.regions_customised() and mode != "isosurface"
        regions, buried = self._highlighted_regions(scope, highlight_pids or [], mode)
        lines = self._traced_streamlines(scope, options)
        # 流線が引けたら外表面を透かす（流線は体の中を通るので、外表面が不透明だと
        # 1 本も見えない）。断面は板なので透かさなくても見える
        see_through = lines is not None and lines.n_cells > 0 and mode in ("volume", "clip")
        opacity = (
            BURIED_OPACITY if buried else STREAMLINE_SURFACE_OPACITY if see_through else 1.0
        )
        layers = [(target, opacity)]
        if customised:
            layers = self._part_layers(target, surface, mode, options["field"], opacity)
        clim = None
        if scalars is not None:
            shown = self.session.scene.shown_region_pids() if customised and options["fit_range"] else None
            clim = self.session.scene.field_range(scalars, shown) or self.session.scene.field_range(scalars)

        scope.step(tr("Building the view"))
        self._add_body_layers(layers, scalars, clim, options)
        if lines is not None and lines.n_cells:
            self.plotter.add_mesh(lines, color="black", line_width=2, reset_camera=False)
        if mode == "slice" and target is not surface:
            self.plotter.add_mesh(
                surface,
                color=SURFACE_COLOR,
                opacity=SECTION_CONTEXT_OPACITY,
                pickable=False,
                reset_camera=False,
            )
        for region in regions:
            draw_on_top(
                self.plotter.add_mesh(
                    region, color=REGION_COLOR, show_edges=False, pickable=False, reset_camera=False
                )
            )
        self._add_electrodes(scope, options, highlight_electrode)

        scope.step(tr("Rendering"))
        self.plotter.add_axes()
        self._make_room_for_scalar_bar()
        self._frame_new_mesh()
        self.plotter.render()
        return iso_text

    def _view_target(self, scope, options, surface):
        """表示モードに応じて描く面を作り、`(面, 色分けに使う配列名, 等値面の説明)` を返す。

        全体表示は外表面、断面・クリップは切り口、等値面は等値面。切り口や等値面が
        空だったら外表面で代える。色分けしないとき（形状表示・面に値が無い）は配列名が None。
        """
        scalars = options["field"]
        mode = options["mode"]
        target = surface
        iso_text = ""
        if mode in ("slice", "clip"):
            # 切り口は Rust 側で作る。体積メッシュは組み立てない（SPEC §6.3）
            scope.step(tr("Cutting the section"))
            target = self.session.scene.section(
                mode, options["slice_normal"], options["slice_position"], scalars
            )
        elif mode == "isosurface":
            field = field_by_key(scalars)
            quantity = field.iso_quantity if field else None
            if quantity is None:
                self._log(tr("This quantity has no isosurface (e.g. region PID). Showing the whole body."))
            else:
                lo, hi = self.session.scene.value_range(quantity)
                level = lo + (hi - lo) * options["iso_level"]
                # **表示量の鍵で貼る。** 見出しと色の範囲（モデル全体の値域）が全体表示と
                # 同じになり、等値面の色が「値域のどこを切ったか」を示す。以前は内部名
                # （`j_magnitude`）で貼っていたので色の範囲を引けず、範囲が等値面の値
                # ＝しきい値 1 点に潰れて、カラーバーの目盛りが全部同じ数字になっていた
                target = self.session.scene.iso_surface(quantity, level, name=scalars)
                iso_text = tr("Current threshold: {level:.4g} ({field})", level=level, field=tr(field.label))
        if target.n_cells == 0:
            target = surface
        if scalars == SHAPE_FIELD or scalars not in target.array_names:
            scalars = None  # 色分けなし（PID には大小の意味が無い）
        return target, scalars, iso_text

    def _part_layers(self, target, surface, mode: str, field: str, opacity: float) -> list:
        """領域ごとの見せ方に従って、描く面を `[(面, 不透明度), …]` に分ける。

        - 全体表示: 外表面の代わりに、表示・半透明の領域の境界面を描く（非表示の領域は
          描かないので、その内側の領域が見える）
        - 断面・クリップ: 切り口と残った面を、それぞれの三角形の領域で振り分ける
        """
        scene = self.session.scene
        if mode == "volume" and target is surface:
            parts = scene.part_surfaces(field)
        else:
            parts = scene.split_by_view(target)
        layers = []
        if VISIBLE in parts:
            layers.append((parts[VISIBLE], opacity))
        if TRANSPARENT in parts:
            layers.append((parts[TRANSPARENT], min(opacity, PART_TRANSPARENT_OPACITY)))
        return layers

    def _highlighted_regions(self, scope, pids, mode):
        """強調する領域の面を用意し、`(面の一覧, 体表面に出ていない領域があるか)` を返す。

        **体表面に出ていない領域**（頭部モデルの大半がそう）は、外側を半透明にしないと
        見えない。全体表示でそういう領域を選んでいたら、呼び出し側が外表面を透かす。
        """
        regions = []
        buried = False
        if pids:
            scope.step(tr("Extracting the selected regions"))
        for pid in pids:
            region = self.session.scene.region_polydata(pid)
            if region.n_cells == 0:
                # 体表面に出ていない領域。境界面を Rust 側で取り出す（体積メッシュは作らない）
                region = self.session.scene.region_boundary(pid)
                buried = buried or (region.n_cells > 0 and mode == "volume")
            if region.n_cells:
                regions.append(region)
        return regions, buried

    def _traced_streamlines(self, scope, options):
        """流線を引く。引かない設定・まだ解いていない・失敗したときは None。"""
        if not options["streamlines"] or self.session.solution is None:
            return None
        scope.step(tr("Tracing streamlines"))
        try:
            seeds = self.session.faces.default_seed_points(options["n_seeds"])
            return self.session.scene.streamlines(seeds)
        except Exception as exc:  # noqa: BLE001
            self._log(tr("Could not trace streamlines: {error}", error=exc))
            return None

    def _add_body_layers(self, layers, scalars, clim, options) -> None:
        """体の面（層ごと）と、その稜線・節点を足す。"""
        edges = options["edges"]
        # **視点は利用者のものとして保つ。** pyvista の add_mesh は既定で視点を
        # 合わせ直すことがあるので、どれも reset_camera=False で足し、モデル全体に
        # 合わせ直すのは新しいメッシュを開いたときだけにする（`_frame_new_mesh`）
        for layer, layer_opacity in layers:
            # 2 次要素の面は 4 枚の三角形に割って描くので、稜線は元の要素の辺だけを線で足す
            # （show_edges に任せると分割の線まで出る。`Scene.element_edges`）
            element_edges = self.session.scene.element_edges(layer) if edges else None
            if element_edges is not None:
                self.plotter.add_mesh(
                    element_edges,
                    color=EDGE_COLOR,
                    line_width=1,
                    opacity=layer_opacity,
                    reset_camera=False,
                )
            layer_edges = edges and element_edges is None
            if scalars is None:
                # 色分けなし。形は**陰影と稜線**で見せる（SPEC §6.3）
                self.plotter.add_mesh(
                    layer,
                    color=SURFACE_COLOR,
                    show_edges=layer_edges,
                    edge_color=EDGE_COLOR,
                    line_width=1,
                    specular=0.25,
                    specular_power=18,
                    smooth_shading=False,
                    opacity=layer_opacity,
                    reset_camera=False,
                )
            else:
                self.plotter.add_mesh(
                    layer,
                    scalars=scalars,
                    cmap=options["cmap"],
                    show_edges=layer_edges,
                    edge_color=EDGE_COLOR,
                    clim=clim,
                    scalar_bar_args=SCALAR_BAR,
                    categories=scalars == "PID",
                    opacity=layer_opacity,
                    reset_camera=False,
                    **SCALAR_LIGHTING,
                )
        if options["nodes"] and layers:
            self.plotter.add_mesh(
                layers[0][0],
                style="points",
                color=NODE_COLOR,
                point_size=NODE_SIZE,
                render_points_as_spheres=True,
                lighting=False,
                reset_camera=False,
            )

    def _add_electrodes(self, scope, options, highlight_electrode) -> None:
        """電極を足す。選んでいる電極は面を塗り、ほかの電極は縁を役割の色で描く。

        クリップでは電極の縁と面も同じ平面で切る（切り落とした側に宙に浮いて見えないように）。
        """
        clip_plane = (
            self.session.scene.section_plane(options["slice_normal"], options["slice_position"])
            if options["mode"] == "clip"
            else None
        )

        def clipped(poly):
            if clip_plane is None or not poly.n_cells:
                return poly
            origin, normal = clip_plane
            return poly.clip(normal=normal, origin=origin)

        # 非表示にした電極は描かない（選んで編集している電極だけは、非表示でも面を塗る）
        for spec in self.session.study.electrodes:
            view = self.session.scene.electrode_view(spec.name)
            if spec.name == highlight_electrode or view == HIDDEN:
                continue
            outline = clipped(self.session.faces.outline(spec.name))
            if outline.n_cells:
                self.plotter.add_mesh(
                    outline,
                    color=ELECTRODE_OUTLINE_COLORS.get(spec.role, "black"),
                    line_width=3,
                    lighting=False,
                    pickable=False,
                    reset_camera=False,
                    opacity=PART_TRANSPARENT_LINE_OPACITY if view == TRANSPARENT else 1.0,
                )
        if highlight_electrode is not None:
            scope.step(tr("Extracting the electrode faces"))
            faces = clipped(self.session.faces.polydata(highlight_electrode))
            if faces.n_cells:
                faded = self.session.scene.electrode_view(highlight_electrode) == TRANSPARENT
                draw_on_top(
                    self.plotter.add_mesh(
                        faces,
                        color="red",
                        opacity=0.5 if faded else 1.0,
                        reset_camera=False,
                    )
                )

    # --- 電極の面だけの描き直し -----------------------------------------------

    def draw_electrode_highlight(self, name: str | None) -> None:
        """選んでいる電極の面だけを描き直す（ビュー全体は作り直さない）。"""
        self.plotter.remove_actor(self.ELECTRODE_ACTOR, render=False)
        faces = self.session.faces.polydata(name) if name else None
        if faces is not None and faces.n_cells:
            actor = self.plotter.add_mesh(
                faces,
                color="red",
                opacity=1.0,
                name=self.ELECTRODE_ACTOR,
                reset_camera=False,
                pickable=False,
            )
            draw_on_top(actor)
        self.plotter.render()

    def show_paint_preview(self, polydata, erase: bool, outline=None) -> None:
        """これから塗られる（消される）範囲を薄く出す。

        `outline` を渡すと、置こうとしている電極の形の輪郭（閉じた折れ線。
        `ElectrodeFaces.outline_polydata`）も重ねる。
        面は 1 枚単位で入るか外れるかなので、面だけでは本来の形が読めない。
        """
        if polydata is None or not polydata.n_cells:
            self.clear_paint_preview()
            return
        draw_on_top(
            self.plotter.add_mesh(
                polydata,
                color="#2a5adb" if erase else "#ff8c1a",
                opacity=0.55,
                name=self.PREVIEW_ACTOR,
                reset_camera=False,
                pickable=False,
            )
        )
        if outline is not None and outline.n_points:
            self.plotter.add_mesh(
                outline,
                color="#b34700",
                line_width=3,
                name=self.OUTLINE_ACTOR,
                reset_camera=False,
                pickable=False,
            )
        else:
            self.plotter.remove_actor(self.OUTLINE_ACTOR, render=False)
        self.plotter.render()

    def clear_paint_preview(self) -> None:
        shown = [
            name
            for name in (self.PREVIEW_ACTOR, self.OUTLINE_ACTOR)
            if self.plotter.actors.get(name) is not None
        ]
        for name in shown:
            self.plotter.remove_actor(name, render=False)
        if shown:
            self.plotter.render()

    # --- 視点 ---------------------------------------------------------------

    def _frame_new_mesh(self) -> None:
        """新しいメッシュを開いた直後だけ、視点をモデル全体に合わせる。

        以前は描き直すたびに `reset_camera()` を呼んでいて、ツリーで項目を選ぶ・
        カラーマップや稜線を切り替える・断面のスライダーを動かすたびに、
        **拡大して見ていたところからモデル全体の表示に戻されていた**（向きは保たれる）。
        全体に戻したいときは 3D ビューで r キーを押す（pyvista の既定）。
        """
        camera = self.plotter.renderer.GetActiveCamera()
        viewport = tuple(self.plotter.renderer.GetViewport())
        untouched = self._framed_camera == self.camera_state(camera)
        if self._framed_mesh == self.session.mesh_serial and not (
            # カラーバーの帯が出た・消えたときは、描く幅が変わるので合わせ直す。
            # ただし利用者が視点を動かしていないときだけ（動かしていれば、その視点を保つ）
            untouched and viewport != self._framed_viewport
        ):
            # 表示するものが変わる（等値面・断面など）ので、手前と奥の切り取りだけ合わせ直す
            self.plotter.renderer.reset_camera_clipping_range()
            return
        if self._framed_mesh != self.session.mesh_serial:
            self._camera_before_section = None  # 前のモデルの視点には戻さない
        self._framed_mesh = self.session.mesh_serial
        self._framed_viewport = viewport
        self.plotter.reset_camera()
        self._framed_camera = self.camera_state(camera)

    def view_section(self, kind: str, axis: str) -> None:
        """断面・クリップを選んだ・法線を変えたときに、それが見える向きに視点を向ける。

        利用者が表示モードや法線を選んだときだけ呼ぶ（位置のスライダーでは呼ばない。
        スライダーを動かすたびに視点が変わると、見比べられない）。
        """
        if self.session.mesh is None:
            return
        camera = self.plotter.renderer.GetActiveCamera()
        if self._camera_before_section is None:
            self._camera_before_section = self.camera_state(camera)
        toward, up = self.session.scene.section_view(kind, axis)
        lo, hi = self.session.scene.model_box()
        centre = 0.5 * (lo + hi)
        camera.SetFocalPoint(*centre)
        camera.SetPosition(*(centre + float(np.linalg.norm(hi - lo)) * np.asarray(toward)))
        camera.SetViewUp(*up)
        self.plotter.reset_camera(bounds=[lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]])
        self._framed_viewport = tuple(self.plotter.renderer.GetViewport())
        self._framed_camera = self.camera_state(camera)
        self.plotter.render()

    def leave_section(self) -> None:
        """断面・クリップをやめた。断面を選ぶ前の視点に戻す。

        断面用の視点（真上から・真横から）のまま全体表示に戻ると、体を見る向きとして
        不自然だった。断面を見ている間に利用者が視点を動かしていたら、その視点を保つ。
        """
        saved, self._camera_before_section = self._camera_before_section, None
        camera = self.plotter.renderer.GetActiveCamera()
        if saved is None or self.camera_state(camera) != self._framed_camera:
            return
        position, focal, up, angle, scale = saved
        camera.SetPosition(*position)
        camera.SetFocalPoint(*focal)
        camera.SetViewUp(*up)
        camera.SetViewAngle(angle)
        camera.SetParallelScale(scale)
        self.plotter.renderer.reset_camera_clipping_range()
        self._framed_camera = self.camera_state(camera)
        self.plotter.render()

    def screen_right(self) -> list[float]:
        """いまの視点での画面の横方向（世界座標の単位ベクトル）。

        矩形の電極を「画面に対してまっすぐ」置くために、幅の辺の向きとして使う
        （SPEC §11.1）。ケースファイルにはこのベクトルそのものが残るので、
        カメラを動かしても置いた電極の向きは変わらない。
        """
        camera = self.plotter.renderer.GetActiveCamera()
        right = np.cross(camera.GetDirectionOfProjection(), camera.GetViewUp())
        return [float(v) for v in right / np.linalg.norm(right)]

    @staticmethod
    def camera_state(camera) -> tuple:
        return (
            camera.GetPosition(),
            camera.GetFocalPoint(),
            camera.GetViewUp(),
            camera.GetViewAngle(),
            camera.GetParallelScale(),
        )

    # --- カラーバー ---------------------------------------------------------

    def _make_room_for_scalar_bar(self) -> None:
        """カラーバーを右端の専用の描画領域へ移し、モデルの描画領域をその分だけ狭める。

        カラーバーは 2D の重ね描きなので、同じ描画領域に置くとモデルにかぶる。
        別のレンダラに移せば、モデルとは決して重ならない（視点は変えない）。
        カラーバーが無いときはモデルの描画領域を全幅に戻す。
        """
        strip = self._scalar_bar_renderer
        strip.RemoveAllViewProps()
        bars = list(self.plotter.scalar_bars.values())
        for bar in bars:
            # AddActor2D / RemoveActor2D は VTK 9.7 で無くなった。どの版にもある
            # AddViewProp / RemoveViewProp を使う（2D の重ね描きも同じ一覧に入る）
            self.plotter.renderer.RemoveViewProp(bar)
            strip.AddViewProp(bar)
            # 見出しは VTK のカラーバーに描かせない。バーの幅に合わせて右寄せ・縮小され、
            # 細い帯では端が切れた。帯の左上に、左寄せの文字として置く
            title = scalar_bar_title(bar.GetTitle())  # 管理の鍵は表示量の鍵のまま
            bar.SetTitle("")
            strip.AddViewProp(self._scalar_bar_title_actor(title))
        width = max(self.plotter.interactor.width(), 1)
        right = 1.0 - min(SCALAR_BAR_STRIP_PX / width, 0.4) if bars else 1.0
        self.plotter.renderer.SetViewport(0.0, 0.0, right, 1.0)
        strip.SetViewport(right, 0.0, 1.0, 1.0) if bars else strip.SetViewport(0.0, 0.0, 0.0, 0.0)

    @staticmethod
    def _scalar_bar_title_actor(title: str):
        """カラーバーの帯の左上に置く見出し（左寄せ・上揃え）。"""
        actor = vtkTextActor()
        actor.SetInput(title)
        prop = actor.GetTextProperty()
        prop.SetFontSize(SCALAR_BAR["title_font_size"])
        prop.SetColor(pv.Color(SCALAR_BAR["color"]).float_rgb)
        prop.SetJustificationToLeft()
        prop.SetVerticalJustificationToTop()
        actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        actor.SetPosition(0.08, 0.92)
        return actor
