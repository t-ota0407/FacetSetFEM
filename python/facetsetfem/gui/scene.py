"""3D ビューに描くデータの組み立て（SPEC §6.3）。

[`Session`] が開いているモデルと結果から、体の面・断面・等値面・流線などを pyvista の形で作る。
**Qt に依存しない**。何色でどう描くか（アクタ・視点・カラーバー）は `view3d.py` の仕事で、
ここは「どの面にどの値を貼るか」だけを決める。

重いデータ（外表面、領域の境界面、結果の配列）は 1 度作って使い回す。捨てる時機は、
モデルが変わったとき（`forget_model`）と結果が変わったとき（`forget_solution`）の 2 つだけ。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyvista as pv

from .fields import DISPLAY_FIELDS, FIELD_ARRAYS, DisplayField, field_by_key

if TYPE_CHECKING:
    from .state import Session

__all__ = ["HIDDEN", "TRANSPARENT", "VISIBLE", "Scene", "shaded", "triangles_polydata"]

#: 領域・電極ごとの見せ方（SPEC §6.3「パーツごとの表示」）。既定は VISIBLE
VISIBLE, TRANSPARENT, HIDDEN = "visible", "transparent", "hidden"
PART_STATES = (VISIBLE, TRANSPARENT, HIDDEN)

#: VTK の要素種の番号 → 節点数（`Mesh.solid_cells` を読むため）。24 は 2 次四面体（Tet10）
_VTK_CELL_SIZES = {10: 4, 12: 8, 13: 6, 24: 10}


def triangles_polydata(points, triangles, cell_arrays: dict | None = None) -> pv.PolyData:
    """三角形の一覧（節点の通し番号、`(n, 3)`）を、そのまま描ける形にする。"""
    triangles = np.asarray(triangles)
    if len(triangles) == 0:
        return pv.PolyData()
    faces = np.hstack(
        [np.full((len(triangles), 1), 3, dtype=np.int64), triangles.astype(np.int64)]
    ).ravel()
    poly = pv.PolyData(points, faces)
    for name, values in (cell_arrays or {}).items():
        poly.cell_data[name] = values
    return poly


def shaded(poly: pv.PolyData) -> pv.PolyData:
    """陰影が付くように法線を計算する。

    無いままだと（環境によっては）陰影が付かず、頭部モデルが**のっぺりした影絵**に
    しかならない。三角形はすでに外向きの順序で並んでいるので、向きを推定し直す必要はない。
    点を分裂させると節点番号との対応が崩れるので `split_vertices` は使わない。
    """
    return poly.compute_normals(
        cell_normals=True,
        point_normals=True,
        split_vertices=False,
        consistent_normals=False,
        auto_orient_normals=False,
    )


class Scene:
    """開いているモデルと結果の、表示用のデータ。`Session.scene` として使う。"""

    def __init__(self, session: Session) -> None:
        self._session = session
        #: 表示量の配列（解ごとに 1 度だけ受け取る。`result_array`）
        self._arrays: dict[str, np.ndarray] = {}
        self._grid: pv.UnstructuredGrid | None = None
        #: 外表面（`surface_polydata`）と全領域の境界面（`region_boundaries_polydata`）。
        #: 表示量を貼り足していくので、結果が変わったら作り直す
        self._surface: pv.PolyData | None = None
        self._boundaries: pv.PolyData | None = None
        #: 領域ごとの境界面（ハイライト用）。形だけなので、解き直しても使い回す
        self._region_boundaries: dict[int, pv.PolyData] = {}
        #: 節点が要素の頂点か（2 次要素の稜線を描くとき。`element_edges`）
        self._corner_mask: np.ndarray | None = None
        #: 領域の組 → その要素が使う節点（色の範囲を表示中の領域に合わせるとき）
        self._region_nodes: dict[tuple[int, ...], np.ndarray] = {}
        #: 領域・電極ごとの見せ方（見方の好みなので解析条件には入れない。Undo の対象でもない）
        self._region_view: dict[int, str] = {}
        self._electrode_view: dict[str, str] = {}

    # --- 使い回すデータの始末 -----------------------------------------------

    def forget_model(self, keep_views: bool = False) -> None:
        """モデルが変わった。すべて捨てる（`keep_views` なら領域・電極の見せ方だけは残す）。"""
        self.forget_solution()
        self._region_boundaries = {}
        self._region_nodes = {}
        self._corner_mask = None
        if not keep_views:
            self._region_view = {}
            self._electrode_view = {}

    def forget_solution(self) -> None:
        """結果が変わった。結果の値と、それを貼った面を捨てる。"""
        self._arrays = {}
        self._grid = None
        self._surface = None
        self._boundaries = None

    # --- 結果の値 -----------------------------------------------------------

    def result_array(self, key: str) -> np.ndarray | None:
        """表示量（`FIELD_ARRAYS` の鍵）の配列。解いていないか、表示量でなければ `None`。

        `Solution` の配列は Rust のメモリを複製せずに読み取り専用で見せたもの（SPEC §6.3）。
        **VTK に渡す前に、解ごとに 1 度だけ複製して持つ。** pyvista は読み取り専用の印を
        見ずにメモリを共有するので、そのまま渡すと表示側から結果そのものを書き換えられる。
        """
        if self._session.solution is None or key not in FIELD_ARRAYS:
            return None
        if key not in self._arrays:
            values = FIELD_ARRAYS[key](self._session.solution)
            if not values.flags.writeable:
                values = values.copy()
            self._arrays[key] = values
        return self._arrays[key]

    def value_range(self, quantity: str) -> tuple[float, float]:
        """等値面のしきい値を決めるための値域。"""
        if self._session.solution is None:
            return (0.0, 1.0)
        return self._session.solution.value_range(quantity)

    def field_range(self, field: str | None, pids=None) -> tuple[float, float] | None:
        """表示量の値域（既定は**モデル全体**）。

        外表面だけ、あるいは断面だけで色を決めると、**同じ色が場所によって
        違う値を指す**ことになる。全体の値域に固定すれば、全体表示と断面と
        等値面で色の意味が揃う。

        `pids` を渡すと、その領域の要素（節点値ならその要素の節点）だけの値域にする。
        皮膚の |J| が大きいと脳の中が全部暗い色になるので、脳だけを見るときに使う
        （結果ページの「色の範囲を表示中の領域に合わせる」）。
        """
        values = self.result_array(field)
        if values is None:
            return None
        if pids is not None:
            spec = field_by_key(field)
            if spec is not None and spec.is_element_value:
                values = values[np.isin(self._session.require_mesh().solid_pid_array(), list(pids))]
            else:
                values = values[self._nodes_of_regions(pids)]
            if values.size == 0:
                return None
        return (float(np.min(values)), float(np.max(values)))

    def _nodes_of_regions(self, pids) -> np.ndarray:
        """指定した領域の要素が使う節点（節点索引の昇順）。組ごとに 1 度だけ作る。"""
        key = tuple(sorted(int(p) for p in pids))
        if key not in self._region_nodes:
            mesh = self._session.require_mesh()
            cells, types = mesh.solid_cells()
            sizes = np.vectorize(_VTK_CELL_SIZES.__getitem__, otypes=[np.int64])(types)
            starts = np.cumsum(sizes + 1) - sizes  # 各要素の最初の節点の位置
            chosen = np.isin(mesh.solid_pid_array(), key)
            n = sizes[chosen]
            first = np.repeat(starts[chosen], n)
            step = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
            self._region_nodes[key] = np.unique(cells[first + step])
        return self._region_nodes[key]

    def available_fields(self) -> list[DisplayField]:
        """いま表示できる量。"""
        has = self._session.solution is not None
        return [f for f in DISPLAY_FIELDS if has or not f.needs_solution]

    # --- 体の面 -------------------------------------------------------------

    def model_box(self) -> tuple[np.ndarray, np.ndarray]:
        """モデルのバウンディングボックス `(最小, 最大)` [m]。"""
        lo, hi = self._session.require_mesh().bounding_box()
        return np.asarray(lo), np.asarray(hi)

    def grid(self) -> pv.UnstructuredGrid:
        """表示用の `UnstructuredGrid`（結果があれば貼り付け済み）。

        SPEC §6.3 の「小規模モデル用エスケープハッチ」。節点数が増えたら
        Rust 側で表示用データを抽出する経路に切り替える。
        """
        if self._grid is not None:
            return self._grid
        mesh = self._session.require_mesh()
        points = mesh.points()
        # CTETRA / CHEXA / CPENTA がそのまま VTK のセル型に対応する
        cells, types = mesh.solid_cells()
        grid = pv.UnstructuredGrid(cells, types, points)
        grid.cell_data["PID"] = mesh.solid_pid_array()

        result = self._session.solution
        if result is not None:
            for key in FIELD_ARRAYS:
                spec = field_by_key(key)
                target = grid.cell_data if spec.is_element_value else grid.point_data
                target[key] = self.result_array(key)
            # 読み取り専用のビューは VTK に渡さない（`result_array` の説明を参照）
            grid.cell_data["E [V/m]"] = result.electric_field.copy()
            grid.cell_data["J [A/m2]"] = result.current_density.copy()
        self._grid = grid
        return grid

    def surface_polydata(self) -> pv.PolyData:
        """外表面の三角形（表示用の軽量データ。SPEC §6.3）。

        **3D ビューの「全体」表示はこれを使う。** 体積メッシュをそのまま渡すと、
        頭部モデル（411 万セル）で 1 回の描画に 2.7 秒かかるうえ、法線が無いので
        **のっぺりした影絵にしかならない**。外表面（87,812 面）なら 0.09 秒で、
        陰影が出て形が読める。
        """
        if self._surface is not None:
            return self._surface
        mesh = self._session.require_mesh()
        tris = mesh.surface_triangles()
        owners = mesh.surface_triangle_elements()
        self._surface = self._owned_surface(tris, owners)
        return self._surface

    def display_surface(self, field: str | None) -> pv.PolyData:
        """外表面に、指定した表示量を貼りつけたもの。

        要素値（|J| など）は**その面を持つソリッド要素の値**を貼る。節点値は
        節点番号がそのまま使えるので、配列をそのまま持たせる。
        """
        poly = self.surface_polydata()
        self._paint(poly, field)
        return poly

    def region_boundary(self, pid: int) -> pv.PolyData:
        """指定した領域の境界面（体表面に出ていない領域のハイライト用。SPEC §6.3）。

        **体積メッシュは組み立てない。** 境界は Rust 側で領域の要素から直接取り出す。
        以前は体積メッシュ全体を作ってから（頭部クラスで 0.36 秒・468 MB）、領域を
        切り出して VTK に外側の面を取らせていた（選ぶたびに 0.2〜0.6 秒）。
        形だけなので、領域ごとに 1 度作ってメッシュを開き直すまで使い回す。
        """
        if pid in self._region_boundaries:
            return self._region_boundaries[pid]
        mesh = self._session.require_mesh()
        triangles, owners = mesh.region_surface(pid)
        poly = triangles_polydata(mesh.points(), triangles, {"PID": mesh.solid_pid_array()[owners]})
        if poly.n_cells:
            poly = shaded(poly)
        self._region_boundaries[pid] = poly
        return poly

    def region_boundaries_polydata(self) -> pv.PolyData:
        """全領域の境界面（外表面と、領域どうしの境目を両側とも）。

        Rust 側で 1 回の並べ替えで取り出す（`Mesh.region_boundaries`）。領域ごとに
        取り出すと、頭部モデルの 62 領域で 5 秒ほどかかる。形だけなので使い回す。
        三角形はそれぞれの領域の外向きに並んでいる。
        """
        if self._boundaries is not None:
            return self._boundaries
        mesh = self._session.require_mesh()
        triangles, owners = mesh.region_boundaries()
        self._boundaries = self._owned_surface(triangles, owners)
        return self._boundaries

    def region_polydata(self, pid: int) -> pv.PolyData:
        """指定した領域が体表面に出している面（ハイライト表示用）。

        体積メッシュから切り出すより速く、見た目も「全体」表示と揃う。
        """
        poly = self.surface_polydata()
        return poly.extract_cells(np.flatnonzero(poly.cell_data["PID"] == pid))

    def _owned_surface(self, triangles, owners) -> pv.PolyData:
        """陰影付きの面。どの領域（`PID`）のどの要素（`__owner`）の面かを面ごとに持つ。"""
        mesh = self._session.require_mesh()
        poly = triangles_polydata(
            mesh.points(), triangles, {"PID": mesh.solid_pid_array()[owners]}
        )
        if poly.n_cells:
            poly = shaded(poly)
        poly.cell_data["__owner"] = owners
        return poly

    def _paint(self, poly: pv.PolyData, field: str | None) -> None:
        """`_owned_surface` の面に表示量を貼る（貼ってあるもの・表示量でないものは何もしない）。

        体積メッシュ（`grid()`）は組み立てない。面に貼るのに要るのは配列だけで、
        大規模モデルでは体積メッシュの組み立てのほうが重い。
        """
        spec = field_by_key(field) if field else None
        if spec is None or field in poly.array_names:
            return
        values = self.result_array(field)
        if values is None:
            return
        if spec.is_element_value:
            poly.cell_data[field] = values[poly.cell_data["__owner"]]
        else:
            poly.point_data[field] = values

    def element_edges(self, layer: pv.DataSet) -> pv.PolyData | None:
        """2 次要素のメッシュで、表示する面の**元の要素の辺**だけを線にしたもの（SPEC §6.3）。

        2 次要素の面は辺の中点で 4 枚の三角形に割って描くので、VTK の `show_edges` に
        任せると、要素の中を通る分割の線まで描かれて要素が 4 倍に見える。元の要素の辺は
        「頂点と辺の中点を結ぶ線」で、分割の線は「中点どうしを結ぶ線」なので、前者だけを残す。

        1 次要素のメッシュ、または面の点がメッシュの節点でないもの（断面・クリップの切り口）
        では `None` を返す（呼び出し側はそのまま `show_edges` を使う）。
        """
        mesh = self._session.require_mesh()
        if mesh.element_order == 1 or layer.n_cells == 0:
            return None
        if "vtkOriginalPointIds" in layer.point_data:
            nodes = np.asarray(layer.point_data["vtkOriginalPointIds"])
        elif layer.n_points == mesh.n_nodes:
            nodes = np.arange(layer.n_points)
        else:
            return None
        if self._corner_mask is None:
            self._corner_mask = mesh.corner_node_mask()
        surface = layer if isinstance(layer, pv.PolyData) else layer.extract_surface()
        if not surface.is_all_triangles:
            return None
        tris = surface.faces.reshape(-1, 4)[:, 1:]
        edges = np.sort(
            np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1
        )
        edges = np.unique(edges, axis=0)
        corner = self._corner_mask[nodes]
        kept = edges[corner[edges[:, 0]] != corner[edges[:, 1]]]
        lines = np.hstack([np.full((len(kept), 1), 2, dtype=np.int64), kept]).ravel()
        return pv.PolyData(np.asarray(surface.points), lines=lines)

    # --- 断面・クリップ・等値面・流線 ---------------------------------------

    def section_plane(self, axis: str, position: float) -> tuple[list[float], list[float]]:
        """断面・クリップの平面 `(点, 法線)`。

        `axis` は法線の向き（`"x"` / `"y"` / `"z"`）、`position` はその軸方向の
        モデルの範囲に対する割合（0〜1）。点はバウンディングボックスの中心を通る。
        """
        lo, hi = self.model_box()
        k = {"x": 0, "y": 1, "z": 2}[axis]
        origin = 0.5 * (lo + hi)
        origin[k] = lo[k] + (hi[k] - lo[k]) * position
        normal = [0.0, 0.0, 0.0]
        normal[k] = 1.0
        return origin.tolist(), normal

    @staticmethod
    def section_view(kind: str, axis: str) -> tuple[list[float], list[float]]:
        """断面・クリップを見る向き `(焦点からカメラへの向き, 画面の上)`（単位ベクトル）。

        断面は板なので**正面から**見る（以前は選んだときの視点のままで、ほぼ真横から
        見えて暗く、読めなかった）。クリップは切り落とした側（軸の正の側）の斜め上から
        見て、切り口と残った体の両方が見えるようにする。上は z 軸（法線が z なら y 軸）。
        """
        k = {"x": 0, "y": 1, "z": 2}[axis]
        normal = np.zeros(3)
        normal[k] = 1.0
        up = np.array([0.0, 1.0, 0.0]) if axis == "z" else np.array([0.0, 0.0, 1.0])
        toward = normal
        if kind == "clip":
            side = np.cross(up, normal)
            toward = normal + 0.6 * side + 0.5 * up
            toward /= np.linalg.norm(toward)
        return [float(v) for v in toward], [float(v) for v in up]

    def section(self, kind: str, axis: str, position: float, field: str | None) -> pv.PolyData:
        """断面（`kind="slice"`）かクリップ（`"clip"`）に表示量を貼ったもの（SPEC §6.3）。

        **切り口は Rust 側で作り、体積メッシュ（`grid()`）は組み立てない。** VTK に
        体積メッシュを渡して切ると、頭部クラスのモデルでそれだけで 468 MB、スライダーを
        1 目盛り動かすたびに 1〜2 秒かかった。クリップは軸の正の側を切り落とす。

        要素値（|J| など）は三角形の元要素の値、節点値は切り口の辺の上で補間した値を貼る。
        """
        mesh = self._session.require_mesh()
        origin, normal = self.section_plane(axis, position)
        data = (mesh.slice if kind == "slice" else mesh.clip)(origin, normal)
        elements = data["elements"]
        poly = triangles_polydata(
            data["points"], data["triangles"], {"PID": mesh.solid_pid_array()[elements]}
        )
        if poly.n_cells == 0:
            return poly
        spec = field_by_key(field) if field else None
        values = self.result_array(field) if spec is not None else None
        if values is not None:
            if spec.is_element_value:
                poly.cell_data[field] = values[elements]
            else:
                a, b = data["edges"][:, 0], data["edges"][:, 1]
                poly.point_data[field] = values[a] + data["t"] * (values[b] - values[a])
        # 三角形の向きは Rust 側でそろえてある（外表面は外向き、切り口は切り落とした側）
        return shaded(poly)

    def iso_surface(self, quantity: str, level: float, name: str | None = None) -> pv.PolyData:
        """等値面（Marching Tetrahedra、SPEC §6.3）。

        値は配列 `name`（省略すると `quantity`）に貼る。GUI は表示量の鍵
        （`"|J| [A/m2]"` など）で貼り、全体表示と同じ見出し・同じ色の範囲で塗る。
        """
        if self._session.solution is None:
            return pv.PolyData()
        points, triangles, scalars = self._session.solution.iso_surface(quantity, level)
        poly = triangles_polydata(points, triangles, {})
        if poly.n_cells:
            poly.point_data[name or quantity] = scalars
        return poly

    def streamlines(self, seeds, direction: str = "forward") -> pv.PolyData:
        """電流のストリームライン（SPEC §6.3）。折れ線をまとめた PolyData を返す。"""
        if self._session.solution is None or len(seeds) == 0:
            return pv.PolyData()
        lines = self._session.solution.streamlines(
            [list(map(float, s)) for s in seeds], direction=direction
        )
        lines = [line for line in lines if len(line) >= 2]
        if not lines:
            return pv.PolyData()
        points = np.vstack(lines)
        cells: list[int] = []
        offset = 0
        for line in lines:
            n = len(line)
            cells.append(n)
            cells.extend(range(offset, offset + n))
            offset += n
        poly = pv.PolyData()
        poly.points = points
        poly.lines = np.array(cells, dtype=np.int64)
        return poly

    # --- 領域・電極ごとの見せ方（SPEC §6.3「パーツごとの表示」）---------------

    def region_view(self, pid: int) -> str:
        """領域の見せ方（`VISIBLE` / `TRANSPARENT` / `HIDDEN`）。"""
        return self._region_view.get(int(pid), VISIBLE)

    def set_region_view(self, pids, state: str) -> None:
        """領域の見せ方を決める（複数まとめて）。"""
        if state not in PART_STATES:
            raise ValueError(state)
        for pid in pids:
            if state == VISIBLE:
                self._region_view.pop(int(pid), None)
            else:
                self._region_view[int(pid)] = state

    def electrode_view(self, name: str) -> str:
        """電極の見せ方（`VISIBLE` / `TRANSPARENT` / `HIDDEN`）。"""
        return self._electrode_view.get(name, VISIBLE)

    def set_electrode_view(self, names, state: str) -> None:
        """電極の見せ方を決める（複数まとめて）。"""
        if state not in PART_STATES:
            raise ValueError(state)
        for name in names:
            if state == VISIBLE:
                self._electrode_view.pop(name, None)
            else:
                self._electrode_view[name] = state

    def rename_electrode(self, old: str, new: str) -> None:
        """電極の改名に合わせて、名前で持っている見せ方を付け替える。"""
        if old in self._electrode_view:
            self._electrode_view[new] = self._electrode_view.pop(old)

    def regions_customised(self) -> bool:
        """どれかの領域を半透明・非表示にしているか（していなければ外表面だけを描けばよい）。"""
        return bool(self._region_view)

    def shown_region_pids(self) -> list[int]:
        """非表示にしていない領域（色の範囲を表示中の領域に合わせるときに使う）。"""
        return [p for p in self._session.require_mesh().solid_pids() if self.region_view(p) != HIDDEN]

    def part_surfaces(self, field: str | None) -> dict[str, pv.PolyData]:
        """表示・半透明にした領域の境界面（表示量を貼ったもの）。`{VISIBLE: …, TRANSPARENT: …}`。

        非表示の領域の面は入らない。面はそれぞれの領域の要素の値で塗る（境目では両側の
        面が重なるが、表示している側の値が見える）。
        """
        poly = self.region_boundaries_polydata()
        if not poly.n_cells:
            return {}
        self._paint(poly, field)
        return self.split_by_view(poly)

    def split_by_view(self, poly: pv.PolyData) -> dict[str, pv.PolyData]:
        """面の集まりを、面を持つ領域の見せ方で分ける。`{VISIBLE: …, TRANSPARENT: …}`。

        非表示の領域の面はどちらにも入らない。面が 1 枚も無い見せ方は鍵ごと省く。
        """
        out: dict[str, pv.PolyData] = {}
        if "PID" not in poly.cell_data:
            return out
        pids = poly.cell_data["PID"]
        for state in (VISIBLE, TRANSPARENT):
            wanted = [p for p in np.unique(pids) if self.region_view(p) == state]
            cells = np.flatnonzero(np.isin(pids, wanted))
            if len(cells):
                out[state] = poly.extract_cells(cells)
        return out
