"""電極の面（SPEC §2.4 / §11.1）。

体表面をクリックして電極の面を選ぶ・形を変える・塗り足す操作と、電極の面を 3D ビューに
描くための形を受け持つ。**Qt に依存しない**。面の選び方そのものは Rust 側
（`Mesh.pick_patch` / `Mesh.resolve_electrode_faces`）にあり、ソルバと同じ関数に解決させる。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyvista as pv

from .. import FacetSetFemError
from .._core import check_patch
from ..i18n import make_error, tr
from ..study import SurfacePatch
from .scene import triangles_polydata

if TYPE_CHECKING:
    from .state import Session

__all__ = ["AREA_MISMATCH_WARNING", "ElectrodeFaces"]

#: 選ばれた面の面積が指定面積からこれ以上ずれたら警告する（相対値。SPEC §11.1）。
#:
#: 面は 1 枚単位で入るか外れるかなので、縁のぶんだけ必ずずれる。2 cm 角の電極を
#: 一辺 2.6 mm の皮膚の面（頭部モデル）に置くと数 % に収まる。これを超えるなら、
#: 電極に対してメッシュが粗すぎるか、曲面で接平面への投影が効いている
AREA_MISMATCH_WARNING = 0.10

#: 外表面のこの割合以上を占める領域を皮膚とみなし、パッチの絞り込みの既定にする
SKIN_SHARE = 0.7

#: 電極の縁を面から浮かせる量（モデルの対角長に対する割合。見た目のためだけ）
OUTLINE_LIFT = 0.002


class ElectrodeFaces:
    """電極の面を選び、編集し、描ける形にする。`Session.faces` として使う。"""

    def __init__(self, session: Session) -> None:
        self._session = session
        #: 電極の縁（`outline`）。電極名 → (電極の指定の repr, 折れ線)
        self._outlines: dict[str, tuple[str, pv.PolyData]] = {}

    def forget_model(self) -> None:
        """モデルが変わった。使い回している縁を捨てる。"""
        self._outlines = {}

    # --- 電極の面 -----------------------------------------------------------

    def resolve(self, name: str) -> dict:
        """電極の面を**ソルバと同じ経路で**解決する（面数・面積・三角形）。

        表示だけ別に数えると、「25 cm² のつもりの電極が実は違う面積だった」が
        静かに起きる。導電率が未設定でも呼べる（SPEC §6.2 の手順 3）。
        """
        spec = self._session.electrode(name)
        if spec is None:
            return {"n_faces": 0, "area": 0.0, "triangles": np.zeros((0, 3), dtype=np.uint32)}
        return self._session.require_mesh().resolve_electrode_faces(
            shell_pids=list(spec.shell_pids),
            element_ids=list(spec.element_ids),
            patches=[p.to_dict() for p in spec.patches],
            added=[tuple(f) for f in spec.added_faces],
            removed=[tuple(f) for f in spec.removed_faces],
            name=spec.name,
        )

    def triangles(self, name: str) -> np.ndarray:
        """電極の面の三角形（節点の通し番号）。面が無ければ空。"""
        mesh = self._session.require_mesh()
        spec = self._session.electrode(name)
        if spec is None:
            return np.zeros((0, 3), dtype=np.int64)
        tris, shell_pids, ids = mesh.shell_triangles()
        keep = np.isin(shell_pids, spec.shell_pids) | np.isin(ids, spec.element_ids)
        pieces = [tris[keep]] if len(tris) else []
        # 体表面の面は、パッチ・手で足した面・手で外した面をまとめて
        # ソルバと同じ関数に解決させる（表示と計算がずれないように）
        try:
            pieces.append(self.resolve(name)["triangles"])
        except FacetSetFemError:
            pass  # まだ面が 1 枚も無いなど。表示は空でよい
        pieces = [np.asarray(p, dtype=np.int64) for p in pieces if len(p)]
        if not pieces:
            return np.zeros((0, 3), dtype=np.int64)
        return np.vstack(pieces)

    def polydata(self, name: str) -> pv.PolyData:
        """指定した電極の面（3D ビューでの色分け用。SPEC §6.2 の手順 3）。

        シェル要素で指定した面と、体表面から選んだパッチの両方を合わせて返す。
        """
        triangles = self.triangles(name)
        if not len(triangles):
            return pv.PolyData()
        return triangles_polydata(self._session.require_mesh().points(), triangles)

    def outline(self, name: str) -> pv.PolyData:
        """電極の面の縁（折れ線）。**ほかの電極の位置を 3D ビューに出す**ために使う。

        以前はツリーで選んだ電極しか 3D ビューに出ず、別の電極を編集している間は
        ほかの電極がどこにあるか見えなかった（重なりを判断できない）。面で塗ると
        結果の色を隠すので、縁だけを描く。縁は面の法線の向きに少し浮かせる
        （同じ高さだと面に埋もれて途切れる）。電極の指定が変わるまで使い回す。
        """
        spec = self._session.electrode(name)
        if spec is None:
            return pv.PolyData()
        key = repr(spec)
        cached = self._outlines.get(name)
        if cached is not None and cached[0] == key:
            return cached[1]
        poly = self._boundary_lines(self.triangles(name))
        self._outlines[name] = (key, poly)
        return poly

    def _boundary_lines(self, triangles: np.ndarray) -> pv.PolyData:
        """三角形の集まりの縁（1 枚の三角形にしか属さない辺）を折れ線にする。"""
        if not len(triangles):
            return pv.PolyData()
        edges = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        boundary = unique[counts == 1]
        if not len(boundary):
            return pv.PolyData()
        points = self._session.require_mesh().points()
        # 節点ごとの法線（まわりの三角形の法線の和）の向きに浮かせる
        a, b, c = (points[triangles[:, i]] for i in range(3))
        face_normals = np.cross(b - a, c - a)
        nodes, local = np.unique(boundary, return_inverse=True)
        normals = np.zeros((len(points), 3))
        for i in range(3):
            np.add.at(normals, triangles[:, i], face_normals)
        lifted = normals[nodes]
        lifted /= np.maximum(np.linalg.norm(lifted, axis=1, keepdims=True), 1e-300)
        lo, hi = self._session.scene.model_box()
        offset = OUTLINE_LIFT * float(np.linalg.norm(hi - lo))
        lines = np.hstack(
            [np.full((len(boundary), 1), 2, dtype=np.int64), local.reshape(-1, 2)]
        )
        return pv.PolyData(points[nodes] + offset * lifted, lines=lines.ravel())

    def seed_points(self, name: str, count: int = 24):
        """電極面から少し内側に入った位置に、ストリームラインの種を撒く。

        面の上ちょうどだと要素の探索が境界に載って不安定になるので、
        モデルの中心へ向かってわずかに寄せる。
        """
        faces = self.polydata(name)
        if faces.n_cells == 0:
            return np.empty((0, 3))
        centres = np.asarray(faces.cell_centers().points)
        if len(centres) > count:
            step = max(1, len(centres) // count)
            centres = centres[::step][:count]
        lo, hi = self._session.scene.model_box()
        model_centre = 0.5 * (lo + hi)
        diagonal = float(np.linalg.norm(hi - lo))
        direction = model_centre - centres
        norms = np.linalg.norm(direction, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return centres + (direction / norms) * (1.0e-3 * diagonal)

    def default_seed_points(self, count: int = 24):
        """陽極があればそこから、無ければモデル中央付近から種を撒く。"""
        study = self._session.study
        if study is not None:
            for electrode in study.electrodes:
                if electrode.role == "anode":
                    seeds = self.seed_points(electrode.name, count)
                    if len(seeds):
                        return seeds
        lo, hi = self._session.scene.model_box()
        return np.asarray([0.5 * (lo + hi)])

    # --- 体表面から面を選ぶ（SPEC §11.1）------------------------------------

    def surface_pid_choices(self) -> list[dict]:
        """外表面に顔を出している PID とその面積（面積の大きい順）。

        人体モデルでは首の切断面などで内部組織も外表面に現れるので、
        **どの PID が皮膚かを面積で見当づける**ために出す。
        """
        return self._session.require_mesh().surface_pids()

    def default_surface_pid(self) -> int | None:
        """パッチの PID 絞り込みの既定値。外表面の大半を占める領域（ふつう皮膚）。

        人体モデルでは皮膚が外表面の大半を占め（頭部モデルで約 8 割）、首の切断面などに
        出る内部組織は小さい。**いちばん広い領域が外表面の `SKIN_SHARE` 以上を占めるときだけ**
        それを皮膚とみなして絞り込み、そうでなければ絞り込まない（None）。以前は無条件に
        いちばん広い領域を既定にしていて、皮膚が上面の薄い層になっているスラブでは
        側面と下面を持つ筋肉が選ばれ、上面（皮膚）をクリックしても面が選べなかった。
        """
        choices = self.surface_pid_choices()
        if not choices:
            return None
        total = sum(c["area"] for c in choices)
        top = choices[0]
        return top["pid"] if total > 0.0 and top["area"] >= SKIN_SHARE * total else None

    def is_on_the_model(self, point, margin_ratio: float = 0.05) -> bool:
        """クリックされた点がモデルの上とみなせるか。

        3D ビューの背景をクリックすると、ピッカーは遠くの点を返す。それを
        そのまま電極の中心にすると、いちばん近い面が選ばれて**まるで見当違いの
        場所に電極が置かれる**ので、ここで弾く。
        """
        mesh = self._session.require_mesh()
        box = mesh.bounding_box()
        if box is None:
            return False
        lo, hi = box
        point = [float(v) for v in point]
        if not all(np.isfinite(point)):
            return False  # ピックに失敗すると NaN が返ることがある
        diagonal = float(np.linalg.norm(np.array(hi) - np.array(lo)))
        margin = diagonal * margin_ratio
        return all(lo[k] - margin <= point[k] <= hi[k] + margin for k in range(3))

    def pick_patch(self, center, radius: float | None = None, pid: int | None = None, **shape) -> dict:
        """体表面の 1 点を中心に、形の中でつながっている面を選ぶ。

        形は円（`radius`）か、`shape="rect"` と `width` / `height` / `corner_radius` /
        `axis` / `angle` の矩形（`Mesh.pick_patch` と同じ。長さは m、角度は度）。
        """
        if radius is not None:
            shape["radius"] = float(radius)
        return self._session.require_mesh().pick_patch(
            [float(v) for v in center], pid=None if pid is None else int(pid), **shape
        )

    def patch_info(self, patch: SurfacePatch) -> dict:
        """置いてあるパッチが選ぶ面（面数・面積・指定面積・輪郭）。"""
        return self.pick_patch(patch.center, pid=patch.pid, **patch.shape_dict())

    @staticmethod
    def nominal_area(**shape) -> float:
        """形の指定どおりの面積 [m²]（メッシュに依らない）。式は Rust 側だけに置く。"""
        return float(check_patch({"center": [0.0, 0.0, 0.0], **shape})["nominal_area"])

    @staticmethod
    def outline_polydata(info: dict) -> pv.PolyData | None:
        """`pick_patch` が返した輪郭を、描ける閉じた折れ線にする。

        輪郭は接平面の上にあるので、そのままだと凹んだ体表面に埋もれる。
        形の大きさの 2 % だけ法線の向きに浮かせる（見た目のためだけ）。
        """
        outline, normal = info.get("outline"), info.get("normal")
        if outline is None or normal is None or len(outline) < 2:
            return None
        points = np.asarray(outline, dtype=float)
        size = float(np.ptp(points, axis=0).max())
        points = points + np.asarray(normal, dtype=float) * (0.02 * size)
        n = len(points)
        # 点だけで PolyData を作ると点ごとに頂点セルが付き、角に粒が描かれる。線だけにする
        return pv.PolyData(points, lines=np.concatenate([[n + 1], np.arange(n), [0]]))

    @staticmethod
    def area_mismatch(info: dict) -> float | None:
        """`pick_patch` の結果の、指定面積に対する実際の面積のずれ（相対値）。"""
        nominal = info.get("nominal_area") or 0.0
        if nominal <= 0.0:
            return None  # 半径 0 の円（1 枚だけ選ぶ筆）など
        return info["area"] / nominal - 1.0

    # --- パッチの編集 -------------------------------------------------------

    def add_patch(
        self, name: str, center, radius: float | None = None, pid: int | None = None, **shape
    ) -> SurfacePatch:
        """電極にパッチを 1 枚足す。形の指定は `pick_patch` と同じ。"""
        spec = self._session.electrode(name)
        if spec is None:
            raise make_error(tr("There is no electrode {name}", name=name))
        if radius is not None:
            shape["radius"] = float(radius)
        data = {"center": [float(v) for v in center], **shape}
        if pid is not None:
            data["pid"] = int(pid)
        patch = SurfacePatch.from_dict(check_patch(data))
        spec.patches.append(patch)
        return patch

    def reshape_patch(self, name: str, index: int, **shape) -> SurfacePatch:
        """置いてあるパッチの形だけを変える（中心と PID はそのまま）。"""
        spec = self._session.electrode(name)
        if spec is None or not 0 <= index < len(spec.patches):
            raise make_error(tr("Electrode {name} has no patch {n}", name=name, n=index + 1))
        old = spec.patches[index]
        data = {"center": list(old.center), **shape}
        if old.pid is not None:
            data["pid"] = old.pid
        patch = SurfacePatch.from_dict(check_patch(data))
        spec.patches[index] = patch
        return patch

    def remove_patch(self, name: str, index: int) -> None:
        """電極のパッチを 1 枚外す。"""
        spec = self._session.electrode(name)
        if spec is not None and 0 <= index < len(spec.patches):
            del spec.patches[index]

    # --- 面を 1 枚ずつ塗る / 消す -------------------------------------------

    def paint_faces(self, name: str, center, radius: float, pid: int | None, erase: bool) -> int:
        """クリック（またはドラッグ）した範囲の面を、電極に足す／から外す。

        **面の一覧そのものではなく差分で持つ。** パッチの「中心と半径」という
        読める指定を残したまま縁だけ直せるようにするため。同じ面が
        `added_faces` と `removed_faces` の両方に入らないよう、必ず打ち消す。

        戻り値は実際に変わった面の枚数（0 なら何も起きていない）。
        """
        spec = self._session.electrode(name)
        if spec is None:
            raise make_error(tr("There is no electrode {name}", name=name))
        refs = {
            (int(e), int(f))
            for e, f in self.pick_patch(center, radius, pid)["face_refs"]
        }
        if not refs:
            return 0

        added = dict.fromkeys(tuple(f) for f in spec.added_faces)
        removed = dict.fromkeys(tuple(f) for f in spec.removed_faces)
        before = (set(added), set(removed))
        if erase:
            removed.update(dict.fromkeys(refs))
            for ref in refs:
                added.pop(ref, None)
        else:
            added.update(dict.fromkeys(refs))
            for ref in refs:
                removed.pop(ref, None)

        spec.added_faces = list(added)
        spec.removed_faces = list(removed)
        return len(set(added) ^ before[0]) + len(set(removed) ^ before[1])

    def clear_hand_edits(self, name: str) -> None:
        """手で足した面・外した面を捨てて、パッチだけの状態に戻す。"""
        spec = self._session.electrode(name)
        if spec is not None:
            spec.added_faces = []
            spec.removed_faces = []
