"""GUI のセッション状態（SPEC §6）。

**Qt に依存しない**。GUI にロジックを置かないという方針（SPEC §7）に従い、
「何を読み込んでいて、どんな設定で、結果はどうだったか」をここに集約し、
Qt 側はこれを表示・編集するだけにする。こうするとヘッドレスでテストできる。

[`Session`] が持つのはモデル・解析条件・結果と、その Undo・保存・書き出し。
そこから先は役割ごとに分けてある（どれも Qt に依存しない）。

- `Session.scene`（`scene.py`）: 3D ビューに描くデータの組み立て
- `Session.faces`（`electrode_faces.py`）: 電極の面を選ぶ・編集する
- `summary.py`: 画面に出す要約の文章と表
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .. import Case, Mesh, Solution, Study, read_nastran
from .._core import parse_wedge_order, wedge_order_choices
from ..i18n import make_error, tr
from ..study import ElectrodeSpec, Material
from ..tissues import TISSUES
from .electrode_faces import ElectrodeFaces
from .scene import Scene

__all__ = ["LoadedModel", "Session", "TISSUE_HINTS", "load_case", "load_mesh"]


#: 組織物性の目安 [S/m]。GUI の入力補助に使う（出典を明記できるようになるまでは目安扱い）
TISSUE_HINTS: dict[str, float] = {name: t.sigma for name, t in TISSUES.items()}


#: 元に戻せる回数の上限。1 段は Study 1 つぶんの複製で、
#: 数百 KB 程度（メッシュは含まない）なので余裕を持って取ってある。
UNDO_DEPTH = 100


@dataclass(frozen=True)
class LoadedModel:
    """読み終えて、まだ画面に出していないモデル（[`Session.take_model`] に渡す）。

    読み込みは時間がかかるので、GUI では別のスレッドで行う。**`Session` には触らず**ここまでを
    作り、差し替えは画面のスレッドで一度に行う。読み込みに失敗したときはいまのモデルが
    そのまま残り、求解がちょうど終わっても、差し替えの途中で前の結果が貼られることが無い。
    """

    study: Study
    #: ファイルを読んだままのメッシュ
    mesh_as_read: Mesh
    #: 解析条件の要素の次数に合わせたもの（表示・解析に使う）
    mesh: Mesh


def load_mesh(path: str | Path, length_unit: str, mesh: Mesh | None = None) -> LoadedModel:
    """メッシュを読み、既定のケースを組み立てる（SPEC §6.2 の手順 1）。

    `mesh` を渡すと読み込みを省く。GUI は単位を選ばせる前に寸法を見せるため
    m として 1 度読んでいるので、それを `Mesh.with_length_unit` で付け替えて渡す
    （ファイルを 2 回パースしない）。
    """
    path = Path(path)
    if mesh is None:
        mesh = read_nastran(path, length_unit=length_unit)
    elif mesh.length_unit != length_unit:
        raise make_error(
            tr(
                "The mesh passed in is in {got}, not {want}",
                got=mesh.length_unit, want=length_unit,
            ),
            kind="internal",
        )
    study = Study(
        mesh_file=path,
        length_unit=length_unit,
        # σ 未設定を 0 で表しておくと validate() が拾ってくれる
        materials=[Material(pid=pid, sigma=0.0) for pid in mesh.solid_pids()],
        # もともと 2 次のメッシュ（10 節点の CTETRA）なら 2 次として扱う
        element_order=mesh.element_order,
    )
    return LoadedModel(study, mesh_as_read=mesh, mesh=mesh)


def load_case(path: str | Path) -> LoadedModel:
    """ケースファイル（YAML）と、参照しているメッシュを読む。"""
    study = Study.load(path)
    mesh_as_read = read_nastran(study.resolved_mesh_file(), length_unit=study.length_unit)
    # メッシュにあるのに YAML に無い PID を補う
    known = {m.pid for m in study.materials}
    study.materials += [
        Material(pid=pid, sigma=0.0) for pid in mesh_as_read.solid_pids() if pid not in known
    ]
    study.materials.sort(key=lambda m: m.pid)
    return LoadedModel(study, mesh_as_read, study.apply_element_order(mesh_as_read))


def _electrode_changes(old: list[ElectrodeSpec], new: list[ElectrodeSpec]) -> list[str]:
    """電極の変更を「電極 E1 の総電流」「電極 E3 を追加」のような言葉で並べる。

    数が同じなら並び順で対応づける。GUI の改名はその場で名前だけを書き換えるので、
    名前で対応づけると改名が「削除と追加」に見えてしまう。数が違えば名前で対応づける。
    """
    def parts(a: ElectrodeSpec, b: ElectrodeSpec) -> list[str]:
        what = []
        if a.role != b.role:
            what.append(tr("role"))
        if a.current != b.current:
            what.append(tr("total current"))
        if a.to_dict()["faces"] != b.to_dict()["faces"]:
            what.append(tr("faces"))
        if a.distribution != b.distribution:
            what.append(tr("load distribution"))
        elif a.is_complete and a.contact_impedance != b.contact_impedance:
            what.append(tr("contact impedance"))
        return what

    def changed(name: str, what: list[str]) -> str:
        return tr("{what} of electrode {name}", what=tr("/").join(what), name=name)

    out: list[str] = []
    if len(old) == len(new):
        for a, b in zip(old, new):
            what = parts(a, b)
            if a.name != b.name:
                what.insert(0, tr("name ({old} → {new})", old=a.name, new=b.name))
            if what:
                out.append(changed(b.name, what))
        return out
    before = {e.name: e for e in old}
    after = {e.name: e for e in new}
    out += [tr("electrode {name} removed", name=n) for n in before if n not in after]
    out += [tr("electrode {name} added", name=n) for n in after if n not in before]
    for name in after:
        if name in before and (what := parts(before[name], after[name])):
            out.append(changed(name, what))
    return out


class Session:
    """開いているモデルと解析条件、直近の結果。"""

    def __init__(self) -> None:
        self.study: Study | None = None
        #: 表示・解析に使うメッシュ。要素の次数が 2 なら、読み込んだものを 2 次に上げたもの
        self.mesh: Mesh | None = None
        #: ファイルから読み込んだままのメッシュ。要素の次数を切り替えるときの元（SPEC §2.3）
        self._mesh_as_read: Mesh | None = None
        self.solution: Solution | None = None
        #: `solution` を解いたときの解析条件の写し。実行サマリ（SPEC §5.5）に残すのは
        #: これで、いま編集中の `study` ではない（解いた後に編集されうるため）
        self.solved_study: Study | None = None
        #: 3D ビューに描くデータ（`scene.py`）
        self.scene = Scene(self)
        #: 電極の面を選ぶ・編集する操作（`electrode_faces.py`）
        self.faces = ElectrodeFaces(self)
        #: VTU の書き出しで最後に選んだ五面体の並び（`vtu_wedge_order`。SPEC §5.5）。
        #: 開く ParaView の好みなので解析条件には入れない
        self._chosen_vtu_wedge_order: str | None = None
        # Undo / Redo（SPEC §8 M7）。
        # 解析条件は Study 1 つに閉じていて、メッシュも結果も含まないので、
        # 操作ごとに丸ごと複製して積むだけで済む。差分を持つ設計は
        # 「どの編集を記録し忘れたか」を追う手間に見合わない
        self._undo: list[tuple[str, Study]] = []
        self._redo: list[tuple[str, Study]] = []
        #: 最後に開いた・保存したときの解析条件の写し。閉じるときに、保存していない
        #: 変更があるかをこれと比べて決める（Undo で戻せば「変更なし」に戻る）
        self._saved_study: Study | None = None
        #: メッシュを開くたびに増える番号。3D ビューはこれが変わったときだけ
        #: 視点をモデル全体に合わせ直す（それ以外の描き直しでは利用者のズームを保つ）
        self.mesh_serial = 0

    # --- Undo / Redo --------------------------------------------------------

    def checkpoint(self, label: str) -> None:
        """これから変える直前の状態を積む。編集を始める**前**に呼ぶこと。

        GUI の入力欄は 1 文字打つたびに値を反映するので、素直に積むと
        「1 文字ぶん戻る」undo が大量にできてしまう。**同じ操作が続いている間は
        まとめる**（直前の checkpoint と名前が同じなら積み直さない）。
        別の操作を挟めば名前が変わるので、そこで区切られる。
        """
        if self.study is None:
            return
        if self._undo and self._undo[-1][0] == label:
            return  # 同じ操作の続き。最初の状態だけ残す
        self._undo.append((label, copy.deepcopy(self.study)))
        if len(self._undo) > UNDO_DEPTH:
            self._undo.pop(0)
        self._redo.clear()

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo_label(self) -> str:
        return self._undo[-1][0] if self._undo else ""

    def redo_label(self) -> str:
        return self._redo[-1][0] if self._redo else ""

    def undo(self) -> str:
        """1 つ前の状態に戻す。戻した操作の名前を返す。"""
        if not self._undo or self.study is None:
            return ""
        label, previous = self._undo.pop()
        self._redo.append((label, copy.deepcopy(self.study)))
        self.study = previous
        return label

    def redo(self) -> str:
        """取り消した操作をやり直す。やり直した操作の名前を返す。"""
        if not self._redo or self.study is None:
            return ""
        label, following = self._redo.pop()
        self._undo.append((label, copy.deepcopy(self.study)))
        self.study = following
        return label

    def clear_history(self) -> None:
        """履歴を捨てる（モデルやケースを開き直したとき）。"""
        self._undo.clear()
        self._redo.clear()

    # --- 読み込み -----------------------------------------------------------

    def open_mesh(self, path: str | Path, length_unit: str, mesh: Mesh | None = None) -> Study:
        """メッシュを読んで開く（[`load_mesh`]）。"""
        return self.take_model(load_mesh(path, length_unit, mesh))

    def open_case(self, path: str | Path) -> Study:
        """ケースファイルを読んで開く（[`load_case`]）。"""
        return self.take_model(load_case(path))

    def take_model(self, loaded: LoadedModel) -> Study:
        """読み終えたモデルに差し替える。前のモデルの結果と Undo の記録は捨てる。"""
        self.clear_history()
        self._mesh_as_read = loaded.mesh_as_read
        self._take_mesh(loaded.mesh)
        self.study = loaded.study
        self._mark_saved()
        return self.study

    def file_element_order(self) -> int:
        """読み込んだファイルの要素の次数（10 節点の CTETRA なら 2）。"""
        if self._mesh_as_read is None:
            return 1
        return self._mesh_as_read.element_order

    def element_order_out_of_sync(self) -> bool:
        """表示・解析に使うメッシュの次数が、解析条件の要素の次数と食い違っているか。"""
        if self.study is None or self._mesh_as_read is None or self.mesh is None:
            return False
        wanted = max(self.study.element_order, self._mesh_as_read.element_order)
        return wanted != self.mesh.element_order

    def mesh_in_wanted_order(self) -> Mesh | None:
        """解析条件の要素の次数に合わせたメッシュ。もう揃っていれば None（SPEC §2.3）。

        次数が 2 なら読み込んだ 1 次のメッシュを 2 次に上げたもの、1 なら読み込んだままの
        メッシュ。大きなモデルでは時間がかかるので、GUI は別のスレッドで呼ぶ（`Session` は
        書き換えない）。できたものは [`take_element_order`] に渡す。
        """
        if not self.element_order_out_of_sync():
            return None
        return self.study.apply_element_order(self._mesh_as_read)

    def take_element_order(self, mesh: Mesh) -> None:
        """次数を変えたメッシュに入れ替える。節点の数が変わるので結果は捨てるが、
        **形は同じなので視点は保つ**（`mesh_serial` は変えない）。領域・電極の見せ方も残す。
        """
        self._take_mesh(mesh, same_shape=True)

    def sync_element_order(self) -> bool:
        """表示・解析に使うメッシュを、解析条件の要素の次数に合わせる。入れ替えたら True。

        Undo / Redo で次数が戻ったときもこれで追いつく。
        """
        mesh = self.mesh_in_wanted_order()
        if mesh is not None:
            self.take_element_order(mesh)
        return mesh is not None

    def _take_mesh(self, mesh: Mesh, same_shape: bool = False) -> None:
        """メッシュを入れ替え、前のメッシュの結果と表示用のデータを捨てる。

        `same_shape` は次数だけを変えたとき。視点と、領域・電極の見せ方を残す
        （別のモデルを開いたときは、どちらも前のモデルのものなので捨てる）。
        """
        self.mesh = mesh
        self.solution = None
        self.solved_study = None
        if not same_shape:
            self.mesh_serial += 1
        self.scene.forget_model(keep_views=same_shape)
        self.faces.forget_model()

    def save_case(self, path: str | Path) -> None:
        self.require_study().save(path)
        self._mark_saved()

    def _mark_saved(self) -> None:
        self._saved_study = copy.deepcopy(self.study)

    def is_modified(self) -> bool:
        """最後に開いた・保存したときから解析条件が変わっているか（閉じるときの確認に使う）。

        編集の記録ではなく中身を比べるので、Undo で元に戻せば「変更なし」になる。
        """
        return self.study is not None and self.study != self._saved_study

    # --- 設定 ---------------------------------------------------------------

    def set_conductivity(self, pid: int, sigma: float, name: str | None = None) -> None:
        material = self._material(pid)
        if material is None:
            materials = self.require_study().materials
            materials.append(Material(pid=pid, sigma=sigma, name=name or ""))
            materials.sort(key=lambda m: m.pid)
            return
        material.sigma = sigma
        if name is not None:
            material.name = name

    def conductivity_of(self, pid: int) -> float:
        material = self._material(pid)
        return 0.0 if material is None else material.sigma

    def region_name(self, pid: int) -> str:
        material = self._material(pid)
        return "" if material is None else material.name

    def _material(self, pid: int) -> Material | None:
        return next((m for m in self.require_study().materials if m.pid == pid), None)

    def add_electrode(
        self,
        name: str,
        role: str = "anode",
        current: float = 2.0e-3,
        shell_pids: list[int] | None = None,
    ) -> ElectrodeSpec:
        study = self.require_study()
        self._require_free_name(name)
        spec = ElectrodeSpec(
            name=name, role=role, current=current, shell_pids=list(shell_pids or [])
        )
        study.electrodes.append(spec)
        return spec

    def rename_electrode(self, old: str, new: str) -> ElectrodeSpec:
        """電極の名前を変える。**ほかの電極と同じ名前にはできない。**

        電極名は結果とケースファイルで電極を指す鍵で、GUI のツリーや削除も
        名前で引いている。重複を許すと、削除で両方消える・同名の陽極と陰極が
        同じ面を指しても重なりとして捕まらない、といった壊れ方をする。
        """
        spec = self.electrode(old)
        if spec is None:
            raise make_error(tr("There is no electrode {name}", name=old))
        new = new.strip()
        if new == old:
            return spec
        self._require_free_name(new)
        spec.name = new
        self.scene.rename_electrode(old, new)
        return spec

    def _require_free_name(self, name: str) -> None:
        if not name.strip():
            raise make_error(
                tr("The electrode name is empty"),
                hint=tr("Give it a name such as E1 or E2"),
            )
        if self.electrode(name) is not None:
            raise make_error(
                tr("Electrode {name} already exists", name=name),
                hint=tr(
                    "Give each electrode a different name "
                    "(the name identifies the electrode in results and case files)"
                ),
            )

    def remove_electrode(self, name: str) -> None:
        study = self.require_study()
        study.electrodes = [e for e in study.electrodes if e.name != name]

    def electrode(self, name: str) -> ElectrodeSpec | None:
        return next((e for e in self.require_study().electrodes if e.name == name), None)

    # --- 実行 ---------------------------------------------------------------

    def build_case(self) -> Case:
        """`facetsetfem.Case` を組み立てる。σ が未設定（0）のままなら分かりやすく止める。"""
        study = self.require_study()
        missing = [m.pid for m in study.materials if m.sigma <= 0.0]
        if missing:
            raise make_error(
                tr(
                    "Some regions have no conductivity: PID={pids}",
                    pids=", ".join(str(p) for p in missing),
                ),
                hint=tr("Select the region in the model tree and enter σ [S/m]"),
            )
        return study.build_case(self.require_mesh())

    def validate(self) -> list[str]:
        """実行前の整合性チェック（SPEC §6.2 の手順 4）。警告の一覧を返す。"""
        return self.build_case().validate()

    def problems(self) -> tuple[list[str], list[str]]:
        """実行前の整合性チェックの `(不備, 警告)` を**全部**（SPEC §6.2 の手順 4）。

        `validate` は不備の 1 件目で例外になるが、GUI は全部を一覧にして一度に直させる。
        σ 未設定（0）の領域は Case に渡せない（Case が拒む）ので外して組み、
        コアの検査に「導電率が未設定」として拾わせる。
        """
        study = copy.copy(self.require_study())
        study.materials = [m for m in study.materials if m.sigma > 0.0]
        return study.build_case(self.require_mesh()).problems()

    def electrode_info(self, name: str | None = None) -> list[dict]:
        """電極の合計面積と平均電流密度（SPEC §6.2 の手順 3）。

        `name` を指定すると**その電極だけ**を見る。GUI は電極を 1 つずつ設定して
        いくので、まだ面を割り当てていない別の電極のせいで、いま編集している
        電極の面積が出せなくなるのを避けるため。

        **σ が未設定の領域があっても出す。** 面積は電極面の形だけで決まり
        （`assemble_load` は σ を見ない）、シェル要素の無いモデルでは σ を入れる前に
        電極を置いていくことが多い。以前は σ の検査に引っかかって、面積の代わりに
        「導電率が未設定」と出ていた。
        """
        study = copy.copy(self.require_study())
        if name is not None:
            study.electrodes = [e for e in study.electrodes if e.name == name]
        # σ は荷重ベクトルに効かない。未設定（0）のまま渡すと Case が拒むので外す
        study.materials = []
        return study.build_case(self.require_mesh()).electrode_info()

    def prepare_solve(self) -> tuple[Case, Study]:
        """solve に渡すケースと、**その時点の解析条件の写し**を返す。

        GUI は solve を別スレッドで回すので、終わるまでの間にも条件を編集できる。
        実行サマリ（SPEC §5.5）に残すのは解いた条件そのものでなければならないので、
        ケースを組み立てた瞬間に写しを取っておき、結果と一緒に `set_solution` へ渡す。
        """
        case = self.build_case()
        return case, copy.deepcopy(self.require_study())

    def solve(self, progress: Callable[[int, float], bool] | None = None) -> Solution:
        case, study = self.prepare_solve()
        self.set_solution(case.solve(progress=progress), study)
        return self.solution

    def set_solution(self, solution: Solution, study: Study) -> None:
        """外（ワーカースレッド）で解いた結果を、解いたときの条件の写しと一緒に取り込む。"""
        self.solution = solution
        self.solved_study = study
        self.scene.forget_solution()

    def changes_since_solve(self) -> list[str]:
        """結果を出したときから変わった解析条件（人が読める短い言葉で）。空なら結果は最新。

        解いたときの条件の写し（`solved_study`）といまの条件を比べる。比べるのは
        **答えが変わるものだけ**:

        - 導電率、電極（役割・総電流・面・荷重の配り方・名前）
        - 収束判定と最大反復回数（答えの精度が変わる）
        - 電位の基準（φ の値がずれる。E と J は変わらない）

        バックエンドと前処理は比べない。バックエンドを変えても答えはビット単位で同じで、
        前処理を変えても収束判定の範囲でしか変わらない（SPEC §4.4 / §4.5）。領域の名前と
        書き出し先も答えを変えない。比べるので、Undo で解いたときの条件に戻せば
        「最新」に戻る。
        """
        old, new = self.solved_study, self.study
        if self.solution is None or old is None or new is None:
            return []
        changes: list[str] = []

        old_sigma = {m.pid: m.sigma for m in old.materials}
        new_sigma = {m.pid: m.sigma for m in new.materials}
        pids = sorted(p for p in old_sigma.keys() | new_sigma.keys()
                      if old_sigma.get(p) != new_sigma.get(p))
        if pids:
            changes.append(tr("σ (PID {pids})", pids=", ".join(str(p) for p in pids)))

        changes.extend(_electrode_changes(old.electrodes, new.electrodes))

        if old.solver.tolerance != new.solver.tolerance:
            changes.append(tr("convergence tolerance"))
        if old.solver.max_iterations != new.solver.max_iterations:
            changes.append(tr("maximum iterations"))
        if old.output.reference_potential != new.output.reference_potential:
            changes.append(tr("potential reference"))
        return changes

    # --- 統計と書き出し（SPEC §5.2 / §5.5）-----------------------------------

    def region_stats(self) -> list[dict]:
        """領域ごとの統計（SPEC §5.2）。まだ解いていなければ空。"""
        if self.solution is None:
            return []
        return self.solution.region_stats()

    def write_region_stats_csv(self, path) -> None:
        self.require_solution().write_region_stats_csv(path)

    def write_nodes_csv(self, path) -> None:
        """節点ごとの結果（座標と電位）の CSV（SPEC §5.5）。"""
        self.require_solution().write_nodes_csv(path)

    def write_elements_csv(self, path) -> None:
        """要素ごとの結果（重心の座標と E・J など）の CSV（SPEC §5.5）。"""
        self.require_solution().write_elements_csv(path)

    def export_nastran(self, path) -> list[tuple[str, int]]:
        """メッシュに電極の面をシェル要素として書き足して Nastran で書き出す（SPEC §3.1）。

        電極ごとに新しい PSHELL の PID を振り、`[(電極名, PID), …]` を返す。座標は
        メッシュを読み込んだ単位で書く。解いていなくても書き出せる（導電率も要らない）。
        要素の次数が 2 なら、2 次に上げたメッシュ（10 節点の CTETRA と CTRIA6）を書く。
        """
        study = self.require_study()
        if not study.electrodes:
            raise make_error(
                tr("There are no electrodes to export"),
                hint=tr("Add electrodes first (Electrodes → Add electrode)"),
            )
        return study.build_case(self.require_mesh(), materials=False).write_nastran(path)

    def write_convergence_csv(self, path) -> None:
        self.require_solution().write_convergence_csv(path)

    def write_summary_json(self, path) -> None:
        """実行サマリ JSON（プロビナンス付き。SPEC §5.5）。

        解析条件は**解いたときの写し**（`solved_study`）を残す。ディスク上の
        ケースファイルを読むと、保存していない編集や解いた後の編集が反映されず、
        .bdf から開いた場合は何も残らなかった。
        """
        solution = self.require_solution()
        study = self.solved_study
        solution.write_summary_json(
            path,
            case_text=None if study is None else study.to_yaml(),
            case_file=None if study is None else study.path,
        )

    def has_wedges(self) -> bool:
        """五面体（CPENTA）を含むか。VTU の書き出しで並びを選ばせるかを決める（SPEC §5.5）。

        四面体・六面体だけなら、VTU の中身は読む側の VTK の版によらない。
        """
        return any(kind == "CPENTA" and n for kind, n in self.require_mesh().element_counts())

    def vtu_wedge_order(self) -> str:
        """VTU に書く五面体の節点の並び（SPEC §5.5）。

        このセッションの書き出しで選んだもの、無ければケースの `output.vtu_wedge_order`、
        それも無ければ既定（`wedge_order_choices()` の先頭。ParaView 6.2 以降向け）。
        """
        if self._chosen_vtu_wedge_order is not None:
            return self._chosen_vtu_wedge_order
        if self.study is not None and self.study.output.vtu_wedge_order:
            return self.study.output.vtu_wedge_order
        return wedge_order_choices()[0]

    def write_vtu(self, path, wedge_order: str | None = None) -> None:
        """結果を VTU に書く。`wedge_order` を省けば [`vtu_wedge_order`] に従う。

        指定した並びは次の書き出しの既定として覚える（保存ダイアログの初期選択）。
        """
        order = parse_wedge_order(wedge_order) if wedge_order else self.vtu_wedge_order()
        self.require_solution().write_vtu(path, wedge_order=order)
        if wedge_order:
            self._chosen_vtu_wedge_order = order

    # --- 内部 ---------------------------------------------------------------

    def require_solution(self) -> Solution:
        if self.solution is None:
            raise make_error(
                tr("Nothing has been solved yet"),
                hint=tr("Solve with Run → Solve (F5) before exporting"),
            )
        return self.solution

    def require_mesh(self) -> Mesh:
        if self.mesh is None:
            raise make_error(
                tr("No mesh is loaded"),
                hint=tr("Choose a .bdf / .nas file with File → Open model"),
            )
        return self.mesh

    def require_study(self) -> Study:
        if self.study is None:
            raise make_error(
                tr("No model is open"),
                hint=tr("Choose a .bdf / .nas file with File → Open model"),
            )
        return self.study
