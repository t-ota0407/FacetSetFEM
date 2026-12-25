"""3D ビューで選べる表示量の一覧（SPEC §6.2 の手順 6）。Qt に依存しない。"""

from __future__ import annotations

from dataclasses import dataclass

from ..i18n import N_

__all__ = [
    "DEFAULT_RESULT_FIELD",
    "DISPLAY_FIELDS",
    "FIELD_ARRAYS",
    "NODAL_VALUE_WARNING",
    "SHAPE_FIELD",
    "DisplayField",
    "field_by_key",
]

#: 色分けせず形だけを見せる表示（既定）
SHAPE_FIELD = "shape"


@dataclass(frozen=True)
class DisplayField:
    """3D ビューで切り替えられる表示量（SPEC §6.2 の手順 6）。"""

    key: str
    label: str
    #: "point" なら節点値、"cell" なら要素値
    location: str
    #: 結果が無くても表示できるか
    needs_solution: bool = True
    #: 等値面を取るときに使う量の名前。等値面にできない量は None
    iso_quantity: str | None = None

    @property
    def is_element_value(self) -> bool:
        return self.location == "cell"


#: 表示量の一覧。要素値と節点値の両方を出す（SPEC §5.1）
#:
#: 先頭が既定。**PID で色分けしない**——PID は領域を識別する番号で、
#: 大小に意味が無い。連続的なカラーマップに載せると「51 は 62 より小さい」
#: という無い情報を描いてしまう（頭部モデルは 62 領域ある）。
#: 形は陰影と稜線で見せ、色は物理量のためにとっておく。
DISPLAY_FIELDS: list[DisplayField] = [
    DisplayField(SHAPE_FIELD, N_("Shape (no colouring)"), "none", needs_solution=False),
    DisplayField("PID", N_("Colour by region (PID)"), "cell", needs_solution=False),
    DisplayField("phi [V]", N_("Potential φ [V]"), "point", iso_quantity="phi"),
    DisplayField(
        "|E| [V/m]", N_("Electric field |E| [V/m] (element)"), "cell", iso_quantity="e_magnitude"
    ),
    DisplayField(
        "|J| [A/m2]", N_("Current density |J| [A/m²] (element)"), "cell", iso_quantity="j_magnitude"
    ),
    DisplayField(
        "power density [W/m3]",
        N_("Power density σ|E|² [W/m³] (element)"),
        "cell",
        iso_quantity="power_density",
    ),
    DisplayField(
        "|E| (nodal) [V/m]",
        N_("Electric field |E| [V/m] (nodal, smoothed)"),
        "point",
        iso_quantity="e_magnitude",
    ),
    DisplayField(
        "|J| (nodal) [A/m2]",
        N_("Current density |J| [A/m²] (nodal, smoothed)"),
        "point",
        iso_quantity="j_magnitude",
    ),
    # 皮膚を通って電極から流れ込む電流密度。電極の外は 0（SPEC §2.5 / §5.5）
    DisplayField(
        "electrode current density [A/m2]",
        N_("Current density into the skin at the electrodes [A/m²]"),
        "point",
    ),
]


#: 既定で解いたあとに切り替える表示量（電流密度）
DEFAULT_RESULT_FIELD = "|J| [A/m2]"


#: 表示量ごとの配列の取り出し方（`Scene.grid` が貼るものと同じ）
FIELD_ARRAYS = {
    "phi [V]": lambda r: r.potential,
    "|E| [V/m]": lambda r: r.e_magnitude,
    "|J| [A/m2]": lambda r: r.j_magnitude,
    "power density [W/m3]": lambda r: r.power_density,
    "|E| (nodal) [V/m]": lambda r: r.nodal_average("e_magnitude"),
    "|J| (nodal) [A/m2]": lambda r: r.nodal_average("j_magnitude"),
    "electrode current density [A/m2]": lambda r: r.electrode_current_density,
}


def field_by_key(key: str) -> DisplayField | None:
    """表示量を鍵から引く。"""
    for f in DISPLAY_FIELDS:
        if f.key == key:
            return f
    return None


#: 節点値は平滑化されているという注意（SPEC §5.1 で GUI 上に明示することになっている）
NODAL_VALUE_WARNING = N_(
    "Nodal values are smoothed by volume-weighted averaging. Use element values to judge maxima."
)
