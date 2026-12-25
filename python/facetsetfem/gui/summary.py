"""画面とログに出す要約の文章と表（SPEC §3.2 / §5.2 / §5.3 / §6.2）。Qt に依存しない。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .. import describe_bounding_box
from ..i18n import N_, tr

if TYPE_CHECKING:
    from .state import Session

__all__ = [
    "REGION_STATS_COLUMNS",
    "STALE_COLOR",
    "mesh_summary",
    "region_stats_rows",
    "result_summary",
    "stale_result_message",
]

#: 領域統計の表の見出し（SPEC §5.2）
#: 英語のまま持ち、表に出すときに `tr` を通す
REGION_STATS_COLUMNS = [
    "PID",
    N_("Name"),
    "σ [S/m]",
    N_("Elements"),
    N_("Volume [cm³]"),
    N_("Power [mW]"),
    N_("|J| max [A/m²]"),
    N_("|J| mean [A/m²]"),
    N_("|J| median [A/m²]"),
    N_("|J| 99% [A/m²]"),
    N_("|E| max [V/m]"),
    N_("|E| 99% [V/m]"),
    N_("Hotspot EID"),
]

#: 全領域の行の名前（`facetsetfem_core::post::stats::ALL_REGIONS_NAME` と同じ。表示するときに訳す）
ALL_REGIONS_NAME = N_("(all regions)")

#: 電位の丸め誤差とみなす大きさ（電極間電位差に対する割合）。これ以下は 0 と書く
POTENTIAL_ROUNDOFF = 1e-12

#: 電位の基準の書き方（結果の要約に出す）
REFERENCE_LABELS = {"cathode_mean": N_("mean of the cathodes"), "zero_mean": N_("mean of all nodes")}

#: 結果が古い条件のものだと知らせるときの色（結果ページの帯・ステータスバー・ツリー）
STALE_COLOR = "#b34700"


def stale_result_message(changes: list[str]) -> str:
    """結果が古いことの説明。`changes` は `Session.changes_since_solve()` の戻り値。"""
    if not changes:
        return ""
    return tr(
        "This result is for the conditions at the time of solving. Changed since then: {changes}. "
        "Press F5 (Run → Solve) to solve again with the current conditions.",
        changes=tr(", ").join(changes),
    )


def mesh_summary(session: Session) -> str:
    """読み込みレポートの要約（SPEC §3.2 の単位確認表示を含む）。"""
    mesh = session.require_mesh()
    shells = ", ".join(str(p) for p in mesh.shell_pids()) or tr("(none)")
    if mesh.element_order == 1:
        order = tr("1 (first-order elements)")
    elif session.file_element_order() == 2:
        order = tr("2 (second-order elements in the file)")
    else:
        order = tr("2 (raised from the first-order mesh in the file)")
    lines = [
        tr("File: {path}", path=mesh.source),
        tr("Length unit: {unit}", unit=mesh.length_unit),
        tr("Size: {size}", size=describe_bounding_box(mesh)),
        tr("Nodes: {n:,}", n=mesh.n_nodes),
        tr(
            "Elements: {n:,} ({counts})",
            n=mesh.n_elements,
            counts=", ".join(f"{k} {n:,}" for k, n in mesh.element_counts()),
        ),
        tr("Element order: {order}", order=order),
        tr("Regions (PSOLID): {pids}", pids=", ".join(str(p) for p in mesh.solid_pids())),
        tr("Electrode candidate faces (PSHELL): {pids}", pids=shells),
    ]
    report = mesh.report
    for name, count, line in report.unsupported:
        lines.append(
            tr(
                "[Unsupported] {name}: {count} (first at line {line})",
                name=name, count=count, line=line,
            )
        )
    for w in report.warnings:
        lines.append(tr("[Warning] {text}", text=w))
    return "\n".join(lines)


def result_summary(session: Session) -> str:
    """結果と保存則チェックの要約（SPEC §5.3 / §5.4）。"""
    result = session.solution
    if result is None:
        return tr("(not solved yet)")
    c = result.conservation
    lines = [
        tr(
            "Iterations: {n} (relative residual {r:.3e}, {backend})",
            n=result.iterations, r=result.residual, backend=result.backend,
        ),
        tr("Voltage between electrodes ΔV: {v:.6g} V", v=result.voltage),
        tr("Equivalent resistance R: {r:.6g} Ω", r=result.impedance),
        tr("Power P: {p:.6g} W", p=result.power),
        "",
        tr("Mean potential of each electrode:"),
    ]
    # 基準に選んだ電位（陰極の平均など）は理屈の上で 0 だが、丸め誤差で
    # 「-5.3e-17 V」と出ていた。電位差に比べて無視できる値は 0 と書く
    scale = max([abs(result.voltage)] + [abs(v) for _n, v in result.electrode_potentials])
    lines += [
        f"  {name}: {0.0 if abs(v) <= POTENTIAL_ROUNDOFF * scale else v:.6g} V"
        for name, v in result.electrode_potentials
    ]
    reference = REFERENCE_LABELS.get(
        session.solved_study.output.reference_potential if session.solved_study else "", ""
    )
    if reference:
        lines.append("  " + tr("(potential reference: {what} = 0 V)", what=tr(reference)))
    # 完全電極モデルの電極（SPEC §2.5）。電位は板の電位なので、皮膚の電位と縁の集中も出す
    complete = [e for e in result.electrodes if e["contact_impedance"] is not None]
    if complete:
        lines += ["", tr("Complete electrode model (SPEC §2.5):")]
        for e in complete:
            lines.append(
                "  "
                + tr(
                    "{name}: z = {z:.4g} Ω·cm², plate {u:.6g} V, skin mean {s:.6g} V, "
                    "current density into the skin max {peak:.4g} A/m² (mean {mean:.4g} A/m²)",
                    name=e["name"],
                    z=e["contact_impedance"] * 1e4,
                    u=e["potential"],
                    s=e["mean_surface_potential"],
                    peak=e["peak_current_density"],
                    mean=abs(e["mean_current_density"]),
                )
            )
        lines.append(
            "  " + tr("Power lost at the contacts: {p:.6g} W", p=c["contact_power"])
        )
    lines += [
        "",
        tr("Conservation checks (SPEC §5.4):"),
        # 総注入電流 I で割る（M2 で max|f| から変更。SPEC §2.2 (a)）
        "  " + tr("Current balance 1ᵀf/I: {v:.3e}", v=c["current_balance"]),
        "  " + tr("Energy balance relative error: {v:.3e}", v=c["energy_relative_error"]),
        "  " + tr("Discrete residual ‖Kφ−f‖/‖f‖: {v:.3e}", v=c["discrete_residual"]),
    ]
    if complete:
        lines.append(
            "  "
            + tr(
                "Largest deviation of the electrode currents from the settings: {v:.3e}",
                v=c["electrode_current_error"],
            )
        )
    warnings = list(c["warnings"]) + [
        w for w in result.warnings if w not in c["warnings"]
    ]
    if warnings:
        lines.append("")
        lines += [tr("[Warning] {text}", text=w) for w in warnings]
    else:
        lines.append("  " + tr("→ all within tolerance"))
    timings = result.timings
    lines += [
        "",
        tr(
            "Time [s]: {times}",
            times=", ".join(f"{k} {v:.3f}" for k, v in timings.items()),
        ),
    ]
    return "\n".join(lines)


def region_stats_rows(session: Session) -> list[list[str]]:
    """領域統計を表に出すための行（SPEC §5.2）。"""
    rows = []
    for s in session.region_stats():
        j, e = s["j_magnitude"], s["e_magnitude"]
        rows.append(
            [
                str(s["pid"]),
                # 全領域の行の名前はコアが言語に依らず付ける（CSV に出るため）。表示で訳す
                tr(s["name"]) if s["name"] == ALL_REGIONS_NAME else s["name"],
                f"{s['sigma']:.4g}",
                f"{s['n_elements']:,}",
                # m³ → cm³（見出しの単位と必ず揃える。以前は ×1e6 のまま mm³ と書いていた）
                f"{s['volume'] * 1e6:.4g}",
                f"{s['power'] * 1e3:.4g}",
                f"{j['max']:.4g}",
                f"{j['mean']:.4g}",
                f"{j['median']:.4g}",
                f"{j['p99']:.4g}",
                f"{e['max']:.4g}",
                f"{e['p99']:.4g}",
                str(s["hotspot"]["element_id"]),
            ]
        )
    return rows
