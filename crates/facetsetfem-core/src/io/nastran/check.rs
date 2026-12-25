//! 読み込んだ要素の形の検査（SPEC §2.3 / §3.1）。
//!
//! アセンブリでも形の悪い要素はエラーになるが、ここで見ておくと**全ての不正な要素を
//! 一度に**報告できる。

use super::build::SAMPLE_LIMIT;
use crate::element::tet10::{self, Orientation};
use crate::element::{ElementKind, Hex8, Penta6, shape, tet4_signed_volume};
use crate::error::{FacetSetFemError, Result, format_sample_list};
use crate::mesh::Mesh;

/// 退化要素とみなす無次元体積のしきい値。`|V| / h³` がこれ以下なら潰れている。
///
/// 形の良い四面体では `V / h³ ≈ 0.118`。極端に薄いスライバ要素を誤検出しないよう、
/// 「数値的に完全に潰れている」ものだけを捕まえる値にしてある。
const DEGENERATE_VOLUME_RATIO: f64 = 1.0e-12;

/// Tet4 の退化・節点順序を検査する（SPEC §3.1）。
///
/// - 体積が数値的にゼロ ＝ 潰れた要素。剛性行列が作れないのでエラー
/// - 体積が負 ＝ 節点順序の反転。要素剛性は |V| を使うので計算は可能。警告に留める
///
/// Hex8 / Penta6 は積分点ごとにヤコビアンを見る必要があるので
/// [`check_isoparametric_geometry`] で別に扱う。
pub(super) fn check_tet4_geometry(mesh: &Mesh, warnings: &mut Vec<String>) -> Result<()> {
    let Some(block) = mesh.block(ElementKind::Tet4) else {
        return Ok(());
    };
    let mut degenerate: Vec<String> = Vec::new();
    let mut inverted: Vec<String> = Vec::new();
    for e in 0..block.len() {
        let v = tet4_signed_volume(&mesh.tet4_coords(block.conn_of(e)));
        let h = mesh.element_max_edge(block, e);
        if h <= 0.0 || v.abs() <= DEGENERATE_VOLUME_RATIO * h * h * h {
            degenerate.push(block.ids()[e].to_string());
        } else if v < 0.0 {
            inverted.push(block.ids()[e].to_string());
        }
    }
    if !degenerate.is_empty() {
        return Err(FacetSetFemError::model(crate::tr!(
            "Some CTETRA elements are degenerate with zero volume ({}): EID={}",
            "体積がゼロの退化した CTETRA があります（{} 件）: EID={}",
            degenerate.len(),
            format_sample_list(&degenerate, SAMPLE_LIMIT)
        ))
        .with_card("CTETRA")
        .with_hint(crate::tr!(
            "The 4 nodes lie in one plane, or the same node is referenced more than once. \
             Fix these elements in the mesh generator",
            "4 節点が同一平面上にあるか、同じ節点を重複して参照しています。\
             メッシュ生成側で該当要素を修正してください"
        )));
    }
    if !inverted.is_empty() {
        warnings.push(crate::tr!(
            "Some CTETRA elements have reversed node order (negative signed volume) ({}): EID={}. \
             The element stiffness uses |V|, so the results are not affected",
            "節点順序が反転している（符号付き体積が負の）CTETRA があります（{} 件）: EID={}。\
             要素剛性は |V| で計算するため結果には影響しません",
            inverted.len(),
            format_sample_list(&inverted, SAMPLE_LIMIT)
        ));
    }
    Ok(())
}

/// Hex8 / Penta6 のヤコビアンを検査する（SPEC §2.3 / §3.1）。
///
/// これらの要素は Tet4 と違い `det J` が要素内で一定でないため、
/// **全ての積分点**で正であることを確かめる必要がある。1 点でも `det J ≤ 0` なら
/// 要素剛性が作れないので、EID を挙げてエラーにする。
///
/// Tet4 の「符号付き体積が負なら警告」（節点順序の反転にすぎない）と扱いが違うのは、
/// 六面体・五面体では負のヤコビアンが単なる反転とは限らず、
/// 面がねじれて自己交差している場合があるため。どちらなのかを読み込み時に
/// 判定するより、EID を出して直してもらうほうが確実で親切。
///
/// アセンブリでも同じ検査をしているが（`element::shape::stiffness`）、
/// ここで見ておくと**全ての不正要素を一度に**報告できる。
pub(super) fn check_isoparametric_geometry(mesh: &Mesh) -> Result<()> {
    for kind in [ElementKind::Hex8, ElementKind::Penta6] {
        let Some(block) = mesh.block(kind) else {
            continue;
        };
        let mut bad: Vec<String> = Vec::new();
        for e in 0..block.len() {
            let conn = block.conn_of(e);
            let mut buffer = [[0.0f64; 3]; shape::MAX_ELEMENT_NODES];
            let points = &mut buffer[..conn.len()];
            mesh.gather_coords(conn, points);
            let volume = match kind {
                ElementKind::Hex8 => shape::volume::<Hex8>(points),
                _ => shape::volume::<Penta6>(points),
            };
            let h = mesh.element_max_edge(block, e);
            let degenerate = match volume {
                Ok(v) => h <= 0.0 || v <= DEGENERATE_VOLUME_RATIO * h * h * h,
                Err(_) => true,
            };
            if degenerate {
                bad.push(block.ids()[e].to_string());
            }
        }
        if !bad.is_empty() {
            let card = kind.card_name();
            let order = match kind {
                ElementKind::Hex8 => crate::tr!(
                    "G1–G4 form the bottom face, counterclockwise when seen from the G5–G8 side, and G5–G8 lie directly above them",
                    "G1〜G4 が底面（G5〜G8 の側から見て反時計回り）、G5〜G8 がその真上"
                ),
                _ => crate::tr!(
                    "G1–G3 form the bottom face, counterclockwise when seen from the G4–G6 side, and G4–G6 lie directly above them",
                    "G1〜G3 が底面（G4〜G6 の側から見て反時計回り）、G4〜G6 がその真上"
                ),
            };
            return Err(FacetSetFemError::model(crate::tr!(
                "Some {card} elements have a non-positive Jacobian ({}): EID={}",
                "ヤコビアンが正でない {card} があります（{} 件）: EID={}",
                bad.len(),
                format_sample_list(&bad, SAMPLE_LIMIT)
            ))
            .with_card(card)
            .with_hint(crate::tr!(
                "The node order is reversed, or the element is collapsed or twisted. For {card}, {order}. \
                 Fix these elements in the mesh generator",
                "節点の並びが逆か、要素が潰れている／ねじれています。{card} の並びは {order} です。\
                 メッシュ生成側で該当要素を修正してください"
            )));
        }
    }
    Ok(())
}

/// 10 節点の CTETRA のヤコビアンを検査する（SPEC §2.3 / §3.1）。
///
/// 辺が曲がりうるので、10 節点と積分点の全てで `det J` の符号を見る
/// （[`tet10::orientation`]）。
///
/// - 符号が混じる・ゼロになる ＝ 中点が辺の中央から離れすぎて要素が裏返っている。エラー
/// - 全ての点で負 ＝ 節点順序の反転。Tet4 と同じく |det J| で計算できるので警告に留める
/// - 体積が数値的にゼロ ＝ 潰れた要素。エラー
pub(super) fn check_tet10_geometry(mesh: &Mesh, warnings: &mut Vec<String>) -> Result<()> {
    let Some(block) = mesh.block(ElementKind::Tet10) else {
        return Ok(());
    };
    let mut bad: Vec<String> = Vec::new();
    let mut inverted: Vec<String> = Vec::new();
    for e in 0..block.len() {
        let mut points = [[0.0f64; 3]; 10];
        mesh.gather_coords(block.conn_of(e), &mut points);
        let h = mesh.element_max_edge(block, e);
        let degenerate = match tet10::volume(&points) {
            Ok(v) => h <= 0.0 || v <= DEGENERATE_VOLUME_RATIO * h * h * h,
            Err(_) => true,
        };
        if degenerate {
            bad.push(block.ids()[e].to_string());
        } else if tet10::orientation(&points) == Orientation::Inverted {
            inverted.push(block.ids()[e].to_string());
        }
    }
    if !bad.is_empty() {
        return Err(FacetSetFemError::model(crate::tr!(
            "Some 10-node CTETRA elements are collapsed, or their Jacobian changes sign inside \
             the element ({}): EID={}",
            "潰れているか、要素の中でヤコビアンの符号が変わる 10 節点の CTETRA があります\
             （{} 件）: EID={}",
            bad.len(),
            format_sample_list(&bad, SAMPLE_LIMIT)
        ))
        .with_card("CTETRA")
        .with_hint(crate::tr!(
            "A mid-side node (G5–G10) is too far from the middle of its edge, or the corners \
             lie in one plane. Fix these elements in the mesh generator",
            "辺の中点（G5〜G10）が辺の中央から離れすぎているか、頂点が同一平面上にあります。\
             メッシュ生成側で該当要素を修正してください"
        )));
    }
    if !inverted.is_empty() {
        warnings.push(crate::tr!(
            "Some 10-node CTETRA elements have reversed node order (negative Jacobian) ({}): \
             EID={}. The element stiffness uses |det J|, so the results are not affected",
            "節点順序が反転している（ヤコビアンが負の）10 節点の CTETRA があります（{} 件）: \
             EID={}。要素剛性は |det J| で計算するため結果には影響しません",
            inverted.len(),
            format_sample_list(&inverted, SAMPLE_LIMIT)
        ));
    }
    Ok(())
}
