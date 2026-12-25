//! 剛性行列のアセンブリ（SPEC §2.3 / §4.1 / §4.2）。
//!
//! 要素ループの逐次版（[`assemble_stiffness`]）と、行ごとの並列版
//! （[`assemble_stiffness_parallel`]）がある。**どちらもビット単位で同じ行列**を作る。
//!
//! # なぜ「行ごと」に並列化するのか
//!
//! 要素ループを並列化して `atomicAdd` で足し込むと、浮動小数点の加算順序が
//! 実行ごとに変わり再現性が壊れる（CLAUDE.md 設計原則 1 / SPEC §4.2）。
//! そこで**行（節点）ごとにスレッドを割り当て**、その行に触る要素を
//! **通し番号の昇順**にたどって足す。逐次の要素ループでも行 i への加算は
//! 要素の昇順に来るので、**両者はビット単位で一致する**。
//!
//! # 代償
//!
//! 1 つの要素はその節点数（4〜10）ぶん重複して計算される（四面体は 1 行ずつ作るので、
//! 重複するのは要素剛性の 1 行ぶん）。要素剛性の再計算は
//! キャッシュに載る小さな計算なので、20 コアなら差し引きで十分速くなる。
//! 逆に要素剛性を全部保存しておく方式は、Tet4 で CSR の 2.5 倍のメモリを食う
//! （SPEC §4.2 の見積り）ので採らない。

use crate::assemble::adjacency::NodeElements;
use crate::assemble::csr::CsrMatrix;
use crate::element::shape::{self, MAX_ELEMENT_NODES};
use crate::element::{ElementKind, Hex8, Penta6, tet4, tet10};
use crate::error::{FacetSetFemError, Result};
use crate::material::{Conductivity, conductivity_of};
use crate::mesh::{ElementRef, Mesh, PropId};
use crate::parallel::split_by_sizes;
use rayon::prelude::*;
use std::collections::BTreeMap;

/// 並列アセンブリで 1 タスクが担当する行数。
const ROWS_PER_TASK: usize = 1024;

/// 要素剛性行列の置き場（要素の節点数ぶんの左上だけを使う）。
type LocalMatrix = [[f64; MAX_ELEMENT_NODES]; MAX_ELEMENT_NODES];

/// 剛性行列 K を組み立てる。
///
/// # 加算順序
///
/// 要素は [`Mesh::iter_solids`] の通し番号順にたどり、各要素内では `(i, j)` を
/// 行優先でたどる。CSR の格納位置は構築時に固定されているので、この順序を守れば
/// CPU 逐次でも行ごとの並列でも GPU でもビット単位で同じ行列になる
/// （CLAUDE.md 設計原則 1 / SPEC §4.2）。
pub fn assemble_stiffness(
    mesh: &Mesh,
    conductivity: &BTreeMap<PropId, Conductivity>,
    matrix: &mut CsrMatrix,
) -> Result<()> {
    matrix.values_mut().fill(0.0);
    let mut local = [[0.0f64; MAX_ELEMENT_NODES]; MAX_ELEMENT_NODES];

    for e in mesh.iter_solids() {
        let sigma = conductivity_of(conductivity, &e)?;
        element_stiffness(mesh, &e, sigma, &mut local)?;
        scatter(matrix, e.conn, &local)?;
    }
    Ok(())
}

/// 剛性行列を並列に組み立てる。
///
/// [`assemble_stiffness`] と**ビット単位で同じ行列**になる（モジュール冒頭の説明を参照）。
pub fn assemble_stiffness_parallel(
    mesh: &Mesh,
    conductivity: &BTreeMap<PropId, Conductivity>,
    adjacency: &NodeElements,
    matrix: &mut CsrMatrix,
) -> Result<()> {
    let n = matrix.n_rows();
    if adjacency.len() != n {
        return Err(FacetSetFemError::internal(crate::tr!(
            "The node-to-element table does not match the mesh",
            "節点 → 要素の表がメッシュと合っていません"
        )));
    }
    let (row_ptr, col_idx, values) = matrix.parts_mut();

    // 行ブロックごとに可変スライスへ切り分ける（互いに重ならないので並列に書ける）
    let rows_of = |task: usize| {
        let start = task * ROWS_PER_TASK;
        start..(start + ROWS_PER_TASK).min(n)
    };
    let sizes = (0..n.div_ceil(ROWS_PER_TASK)).map(|task| {
        let rows = rows_of(task);
        row_ptr[rows.end] - row_ptr[rows.start]
    });
    split_by_sizes(values, sizes)
        .into_par_iter()
        .enumerate()
        .try_for_each(|(task, slice)| -> Result<()> {
            let rows = rows_of(task);
            let base = row_ptr[rows.start];
            let mut local = [[0.0f64; MAX_ELEMENT_NODES]; MAX_ELEMENT_NODES];
            // 直前に引いた PID と σ。隣り合う要素はたいてい同じ領域なので、表を引き直さない
            let mut last: Option<(PropId, &Conductivity)> = None;
            for i in rows {
                let columns = &col_idx[row_ptr[i]..row_ptr[i + 1]];
                let out = &mut slice[row_ptr[i] - base..row_ptr[i + 1] - base];
                out.fill(0.0);

                for &element in adjacency.of(i) {
                    let e = mesh.solid(element as usize);
                    let sigma = match last {
                        Some((pid, sigma)) if pid == e.pid => sigma,
                        _ => {
                            let sigma = conductivity_of(conductivity, &e)?;
                            last = Some((e.pid, sigma));
                            sigma
                        }
                    };
                    let row = e
                        .conn
                        .iter()
                        .position(|&node| node as usize == i)
                        .expect("隣接表に載っている以上、この要素は節点 i を含む");
                    let ke = element_row(mesh, &e, sigma, row, &mut local)?;
                    for (&column, &value) in e.conn.iter().zip(&ke) {
                        let k = columns
                            .binary_search(&column)
                            .map_err(|_| missing_entry(i, column))?;
                        out[k] += value;
                    }
                }
            }
            Ok(())
        })
}

/// 要素剛性の `row` 行目だけ（並列アセンブリ用。SPEC §2.3）。後ろの余りは 0 とは限らない。
///
/// 並列アセンブリは行ごとに要素をたどるので、要素 1 つにつき要るのはその行だけ。四面体
/// （1 次・2 次）はその行だけを作る。全体を作ってから 1 行を取り出すと、同じ要素の剛性を
/// 節点の数だけ作り直すことになる（Tet10 なら 10×10 を 10 回）。値は [`element_stiffness`] で
/// 全体を作ったときの同じ行とビット単位で同じ（同じ式を同じ順で計算する。`element::tet4` と
/// `element::tet10` のテストで確かめている）。`local` は全体を作る要素種のための作業領域。
fn element_row(
    mesh: &Mesh,
    e: &ElementRef<'_>,
    sigma: &Conductivity,
    row: usize,
    local: &mut LocalMatrix,
) -> Result<[f64; MAX_ELEMENT_NODES]> {
    match e.kind {
        ElementKind::Tet4 => {
            let shape = tet4_shape_of(mesh, e)?;
            let mut out = [0.0f64; MAX_ELEMENT_NODES];
            out[..4].copy_from_slice(&tet4::tet4_stiffness_row(&shape, sigma, row));
            Ok(out)
        }
        ElementKind::Tet10 => {
            let mut points = [[0.0f64; 3]; 10];
            mesh.gather_coords(e.conn, &mut points);
            tet10::stiffness_row(&points, sigma, row).map_err(|e2| with_element(e2, e))
        }
        _ => {
            element_stiffness(mesh, e, sigma, local)?;
            Ok(local[row])
        }
    }
}

/// Tet4 の形（∇N と体積）。体積がゼロ以下ならエラー。
fn tet4_shape_of(mesh: &Mesh, e: &ElementRef<'_>) -> Result<tet4::Tet4Shape> {
    let shape = tet4::tet4_shape(&mesh.tet4_coords(e.conn));
    if shape.volume <= 0.0 {
        return Err(FacetSetFemError::model(crate::tr!(
            "An element has zero volume",
            "体積がゼロの要素があります"
        ))
        .with_card("CTETRA")
        .with_entity(crate::tr!("element EID={}", "要素 EID={}", e.id))
        .with_hint(crate::tr!(
            "This is a degenerate tetrahedron. Fix it in the mesh generator",
            "退化した四面体です。メッシュ生成側で修正してください"
        )));
    }
    Ok(shape)
}

/// 1 要素分の剛性行列を `local` に書く。
///
/// 要素種ごとに違うのは形状関数と積分則だけなので、Hex8 / Penta6 は共通の
/// アイソパラメトリック経路（[`shape::stiffness`]）に流す。Tet4 は ∇N が
/// 要素内で一定で解析的に書けるため、専用の速い経路を使う（結果は一致することを
/// `element::tet4` のテストで確認している）。
fn element_stiffness(
    mesh: &Mesh,
    e: &ElementRef<'_>,
    sigma: &Conductivity,
    local: &mut LocalMatrix,
) -> Result<()> {
    let mut points = [[0.0f64; 3]; MAX_ELEMENT_NODES];
    let n = e.conn.len();
    mesh.gather_coords(e.conn, &mut points[..n]);

    match e.kind {
        ElementKind::Tet4 => {
            // SPEC §2.3 Tet4 要素剛性
            let shape = tet4_shape_of(mesh, e)?;
            let ke = tet4::tet4_stiffness(&shape, sigma);
            for row in local.iter_mut() {
                row.fill(0.0);
            }
            for i in 0..4 {
                local[i][..4].copy_from_slice(&ke[i]);
            }
        }
        // SPEC §2.3 Hex8 / Penta6 アイソパラメトリック要素剛性
        ElementKind::Hex8 => {
            shape::stiffness::<Hex8>(&points[..n], sigma, local)
                .map_err(|e2| with_element(e2, e))?;
        }
        ElementKind::Penta6 => {
            shape::stiffness::<Penta6>(&points[..n], sigma, local)
                .map_err(|e2| with_element(e2, e))?;
        }
        // SPEC §2.3 Tet10（4 点則。節点順序の反転は |det J| で扱う）
        ElementKind::Tet10 => {
            tet10::stiffness(&points[..n], sigma, local).map_err(|e2| with_element(e2, e))?;
        }
        other => {
            return Err(FacetSetFemError::unsupported(crate::tr!(
                "{} cannot be used in the analysis",
                "{} は解析に使えません",
                other.card_name()
            ))
            .with_entity(crate::tr!("element EID={}", "要素 EID={}", e.id))
            .with_hint(crate::tr!(
                "Supported solid elements are CTETRA / CHEXA / CPENTA",
                "ソリッド要素は CTETRA / CHEXA / CPENTA に対応しています"
            )));
        }
    }
    Ok(())
}

/// エラーに要素の情報を足す。
fn with_element(error: FacetSetFemError, e: &ElementRef<'_>) -> FacetSetFemError {
    error.with_card(e.kind.card_name()).with_entity(crate::tr!(
        "element EID={}",
        "要素 EID={}",
        e.id
    ))
}

/// 要素行列を CSR に足し込む。
fn scatter(matrix: &mut CsrMatrix, conn: &[u32], ke: &LocalMatrix) -> Result<()> {
    for (i, &row) in conn.iter().enumerate() {
        for (j, &col) in conn.iter().enumerate() {
            let Some(k) = matrix.position(row as usize, col) else {
                return Err(missing_entry(row as usize, col));
            };
            matrix.values_mut()[k] += ke[i][j];
        }
    }
    Ok(())
}

/// 非ゼロ構造に無い成分へ足そうとした（内部の不整合）。
fn missing_entry(row: usize, col: u32) -> FacetSetFemError {
    FacetSetFemError::internal(crate::tr!(
        "The CSR structure has no entry ({row}, {col})",
        "CSR 構造に成分 ({row}, {col}) がありません"
    ))
    .with_hint(crate::tr!(
        "The sparsity pattern and the assembly disagree on the set of elements",
        "非ゼロ構造の構築とアセンブリで要素の集合が食い違っています"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assemble::adjacency::build_node_elements;
    use crate::assemble::sparsity::build_sparsity;
    use crate::io::nastran::read_nastran_from;
    use crate::units::LengthUnit;
    use std::path::Path;

    fn read(text: &str) -> Mesh {
        read_nastran_from(text.as_bytes(), Path::new("<test>"), LengthUnit::Meter)
            .unwrap()
            .0
    }

    fn sigma_map(pid: PropId, value: f64) -> BTreeMap<PropId, Conductivity> {
        let mut m = BTreeMap::new();
        m.insert(pid, Conductivity::isotropic(value).unwrap());
        m
    }

    /// nx × ny × nz の格子（間隔 1）を Kuhn 分割した直方体。
    fn box_mesh(nx: usize, ny: usize, nz: usize) -> Mesh {
        crate::testing::kuhn_box([nx, ny, nz], [nx as f64, ny as f64, nz as f64])
    }

    const TWO_TETS: &str = "GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,0.0,1.0,0.0
GRID,4,,0.0,0.0,1.0
GRID,5,,1.0,1.0,1.0
PSOLID,1,1
CTETRA,10,1,1,2,3,4
CTETRA,11,1,5,4,3,2
";

    #[test]
    fn stiffness_is_symmetric_and_has_the_constant_nullspace() {
        let mesh = read(TWO_TETS);
        let mut k = build_sparsity(&mesh).unwrap();
        assemble_stiffness(&mesh, &sigma_map(1, 0.35), &mut k).unwrap();
        assert!(k.is_symmetric(1e-18));

        // K·1 = 0（SPEC §2.2: 零空間は定数ベクトル）
        let ones = vec![1.0; k.n_rows()];
        let mut y = vec![0.0; k.n_rows()];
        k.spmv(&ones, &mut y);
        for v in &y {
            assert!(v.abs() < 1e-16, "K·1 = {y:?}");
        }
        // 対角は正
        assert!(k.diagonal().iter().all(|&d| d > 0.0));
    }

    #[test]
    fn assembly_is_bitwise_repeatable() {
        let mesh = read(TWO_TETS);
        let mut a = build_sparsity(&mesh).unwrap();
        let mut b = build_sparsity(&mesh).unwrap();
        assemble_stiffness(&mesh, &sigma_map(1, 0.35), &mut a).unwrap();
        assemble_stiffness(&mesh, &sigma_map(1, 0.35), &mut b).unwrap();
        assert_eq!(a.values(), b.values());
    }

    #[test]
    fn energy_is_positive_for_a_non_constant_field() {
        let mesh = read(TWO_TETS);
        let mut k = build_sparsity(&mesh).unwrap();
        assemble_stiffness(&mesh, &sigma_map(1, 1.0), &mut k).unwrap();
        let x: Vec<f64> = (0..k.n_rows()).map(|i| i as f64).collect();
        let mut y = vec![0.0; k.n_rows()];
        k.spmv(&x, &mut y);
        let energy: f64 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        assert!(energy > 0.0, "{energy}");
    }

    const UNIT_CUBE_HEX: &str = "GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,1.0,1.0,0.0
GRID,4,,0.0,1.0,0.0
GRID,5,,0.0,0.0,1.0
GRID,6,,1.0,0.0,1.0
GRID,7,,1.0,1.0,1.0
GRID,8,,0.0,1.0,1.0
PSOLID,1,1
CHEXA,10,1,1,2,3,4,5,6,+C
+C,7,8
";

    #[test]
    fn hex_elements_are_assembled() {
        let mesh = read(UNIT_CUBE_HEX);
        let mut k = build_sparsity(&mesh).unwrap();
        assemble_stiffness(&mesh, &sigma_map(1, 0.35), &mut k).unwrap();
        assert!(k.is_symmetric(1e-18));

        // K·1 = 0（SPEC §2.2）
        let ones = vec![1.0; k.n_rows()];
        let mut y = vec![0.0; k.n_rows()];
        k.spmv(&ones, &mut y);
        assert!(y.iter().all(|v| v.abs() < 1e-16), "K·1 = {y:?}");
        assert!(k.diagonal().iter().all(|&d| d > 0.0));
    }

    #[test]
    fn penta_elements_are_assembled() {
        let mesh = read(
            "GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,0.0,1.0,0.0
GRID,4,,0.0,0.0,1.0
GRID,5,,1.0,0.0,1.0
GRID,6,,0.0,1.0,1.0
PSOLID,1,1
CPENTA,10,1,1,2,3,4,5,6
",
        );
        let mut k = build_sparsity(&mesh).unwrap();
        assemble_stiffness(&mesh, &sigma_map(1, 0.35), &mut k).unwrap();
        assert!(k.is_symmetric(1e-18));
        let ones = vec![1.0; k.n_rows()];
        let mut y = vec![0.0; k.n_rows()];
        k.spmv(&ones, &mut y);
        assert!(y.iter().all(|v| v.abs() < 1e-16));
    }

    #[test]
    fn inverted_hex_never_reaches_assembly() {
        // 上面と底面を入れ替えた CHEXA。読み込み時点で弾かれるので、
        // アセンブリまで届かない（io::nastran の check_isoparametric_geometry）
        let e = read_nastran_from(
            UNIT_CUBE_HEX
                .replace("CHEXA,10,1,1,2,3,4,5,6", "CHEXA,42,1,5,6,7,8,1,2")
                .replace("+C,7,8", "+C,3,4")
                .as_bytes(),
            Path::new("<test>"),
            LengthUnit::Meter,
        )
        .unwrap_err();
        assert!(e.to_string().contains("ヤコビアン"), "{e}");
        assert!(e.to_string().contains("42"), "{e}");
        assert!(e.to_string().contains("CHEXA"), "{e}");
    }

    #[test]
    fn parallel_assembly_matches_serial_bitwise() {
        // CLAUDE.md 設計原則 1: 並列化しても行列が変わってはいけない
        let mesh = box_mesh(4, 3, 3);
        let sigma = sigma_map(1, 0.35);

        let mut serial = build_sparsity(&mesh).unwrap();
        assemble_stiffness(&mesh, &sigma, &mut serial).unwrap();

        let adjacency = build_node_elements(&mesh);
        let mut parallel = build_sparsity(&mesh).unwrap();
        assemble_stiffness_parallel(&mesh, &sigma, &adjacency, &mut parallel).unwrap();

        assert_eq!(serial.values(), parallel.values());
    }

    #[test]
    fn parallel_assembly_of_second_order_tetrahedra_matches_serial_bitwise() {
        // 2 次四面体は要素剛性の 1 行だけを作る経路を通る。領域を 2 つに分けて σ を変え、
        // 行の塊（ROWS_PER_TASK）をまたぐ大きさにする
        let linear =
            crate::testing::kuhn_box_with(
                [7, 5, 4],
                [1.0, 0.8, 0.6],
                |[i, ..]| {
                    if i < 3 { 1 } else { 2 }
                },
            );
        let mesh = crate::mesh::elevate(&linear).unwrap();
        assert!(mesh.nodes.len() > ROWS_PER_TASK);
        let mut sigma = sigma_map(1, 0.35);
        sigma.insert(2, Conductivity::isotropic(0.04).unwrap());

        let mut serial = build_sparsity(&mesh).unwrap();
        assemble_stiffness(&mesh, &sigma, &mut serial).unwrap();
        let adjacency = build_node_elements(&mesh);
        let mut parallel = build_sparsity(&mesh).unwrap();
        assemble_stiffness_parallel(&mesh, &sigma, &adjacency, &mut parallel).unwrap();
        let bits = |m: &CsrMatrix| m.values().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&serial), bits(&parallel));

        // 行和はゼロ（定数ベクトルが零空間。SPEC §2.2）で、対角は正
        let (row_ptr, col_idx, values) = (serial.row_ptr(), serial.col_idx(), serial.values());
        for i in 0..serial.n_rows() {
            let row = &values[row_ptr[i]..row_ptr[i + 1]];
            let diag = col_idx[row_ptr[i]..row_ptr[i + 1]]
                .iter()
                .position(|&c| c as usize == i)
                .map(|k| row[k])
                .unwrap();
            assert!(diag > 0.0, "行 {i}");
            let sum: f64 = row.iter().sum();
            assert!(sum.abs() < 1e-13 * diag, "行 {i} の和 {sum}");
        }
    }

    #[test]
    fn parallel_assembly_works_for_meshes_smaller_than_one_task() {
        let mesh = box_mesh(1, 1, 1);
        assert!(mesh.nodes.len() < ROWS_PER_TASK);
        let sigma = sigma_map(1, 1.0);

        let mut serial = build_sparsity(&mesh).unwrap();
        assemble_stiffness(&mesh, &sigma, &mut serial).unwrap();
        let adjacency = build_node_elements(&mesh);
        let mut parallel = build_sparsity(&mesh).unwrap();
        assemble_stiffness_parallel(&mesh, &sigma, &adjacency, &mut parallel).unwrap();
        assert_eq!(serial.values(), parallel.values());
    }

    #[test]
    fn missing_conductivity_is_reported() {
        let mesh = box_mesh(2, 2, 2);
        let adjacency = build_node_elements(&mesh);
        let mut matrix = build_sparsity(&mesh).unwrap();
        let e = assemble_stiffness_parallel(&mesh, &BTreeMap::new(), &adjacency, &mut matrix)
            .unwrap_err();
        assert!(e.to_string().contains("導電率が設定されていません"), "{e}");
    }
}
