//! 解析ケースの定義と、実行前の整合性チェック（SPEC §3.3 / §6.2）。
//!
//! Nastran ファイルは形状と領域分けだけを担い、解析条件はこちらが持つ。
//! Nastran ファイルは書き換えない。
//!
//! YAML の読み書きは Python 側（PyYAML）で行い、ここはプログラム的に組み立てる形にする。
//! `facetsetfem-core` に YAML パーサを入れると依存が増えるうえ、行番号つきの親切なエラー
//! （CLAUDE.md 設計原則 6）を Rust と Python の二重に作ることになるため。

mod check;
mod electrode;
mod faces;
mod options;

pub use crate::mesh::pick::RectShape;
pub use electrode::{Electrode, ElectrodeModel, ElectrodeRole, FaceRef, PatchShape, SurfacePatch};
pub use faces::{ElectrodeFace, FaceLookup, SurfaceIndex, resolve_faces};
pub use options::{Backend, Preconditioner, ReferencePotential, SolverOptions};

use crate::error::Result;
use crate::material::Conductivity;
use crate::mesh::PropId;
use std::collections::BTreeMap;

/// エラー一覧に並べる最大件数。
const SAMPLE_LIMIT: usize = 20;

/// 電流保存を満たしているとみなす相対しきい値（SPEC §2.2 (a)）。
///
/// ケースの検証（陽極と陰極の総電流の一致）と、保存則チェック（`1ᵀf / I`。
/// [`crate::post::check_conservation`]）の両方で使う。
pub const CURRENT_BALANCE_TOLERANCE: f64 = 1.0e-12;

/// 解析ケース。
#[derive(Debug, Clone, Default)]
pub struct Case {
    /// PID → 導電率。PSOLID の PID が領域の単位（SPEC §3.1）
    pub conductivity: BTreeMap<PropId, Conductivity>,
    /// PID → 領域名。計算には使わないが、領域統計（SPEC §5.2）や GUI の表示に出す
    pub region_names: BTreeMap<PropId, String>,
    /// 電極
    pub electrodes: Vec<Electrode>,
    /// ソルバ設定
    pub solver: SolverOptions,
    /// 結果表示の基準電位
    pub reference: ReferencePotential,
}

impl Case {
    /// 空のケース。
    pub fn new() -> Self {
        Self::default()
    }

    /// PID に導電率を割り当てる。
    pub fn set_conductivity(&mut self, pid: PropId, sigma: f64) -> Result<()> {
        self.conductivity
            .insert(pid, Conductivity::isotropic(sigma)?);
        Ok(())
    }

    /// PID に領域名を付ける（表示と統計出力のためだけに使う）。
    pub fn set_region_name(&mut self, pid: PropId, name: impl Into<String>) {
        self.region_names.insert(pid, name.into());
    }

    /// 電極を追加する。
    pub fn add_electrode(&mut self, electrode: Electrode) {
        self.electrodes.push(electrode);
    }

    /// 完全電極モデルの電極が 1 つでもあるか（あれば行列が正則になる。SPEC §2.5）。
    pub fn has_complete_electrodes(&self) -> bool {
        self.electrodes
            .iter()
            .any(|e| matches!(e.model, ElectrodeModel::Complete { .. }))
    }

    /// 陽極の総電流 [A]。
    pub fn total_anode_current(&self) -> f64 {
        self.sum_current(ElectrodeRole::Anode)
    }

    /// 陰極の総電流 [A]。
    pub fn total_cathode_current(&self) -> f64 {
        self.sum_current(ElectrodeRole::Cathode)
    }

    fn sum_current(&self, role: ElectrodeRole) -> f64 {
        self.electrodes
            .iter()
            .filter(|e| e.role == role)
            .map(|e| e.current)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::nastran::read_nastran_from;
    use crate::mesh::{Mesh, Surface, extract_surface};
    use crate::units::LengthUnit;
    use std::path::Path;

    /// 四面体 1 個 + 面 (1,2,3) にシェル + 面 (1,2,4) にシェル
    const DECK: &str = "GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,0.0,1.0,0.0
GRID,4,,0.0,0.0,1.0
PSOLID,1,1
PSHELL,101,1,0.1
PSHELL,201,1,0.1
CTETRA,10,1,1,2,3,4
CTRIA3,100,101,1,3,2
CTRIA3,200,201,1,2,4
";

    fn setup() -> (Mesh, Surface) {
        let (mesh, _) =
            read_nastran_from(DECK.as_bytes(), Path::new("<test>"), LengthUnit::Meter).unwrap();
        let surface = extract_surface(&mesh).unwrap();
        (mesh, surface)
    }

    fn valid_case() -> Case {
        let mut case = Case::new();
        case.set_conductivity(1, 0.35).unwrap();
        case.add_electrode(Electrode::anode("E1", 2.0e-3).with_shell_pids([101]));
        case.add_electrode(Electrode::cathode("E2", 2.0e-3).with_shell_pids([201]));
        case
    }

    #[test]
    fn accepts_a_well_formed_case() {
        let (mesh, surface) = setup();
        let warnings = valid_case().validate(&mesh, &surface).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    #[test]
    fn rejects_missing_conductivity() {
        let (mesh, surface) = setup();
        let mut case = valid_case();
        case.conductivity.clear();
        let e = case.validate(&mesh, &surface).unwrap_err();
        assert!(e.to_string().contains("導電率が未設定"), "{e}");
        assert!(e.to_string().contains("PID=1"), "{e}");
    }

    #[test]
    fn lists_every_problem_at_once() {
        // GUI は不備を一覧にして一度に直させる。validate は 1 件目だけを返す
        let (mesh, surface) = setup();
        let mut case = valid_case();
        case.conductivity.clear();
        case.electrodes[0].current = 0.0;
        case.electrodes[1].shell_pids = vec![101];
        case.solver.tolerance = 5.0;
        let lookup = FaceLookup::new(&mesh, &surface);
        let (problems, _) = case.problems_with(&lookup);
        let text: Vec<String> = problems.iter().map(|p| p.to_string()).collect();
        assert_eq!(problems.len(), 4, "{text:#?}");
        assert!(text[0].contains("導電率が未設定"), "{text:#?}");
        assert!(
            text[1].contains("総電流が正の有限値ではありません"),
            "{text:#?}"
        );
        assert!(text[2].contains("両方に含まれています"), "{text:#?}");
        assert!(text[3].contains("収束判定しきい値が範囲外"), "{text:#?}");
        // 電流が不正なら、電流の不一致は重ねて出さない
        assert!(
            !text.iter().any(|t| t.contains("一致しません")),
            "{text:#?}"
        );
        // validate は同じ 1 件目を返す
        let first = case.validate(&mesh, &surface).unwrap_err().to_string();
        assert_eq!(first, text[0]);
    }

    #[test]
    fn rejects_unbalanced_current() {
        let (mesh, surface) = setup();
        let mut case = valid_case();
        case.electrodes[1].current = 1.0e-3;
        let e = case.validate(&mesh, &surface).unwrap_err();
        assert!(e.to_string().contains("一致しません"), "{e}");
        assert!(e.to_string().contains("SPEC §2.2"), "{e}");
    }

    #[test]
    fn rejects_missing_role() {
        let (mesh, surface) = setup();
        let mut case = valid_case();
        case.electrodes[1].role = ElectrodeRole::Anode;
        let e = case.validate(&mesh, &surface).unwrap_err();
        assert!(e.to_string().contains("cathode"), "{e}");
    }

    #[test]
    fn rejects_overlapping_electrodes() {
        let (mesh, surface) = setup();
        let mut case = valid_case();
        case.electrodes[1].shell_pids = vec![101];
        let e = case.validate(&mesh, &surface).unwrap_err();
        assert!(e.to_string().contains("両方に含まれています"), "{e}");
    }

    #[test]
    fn rejects_duplicate_electrode_names() {
        // 同名の陽極と陰極が同じ面を指すと、荷重が打ち消し合って
        // 「R = 0 Ω・警告なし」の結果が出ていた。名前の重複そのものを止める
        let (mesh, surface) = setup();
        let mut case = valid_case();
        case.electrodes[1].name = "E1".to_string();
        let e = case.validate(&mesh, &surface).unwrap_err();
        assert!(e.to_string().contains("同じ名前の電極"), "{e}");
        assert!(e.to_string().contains("E1"), "{e}");

        case.electrodes[1].shell_pids = vec![101];
        let e = case.validate(&mesh, &surface).unwrap_err();
        assert!(e.to_string().contains("同じ名前の電極"), "{e}");
    }

    #[test]
    fn rejects_blank_electrode_names() {
        let (mesh, surface) = setup();
        let mut case = valid_case();
        case.electrodes[0].name = "  ".to_string();
        let e = case.validate(&mesh, &surface).unwrap_err();
        assert!(e.to_string().contains("名前が空"), "{e}");
    }

    #[test]
    fn rejects_unknown_shell_pid() {
        let (mesh, surface) = setup();
        let mut case = valid_case();
        case.electrodes[0].shell_pids = vec![999];
        let e = case.validate(&mesh, &surface).unwrap_err();
        assert!(e.to_string().contains("PID=999"), "{e}");
    }

    #[test]
    fn rejects_interior_electrode_face() {
        // 面 (1,2,3) を共有する 2 個目の四面体を足すと、そのシェルは内部面になる
        let deck = DECK.replace(
            "CTRIA3,100,101,1,3,2",
            "GRID,5,,0.5,0.5,-1.0\nCTETRA,11,1,5,1,2,3\nCTRIA3,100,101,1,3,2",
        );
        let (mesh, _) =
            read_nastran_from(deck.as_bytes(), Path::new("<test>"), LengthUnit::Meter).unwrap();
        let surface = extract_surface(&mesh).unwrap();
        let e = valid_case().validate(&mesh, &surface).unwrap_err();
        assert!(e.to_string().contains("体表面"), "{e}");
        assert!(e.to_string().contains("SPEC §11.1"), "{e}");
    }

    #[test]
    fn resolves_faces_in_index_order() {
        let (mesh, surface) = setup();
        let lookup = FaceLookup::new(&mesh, &surface);
        let case = valid_case();
        let faces = resolve_faces(&lookup, &case.electrodes[0]).unwrap();
        assert_eq!(faces, vec![ElectrodeFace::Shell(0)]);
        let faces = resolve_faces(&lookup, &case.electrodes[1]).unwrap();
        assert_eq!(faces, vec![ElectrodeFace::Shell(1)]);
    }

    #[test]
    fn warns_about_conductivity_for_absent_pid() {
        let (mesh, surface) = setup();
        let mut case = valid_case();
        case.set_conductivity(42, 1.0).unwrap();
        let warnings = case.validate(&mesh, &surface).unwrap();
        assert!(
            warnings.iter().any(|w| w.contains("PID=42")),
            "{warnings:?}"
        );
    }

    #[test]
    fn every_listed_choice_parses_and_the_list_covers_every_value() {
        // GUI の選択肢とエラーの対処はこの一覧から作るので、読めない名前が
        // 載っていても、選べない値があってもいけない
        let backends: Vec<_> = Backend::CHOICES
            .iter()
            .map(|c| Backend::parse(c).unwrap())
            .collect();
        assert_eq!(backends[0], Backend::default());
        for b in [
            Backend::Auto,
            Backend::CpuSerial,
            Backend::CpuParallel,
            Backend::Cuda,
        ] {
            assert!(backends.contains(&b), "{b:?} が選択肢にない");
        }

        let preconditioners: Vec<_> = Preconditioner::CHOICES
            .iter()
            .map(|c| Preconditioner::parse(c).unwrap())
            .collect();
        assert_eq!(preconditioners[0], SolverOptions::default().preconditioner);
        for p in [
            Preconditioner::None,
            Preconditioner::Jacobi,
            Preconditioner::Amg,
        ] {
            assert!(preconditioners.contains(&p), "{p:?} が選択肢にない");
        }

        let e = Preconditioner::parse("ilu").unwrap_err().to_string();
        assert!(e.contains("jacobi / amg / none"), "{e}");
    }

    #[test]
    fn roles_and_reference_potentials_are_parsed_from_their_names() {
        for role in [ElectrodeRole::Anode, ElectrodeRole::Cathode] {
            assert!(ElectrodeRole::CHOICES.contains(&role.label()));
            assert_eq!(ElectrodeRole::parse(role.label()).unwrap(), role);
        }
        assert_eq!(ElectrodeRole::parse("Anode").unwrap(), ElectrodeRole::Anode);
        let e = ElectrodeRole::parse("ground").unwrap_err().to_string();
        assert!(e.contains("ground") && e.contains("anode / cathode"), "{e}");

        for (text, expected) in [
            ("zero_mean", ReferencePotential::ZeroMean),
            ("Cathode_Mean", ReferencePotential::CathodeMean),
            (" node: 42 ", ReferencePotential::Node(42)),
        ] {
            assert_eq!(ReferencePotential::parse(text).unwrap(), expected);
        }
        for bad in ["ground", "node:", "node:x"] {
            let e = ReferencePotential::parse(bad).unwrap_err().to_string();
            assert!(e.contains("zero_mean / cathode_mean / node:<ID>"), "{e}");
        }
    }
}
