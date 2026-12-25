//! 実行前の整合性チェック（SPEC §6.2 の手順 4）。

use super::faces::{ElectrodeFace, FaceLookup, resolve_faces};
use super::{CURRENT_BALANCE_TOLERANCE, Case, ElectrodeModel, ElectrodeRole, SAMPLE_LIMIT};
use crate::error::{FacetSetFemError, Result, format_sample_list};
use crate::mesh::topology::{FaceKey, Surface, SurfaceFace, face_key};
use crate::mesh::{Mesh, NodeIndex};
use std::collections::{BTreeMap, BTreeSet};

impl Case {
    /// 実行前の整合性チェック（SPEC §6.2 の手順 4）。
    ///
    /// エラーは 1 件目で止めず、**同じ種類の不備はまとめて列挙する**。
    /// GUI でリスト表示して一度に直せるようにするため。
    /// 戻り値は「実行はできるが知らせるべきこと」の警告一覧。
    pub fn validate(&self, mesh: &Mesh, surface: &Surface) -> Result<Vec<String>> {
        self.validate_with(&FaceLookup::new(mesh, surface))
    }

    /// [`validate`](Self::validate) の、電極面の下ごしらえを渡す版。
    ///
    /// 解析（[`crate::analysis`]）は同じ `FaceLookup` で検証と荷重の組み立てをするので、
    /// パッチ選択の索引を 2 度作らずに済む。
    pub fn validate_with(&self, lookup: &FaceLookup) -> Result<Vec<String>> {
        let (mut problems, warnings) = self.problems_with(lookup);
        if problems.is_empty() {
            Ok(warnings)
        } else {
            Err(problems.remove(0))
        }
    }

    /// 実行前の整合性チェックの**不備を全部**集める（SPEC §6.2 の手順 4）。
    ///
    /// 戻り値は `(不備, 警告)`。[`validate_with`](Self::validate_with) は不備の 1 件目を
    /// エラーとして返すが、GUI はこれで全部を一覧にして一度に直せるようにする
    /// （以前は 1 件ずつしか出ず、直しては F5 を押すことを繰り返した）。
    /// 並びは `validate_with` が返してきた順（1 件目は以前と同じ不備になる）。
    /// ほかの不備から当然に従うもの（陰極が無いときの電流の不一致など）は重ねて出さない。
    pub fn problems_with(&self, lookup: &FaceLookup) -> (Vec<FacetSetFemError>, Vec<String>) {
        let (mut problems, warnings) = self.conductivity_problems(lookup.mesh());
        if self.electrodes.is_empty() {
            problems.push(FacetSetFemError::case(
                crate::tr!("No electrodes are defined", "電極が定義されていません"),
                crate::tr!(
                    "Define at least one anode and one cathode",
                    "陽極（anode）と陰極（cathode）を最低 1 つずつ定義してください"
                ),
            ));
        } else {
            let roles = self.role_problems();
            let currents = self.current_problems();
            // 役割が欠けている・電流が不正なときは、不一致はその結果なので重ねて出さない
            let balance = (roles.is_empty() && currents.is_empty())
                .then(|| self.balance_problem())
                .flatten();
            problems.extend(roles);
            problems.extend(self.name_problems());
            problems.extend(currents);
            problems.extend(self.contact_impedance_problems());
            problems.extend(balance);
            problems.extend(self.face_problems(lookup));
        }
        problems.extend(self.solver_problems());
        (problems, warnings)
    }

    /// 導電率が未設定の領域（不備）と、メッシュに無い PID への導電率（警告）。
    fn conductivity_problems(&self, mesh: &Mesh) -> (Vec<FacetSetFemError>, Vec<String>) {
        let mut problems = Vec::new();
        let mut warnings = Vec::new();
        let region_pids = mesh.solid_pids();
        let missing: Vec<String> = region_pids
            .iter()
            .filter(|pid| !self.conductivity.contains_key(pid))
            .map(|pid| pid.to_string())
            .collect();
        if !missing.is_empty() {
            problems.push(FacetSetFemError::case(
                crate::tr!(
                    "Some regions have no conductivity ({}): PID={}",
                    "導電率が未設定の領域があります（{} 件）: PID={}",
                    missing.len(),
                    format_sample_list(&missing, SAMPLE_LIMIT)
                ),
                crate::tr!(
                    "Assign a conductivity σ [S/m] to every PSOLID PID",
                    "全ての PSOLID の PID に σ [S/m] を割り当ててください"
                ),
            ));
        }
        for pid in self.conductivity.keys() {
            if !region_pids.contains(pid) {
                warnings.push(crate::tr!(
                    "A conductivity is set for PID={pid}, but there are no solid elements with that PID",
                    "PID={pid} に導電率が設定されていますが、その PID のソリッド要素はありません"
                ));
            }
        }
        (problems, warnings)
    }

    /// 陽極か陰極が 1 つも無い。
    fn role_problems(&self) -> Vec<FacetSetFemError> {
        let mut problems = Vec::new();
        for role in [ElectrodeRole::Anode, ElectrodeRole::Cathode] {
            if !self.electrodes.iter().any(|e| e.role == role) {
                problems.push(FacetSetFemError::case(
                    crate::tr!("No {} is defined", "{} が定義されていません", role.label()),
                    crate::tr!(
                        "Both a current inlet and a current outlet are required",
                        "電流の流入口と流出口の両方が必要です"
                    ),
                ));
            }
        }
        problems
    }

    /// 名前が空の電極・同じ名前の電極。
    ///
    /// 電極名は結果（平均電位・実行サマリ）とケースファイルで電極を指す鍵。
    /// 重複を許すと、同名の陽極と陰極が同じ面を指していても重なりとして
    /// 捕まらず、荷重が打ち消し合って「R = 0 Ω・警告なし」という結果が出てしまう。
    fn name_problems(&self) -> Vec<FacetSetFemError> {
        let mut problems = Vec::new();
        let mut seen_names: BTreeSet<&str> = BTreeSet::new();
        let mut duplicated: BTreeSet<&str> = BTreeSet::new();
        let mut blank_name = false;
        for e in &self.electrodes {
            if e.name.trim().is_empty() {
                blank_name = true;
            } else if !seen_names.insert(e.name.as_str()) {
                duplicated.insert(e.name.as_str());
            }
        }
        if blank_name {
            problems.push(FacetSetFemError::case(
                crate::tr!("An electrode has an empty name", "名前が空の電極があります"),
                crate::tr!(
                    "Give each electrode a name such as E1 or E2",
                    "電極には E1・E2 のような名前を付けてください"
                ),
            ));
        }
        if !duplicated.is_empty() {
            let names: Vec<String> = duplicated.iter().map(|n| n.to_string()).collect();
            problems.push(FacetSetFemError::case(crate::tr!(
                        "Several electrodes have the same name: {}",
                        "同じ名前の電極が複数あります: {}",
                        format_sample_list(&names, SAMPLE_LIMIT)
                    ), crate::tr!(
                    "Electrode names identify electrodes in the results and the case file, \
                     so give each electrode a different name",
                    "電極名は結果とケースファイルで電極を指す鍵なので、電極ごとに違う名前にしてください"
                )),
            );
        }
        problems
    }

    /// 総電流が正の有限値でない電極。
    fn current_problems(&self) -> Vec<FacetSetFemError> {
        let mut problems = Vec::new();
        for e in &self.electrodes {
            if !e.current.is_finite() || e.current <= 0.0 {
                problems.push(FacetSetFemError::case(
                    crate::tr!(
                        "The total current of electrode {} is not a positive finite value: {} A",
                        "電極 {} の総電流が正の有限値ではありません: {} A",
                        e.name,
                        e.current
                    ),
                    crate::tr!(
                        "Give the total current as a positive value and express its direction \
                         with role (anode / cathode)",
                        "総電流は正の値で指定し、向きは role（anode / cathode）で表してください"
                    ),
                ));
            }
        }

        problems
    }

    /// 接触インピーダンスが正の有限値でない電極（完全電極モデル。SPEC §2.5）。
    fn contact_impedance_problems(&self) -> Vec<FacetSetFemError> {
        let mut problems = Vec::new();
        for e in &self.electrodes {
            if let ElectrodeModel::Complete { contact_impedance } = e.model
                && !(contact_impedance.is_finite() && contact_impedance > 0.0)
            {
                problems.push(FacetSetFemError::case(crate::tr!(
                            "The contact impedance of electrode {} is not a positive finite value: {} Ω·m²",
                            "電極 {} の接触インピーダンスが正の有限値ではありません: {} Ω·m²",
                            e.name,
                            contact_impedance
                        ), crate::tr!(
                        "Give the contact impedance as a positive value in Ω·m² (SPEC §2.5). \
                         For an ideal equipotential electrode use a small positive value instead of 0",
                        "接触インピーダンスは Ω·m² の正の値で指定してください（SPEC §2.5）。\
                         理想的な等電位電極にしたいときは、0 ではなく小さな正の値にしてください"
                    )),
                );
            }
        }

        problems
    }

    /// 陽極と陰極の総電流が合わない（電流保存。SPEC §2.2 の適合条件）。
    fn balance_problem(&self) -> Option<FacetSetFemError> {
        let anode = self.total_anode_current();
        let cathode = self.total_cathode_current();
        let scale = anode.max(cathode);
        ((anode - cathode).abs() > CURRENT_BALANCE_TOLERANCE * scale).then(|| FacetSetFemError::case(crate::tr!(
                        "Total inflow and outflow currents do not match: anodes {anode} A / cathodes {cathode} A",
                        "総流入電流と総流出電流が一致しません: 陽極 {anode} A / 陰極 {cathode} A"
                    ), crate::tr!(
                    "This is an all-Neumann problem, so no solution exists unless Σ I_k = 0 \
                     (SPEC §2.2). Review the electrode currents",
                    "全 Neumann 境界の問題なので、Σ I_k = 0 でなければ解が存在しません（SPEC §2.2）。\
                     電極の電流値を見直してください"
                )),)
    }

    /// 電極の面の不備: 見つからない・体表面に無い・中点が合わない・ほかの電極と重なる。
    fn face_problems(&self, lookup: &FaceLookup) -> Vec<FacetSetFemError> {
        let mut problems = Vec::new();
        // 面の重なりは「体表面のどの面か」で見る。シェル要素とパッチが同じ面を
        // 指していても重複として捕まえられるようにするため。
        // 値は電極の通し番号（名前で比べると、名前の検査をすり抜けたときに見逃す）
        let mut used_faces: BTreeMap<FaceKey, usize> = BTreeMap::new();
        let mut overlapping: BTreeSet<(usize, usize)> = BTreeSet::new();
        for (index, e) in self.electrodes.iter().enumerate() {
            let faces = match resolve_faces(lookup, e) {
                Ok(faces) => faces,
                Err(err) => {
                    problems.push(err);
                    continue;
                }
            };
            let mut off_surface: Vec<String> = Vec::new();
            let mut mismatched: Vec<String> = Vec::new();
            for &face in &faces {
                let nodes = lookup.face_corners(face);
                match lookup.surface().find(nodes) {
                    // パッチは外表面から選ぶので、ここに来るのはシェル要素だけ
                    None => off_surface.push(lookup.label(face)),
                    Some(f) => {
                        if !mid_nodes_match(lookup, face, f) {
                            mismatched.push(lookup.label(face));
                        }
                    }
                }
                if let Some(other) = used_faces.insert(face_key(nodes), index)
                    && other != index
                    && overlapping.insert((other, index))
                {
                    // 同じ組の重なりは最初の 1 面だけ出す（全部出すと一覧が埋まる）
                    problems.push(FacetSetFemError::case(
                        crate::tr!(
                            "{} belongs to both electrode {} and electrode {}",
                            "{} が電極 {} と {} の両方に含まれています",
                            lookup.label(face),
                            self.electrodes[other].name,
                            e.name
                        ),
                        crate::tr!(
                            "A face cannot be assigned to two electrodes",
                            "1 つの面を 2 つの電極に割り当てることはできません"
                        ),
                    ));
                }
            }
            if !off_surface.is_empty() {
                // SPEC §11.1: 電極は必ず体表面にある
                problems.push(FacetSetFemError::case(crate::tr!(
                            "{1} face(s) of electrode {0} do not lie on the body surface (outer surface): {2}",
                            "電極 {} の面のうち {} 枚が体表面（外表面）に載っていません: {}",
                            e.name,
                            off_surface.len(),
                            format_sample_list(&off_surface, SAMPLE_LIMIT)
                        ), crate::tr!(
                        "In transcutaneous electrical stimulation, electrodes are always on the body \
                         surface (SPEC §11.1). Either an internal face is referenced, or the nodes of \
                         the shell elements do not coincide with the faces of the solids",
                        "経皮電気刺激では電極は必ず体表面にあります（SPEC §11.1）。\
                         内部面を指しているか、シェル要素の節点がソリッドの面と一致していません"
                    )),
                );
            }
            if !mismatched.is_empty() {
                problems.push(FacetSetFemError::case(crate::tr!(
                            "The mid-side nodes of {1} CTRIA6 face(s) of electrode {0} do not match \
                             the solid element below: {2}",
                            "電極 {} の CTRIA6 のうち {} 枚で、辺の中点の節点が下のソリッド要素と\
                             一致しません: {}",
                            e.name,
                            mismatched.len(),
                            format_sample_list(&mismatched, SAMPLE_LIMIT)
                        ), crate::tr!(
                        "A CTRIA6 can only be placed on a face of a 10-node CTETRA, and its mid-side \
                         nodes G4–G6 must be the same GRIDs as those of the solid. On a first-order \
                         mesh, use CTRIA3",
                        "CTRIA6 は 10 節点の CTETRA の面にだけ置けて、辺の中点 G4〜G6 は\
                         ソリッドと同じ GRID でなければなりません。1 次要素のメッシュでは CTRIA3 を使ってください"
                    )),
                );
            }
        }
        problems
    }

    /// 収束判定と最大反復回数の範囲。
    fn solver_problems(&self) -> Vec<FacetSetFemError> {
        let mut problems = Vec::new();
        if !(self.solver.tolerance > 0.0 && self.solver.tolerance < 1.0) {
            problems.push(FacetSetFemError::case(
                crate::tr!(
                    "The convergence tolerance is out of range: {}",
                    "収束判定しきい値が範囲外です: {}",
                    self.solver.tolerance
                ),
                crate::tr!(
                    "Give a relative residual with 0 < tolerance < 1 (default 1e-10)",
                    "0 < tolerance < 1 の相対残差で指定してください（既定 1e-10）"
                ),
            ));
        }
        if self.solver.max_iterations == 0 {
            problems.push(FacetSetFemError::case(
                crate::tr!(
                    "The maximum number of iterations is 0",
                    "最大反復回数が 0 です"
                ),
                crate::tr!(
                    "Specify 1 or more (default 50000)",
                    "1 以上を指定してください（既定 50000）"
                ),
            ));
        }
        problems
    }
}

/// シェル要素の辺の中点が、下のソリッド要素の面の中点と一致するか。
///
/// 1 次のシェル要素（CTRIA3 / CQUAD4）と体表面の面はいつも通す（頂点の照合で足りる。
/// 2 次要素の面に載った CTRIA3 は、ソリッドの面で積分する。[`FaceLookup::face_trace`]）。
/// CTRIA6 は、下が 2 次要素で、辺ごとの中点の節点がソリッドと同じときだけ通す。
fn mid_nodes_match(lookup: &FaceLookup, face: ElectrodeFace, below: &SurfaceFace) -> bool {
    let ElectrodeFace::Shell(i) = face else {
        return true;
    };
    let shell = lookup.mesh().shell(i as usize);
    if !shell.kind.is_quadratic() {
        return true;
    }
    let solid = below.trace(lookup.mesh());
    if !solid.kind().is_quadratic() {
        return false;
    }
    // 辺（両端の頂点の組）→ 中点。向きが逆でも同じ辺として比べる
    let edges = |nodes: &[NodeIndex]| {
        let mut out: Vec<([NodeIndex; 2], NodeIndex)> = (0..3)
            .map(|k| {
                let (a, b) = (nodes[k], nodes[(k + 1) % 3]);
                ([a.min(b), a.max(b)], nodes[3 + k])
            })
            .collect();
        out.sort_unstable();
        out
    };
    edges(shell.conn) == edges(solid.nodes())
}
