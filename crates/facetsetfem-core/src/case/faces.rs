//! 電極の指定から、体表面の面を引く（SPEC §2.4 / §11.1）。

use super::SAMPLE_LIMIT;
use super::electrode::{Electrode, FaceRef};
use crate::error::{FacetSetFemError, Result, format_sample_list};
use crate::mesh::pick::SurfacePicker;
use crate::mesh::topology::{FaceKey, FaceTrace, Surface, face_key};
use crate::mesh::{ElemId, Mesh, NodeIndex, PropId};
use std::collections::{BTreeMap, BTreeSet};

/// 電極に属する面（昇順・重複なし）を求める。
///
/// 通し番号順に並べることで、荷重ベクトルへの加算順序が入力の書き順に依存しなくなる
/// （CLAUDE.md 設計原則 1）。
///
/// 面の出どころは 4 つあり、この順で効く:
///
/// 1. シェル PID / シェル要素 ID
/// 2. 体表面のパッチ（中心・半径・PID）
/// 3. 手で足した面
/// 4. 手で外した面（**上の 3 つより優先する**）
pub fn resolve_faces(lookup: &FaceLookup, electrode: &Electrode) -> Result<Vec<ElectrodeFace>> {
    let mesh = lookup.mesh;
    let wanted_pids: BTreeSet<PropId> = electrode.shell_pids.iter().copied().collect();
    let wanted_ids: BTreeSet<ElemId> = electrode.element_ids.iter().copied().collect();

    let mut faces: Vec<ElectrodeFace> = Vec::new();
    let mut seen_pids: BTreeSet<PropId> = BTreeSet::new();
    let mut seen_ids: BTreeSet<ElemId> = BTreeSet::new();
    for s in mesh.iter_shells() {
        let by_pid = wanted_pids.contains(&s.pid);
        let by_id = wanted_ids.contains(&s.id);
        if by_pid {
            seen_pids.insert(s.pid);
        }
        if by_id {
            seen_ids.insert(s.id);
        }
        if by_pid || by_id {
            faces.push(ElectrodeFace::Shell(s.index as u32));
        }
    }

    // --- 体表面のパッチ（SPEC §11.1）---
    for (k, patch) in electrode.patches.iter().enumerate() {
        let selected = patch.select(lookup.picker()).map_err(|e| {
            e.with_entity(crate::tr!(
                "patch {1} of electrode {0}",
                "電極 {} のパッチ {}",
                electrode.name,
                k + 1
            ))
        })?;
        if selected.is_empty() {
            return Err(FacetSetFemError::case(
                crate::tr!(
                    "Patch {1} of electrode {0} did not select any face of the body surface \
                     (center {2:?} m, {3}{4})",
                    "電極 {} のパッチ {} が体表面の面を 1 枚も選べませんでした（中心 {:?} m, {}{}）",
                    electrode.name,
                    k + 1,
                    patch.center,
                    patch.describe_shape(),
                    match patch.pid {
                        Some(p) => format!(", PID={p}"),
                        None => String::new(),
                    }
                ),
                crate::tr!(
                    "If you filter by PID, check that the region is exposed on the body surface \
                 (see the region list in the load report and the outer surface in the 3D view)",
                    "PID で絞り込んでいる場合は、その領域が体表面に露出しているか確認してください\
                 （読み込みレポートの領域一覧と、3D ビューの外表面表示で分かります）"
                ),
            ));
        }
        faces.extend(selected.into_iter().map(ElectrodeFace::Surface));
    }

    // --- 手で足した面・外した面（SPEC §11.1）---
    for face in &electrode.added_faces {
        faces.push(ElectrodeFace::Surface(lookup.face_of(*face, electrode)?));
    }
    faces.sort_unstable();
    faces.dedup();
    if !electrode.removed_faces.is_empty() {
        let mut dropped: BTreeSet<u32> = BTreeSet::new();
        for face in &electrode.removed_faces {
            // 選ばれていない面を外そうとしても黙って通す。半径を変えれば
            // もともと選ばれなくなるので、そこで文句を言う筋合いはない
            dropped.insert(lookup.face_of(*face, electrode)?);
        }
        faces.retain(|f| !matches!(f, ElectrodeFace::Surface(i) if dropped.contains(i)));
    }

    // シェル要素と体表面の面が同じ 1 枚を指していたら、体表面側を落とす。
    // 残すと**同じ面を 2 回積分して面積が二重に数えられる**
    if faces.iter().any(|f| matches!(f, ElectrodeFace::Shell(_))) {
        let shells: BTreeSet<FaceKey> = faces
            .iter()
            .filter(|f| matches!(f, ElectrodeFace::Shell(_)))
            .map(|f| face_key(lookup.face_corners(*f)))
            .collect();
        faces.retain(|f| match f {
            ElectrodeFace::Shell(_) => true,
            ElectrodeFace::Surface(_) => !shells.contains(&face_key(lookup.face_corners(*f))),
        });
    }

    let unknown_pids: Vec<String> = wanted_pids
        .difference(&seen_pids)
        .map(|p| p.to_string())
        .collect();
    if !unknown_pids.is_empty() {
        return Err(FacetSetFemError::case(
            crate::tr!(
                "Shell PIDs referenced by electrode {} are not in the mesh: PID={}",
                "電極 {} が参照するシェル PID がメッシュにありません: PID={}",
                electrode.name,
                format_sample_list(&unknown_pids, SAMPLE_LIMIT)
            ),
            crate::tr!(
                "Choose again from the PSHELL list in the load report",
                "読み込みレポートの PSHELL 一覧から選び直してください"
            ),
        ));
    }
    let unknown_ids: Vec<String> = wanted_ids
        .difference(&seen_ids)
        .map(|i| i.to_string())
        .collect();
    if !unknown_ids.is_empty() {
        return Err(FacetSetFemError::case(
            crate::tr!(
                "Shell elements referenced by electrode {} are not in the mesh: EID={}",
                "電極 {} が参照するシェル要素がメッシュにありません: EID={}",
                electrode.name,
                format_sample_list(&unknown_ids, SAMPLE_LIMIT)
            ),
            crate::tr!(
                "Specify IDs of existing CTRIA3 / CQUAD4 / CTRIA6 elements",
                "CTRIA3 / CQUAD4 / CTRIA6 として存在する要素 ID を指定してください"
            ),
        ));
    }
    if faces.is_empty() {
        return Err(FacetSetFemError::case(
            crate::tr!(
                "No faces are assigned to electrode {}",
                "電極 {} に面が 1 枚も割り当てられていません",
                electrode.name
            ),
            crate::tr!(
                "Specify the electrode faces by shell PID, shell element ID, or a patch on the body \
             surface (click in the 3D view)",
                "シェル PID・シェル要素 ID・体表面のパッチ（3D ビューでクリック）の\
             いずれかで電極面を指定してください"
            ),
        ));
    }
    Ok(faces)
}

/// 電極を構成する面 1 枚。
///
/// シェル要素（CTRIA3 / CQUAD4 / CTRIA6）と、ソリッドの外表面から選んだ面の両方がありうる。
/// **後者はシェル要素を持たないモデルのための経路**で、荷重の作り方（面積按分。
/// SPEC §2.4）はどちらも同じ。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ElectrodeFace {
    /// シェル要素の通し番号（`Mesh::iter_shells` の `index`）
    Shell(u32),
    /// 外表面の面の通し番号（[`Surface::faces`] の索引）
    Surface(u32),
}

/// 外表面から電極面を引くための索引（パッチ選択と、面の識別子からの逆引き）。
///
/// **メッシュと外表面だけで決まる**ので、1 度作れば電極を何個置いても、何度解いても
/// 使い回せる。GUI や Python の `Mesh` は 1 つ持っておき、[`FaceLookup::with_index`] で
/// 貸す（以前は検証・solve・クリックのたびに作り直していた）。どちらも使われたときに
/// 初めて作るので、シェルだけのモデルでは何も余計に計算しない。
///
/// 作ったときと違うメッシュ・外表面と組み合わせてはいけない。
#[derive(Debug, Default)]
pub struct SurfaceIndex {
    picker: std::sync::OnceLock<SurfacePicker>,
    /// (ソリッドの EID, 局所面番号) → 外表面の面の通し番号。
    /// 手で足した / 外した面を引くときだけ作る
    by_element: std::sync::OnceLock<BTreeMap<(ElemId, u8), u32>>,
}

impl SurfaceIndex {
    /// 空の索引。中身は使われたときに作る。
    pub fn new() -> Self {
        Self::default()
    }

    /// パッチ選択の索引（初回だけ作る）。
    pub fn picker(&self, mesh: &Mesh, surface: &Surface) -> &SurfacePicker {
        self.picker
            .get_or_init(|| SurfacePicker::build(mesh, surface))
    }

    fn by_element(&self, mesh: &Mesh, surface: &Surface) -> &BTreeMap<(ElemId, u8), u32> {
        self.by_element.get_or_init(|| {
            surface
                .faces()
                .iter()
                .enumerate()
                .map(|(i, f)| ((mesh.solid(f.element as usize).id, f.local_face), i as u32))
                .collect()
        })
    }
}

/// [`FaceLookup`] が索引を自分で持つか、借りるか。
enum IndexSlot<'a> {
    Owned(SurfaceIndex),
    Shared(&'a SurfaceIndex),
}

/// 電極面を引くための下ごしらえ（メッシュ・外表面・[`SurfaceIndex`] の組）。
pub struct FaceLookup<'a> {
    mesh: &'a Mesh,
    surface: &'a Surface,
    index: IndexSlot<'a>,
}

impl<'a> FaceLookup<'a> {
    /// メッシュと、そこから抽出済みの外表面から作る。索引はこの `FaceLookup` が持つ。
    pub fn new(mesh: &'a Mesh, surface: &'a Surface) -> Self {
        Self {
            mesh,
            surface,
            index: IndexSlot::Owned(SurfaceIndex::new()),
        }
    }

    /// 作り置きの索引を借りて作る（同じメッシュで何度も解く・電極面を選び直す場合）。
    pub fn with_index(mesh: &'a Mesh, surface: &'a Surface, index: &'a SurfaceIndex) -> Self {
        Self {
            mesh,
            surface,
            index: IndexSlot::Shared(index),
        }
    }

    fn index(&self) -> &SurfaceIndex {
        match &self.index {
            IndexSlot::Owned(index) => index,
            IndexSlot::Shared(index) => index,
        }
    }

    /// 手で指した面（EID と面番号）を外表面の通し番号に直す。
    ///
    /// 見つからなければ**どの電極のどの面か**が分かるエラーにする（設計原則 6）。
    /// 外表面に無い面を指しているということは、内部の面を指しているか、
    /// メッシュを差し替えて番号が変わったかのどちらか（SPEC §11.1）。
    pub fn face_of(&self, face: FaceRef, electrode: &Electrode) -> Result<u32> {
        self.index()
            .by_element(self.mesh, self.surface)
            .get(&(face.element_id, face.local_face))
            .copied()
            .ok_or_else(|| {
                FacetSetFemError::case(crate::tr!(
                        "A face referenced by electrode {} is not on the body surface: face {2} of EID={1}",
                        "電極 {} が指している面が体表面にありません: EID={} の第 {} 面",
                        electrode.name,
                        face.element_id,
                        face.local_face + 1
                    ), crate::tr!(
                    "Select it again in the 3D view. If the mesh was replaced, the manually added or \
                     removed faces may be out of date",
                    "3D ビューで選び直してください。メッシュを差し替えた場合は、\
                     手で足した面・外した面の指定が古くなっている可能性があります"
                ))
            })
    }

    /// メッシュ。
    pub fn mesh(&self) -> &'a Mesh {
        self.mesh
    }

    /// 外表面。
    pub fn surface(&self) -> &'a Surface {
        self.surface
    }

    /// パッチ選択の索引（初回だけ作る）。
    pub fn picker(&self) -> &SurfacePicker {
        self.index().picker(self.mesh, self.surface)
    }

    /// 面の頂点（体表面との照合・面の重なりの判定に使う）。
    ///
    /// 2 次の面（CTRIA6・Tet10 の面）でも頂点 3 つだけを返す。面は頂点で決まるので、
    /// CTRIA3 で指した面と Tet10 の体表面の面が同じ 1 枚として照合できる。
    pub fn face_corners(&self, face: ElectrodeFace) -> &'a [NodeIndex] {
        match face {
            ElectrodeFace::Shell(i) => {
                let s = self.mesh.shell(i as usize);
                &s.conn[..s.kind.corner_count()]
            }
            ElectrodeFace::Surface(i) => self.surface.faces()[i as usize].nodes(),
        }
    }

    /// 面積分に使う節点と面の種類（SPEC §2.4）。
    ///
    /// **2 次要素の面に載ったシェル要素は、ソリッドの面（辺の中点つきの Tria6）で積分する。**
    /// シェル要素は面を選ぶためだけに使う。1 次のメッシュから 2 次に上げたものでは
    /// 電極が CTRIA3 のまま残るが、それを頂点だけで積分すると、電流の総量は合うのに
    /// 配り方が 2 次の形状関数と食い違う（頂点に A/3 ずつ配り、中点に 0）。
    /// 1 次要素の面に載ったシェル要素は、これまでどおりシェル要素そのもので積分する。
    pub fn face_trace(&self, face: ElectrodeFace) -> FaceTrace {
        match face {
            ElectrodeFace::Shell(i) => {
                let s = self.mesh.shell(i as usize);
                let on_quadratic = self
                    .surface
                    .find(&s.conn[..s.kind.corner_count()])
                    .filter(|f| self.mesh.solid(f.element as usize).kind.is_quadratic());
                match on_quadratic {
                    Some(f) => f.trace(self.mesh),
                    None => FaceTrace::new(s.kind, s.conn),
                }
            }
            ElectrodeFace::Surface(i) => self.surface.faces()[i as usize].trace(self.mesh),
        }
    }

    /// エラー表示に使う面の呼び名（CLAUDE.md 設計原則 6）。
    pub fn label(&self, face: ElectrodeFace) -> String {
        match face {
            ElectrodeFace::Shell(i) => {
                let s = self.mesh.shell(i as usize);
                format!("{} EID={}", s.kind.card_name(), s.id)
            }
            ElectrodeFace::Surface(i) => {
                let f = &self.surface.faces()[i as usize];
                let solid = self.mesh.solid(f.element as usize);
                crate::tr!(
                    "body-surface face (face {2} of {0} EID={1})",
                    "体表面の面（{} EID={} の第 {} 面）",
                    solid.kind.card_name(),
                    solid.id,
                    f.local_face + 1
                )
            }
        }
    }
}
