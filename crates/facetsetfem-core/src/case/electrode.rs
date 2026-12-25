//! 電極の定義: 役割・モデル・面の指し方（SPEC §3.3 / §11.1）。

use crate::error::{FacetSetFemError, Result};
use crate::mesh::pick::{PatchFrame, RectShape, SurfacePicker};
use crate::mesh::{ElemId, PropId};

/// 電極の役割。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElectrodeRole {
    /// 陽極。電流が流入する
    Anode,
    /// 陰極。電流が流出する
    Cathode,
}

impl ElectrodeRole {
    /// 選択肢として示す名前。
    pub const CHOICES: [&'static str; 2] = ["anode", "cathode"];

    /// 文字列から解釈する。
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "anode" => Ok(ElectrodeRole::Anode),
            "cathode" => Ok(ElectrodeRole::Cathode),
            other => Err(FacetSetFemError::case(
                crate::tr!(
                    "Unknown electrode role: \"{other}\"",
                    "未知の電極の役割です: \"{other}\""
                ),
                crate::tr!(
                    "Specify one of {}",
                    "{} のいずれかを指定してください",
                    Self::CHOICES.join(" / ")
                ),
            )),
        }
    }

    /// 総電流に掛ける符号。流入を正とする。
    pub const fn sign(self) -> f64 {
        match self {
            ElectrodeRole::Anode => 1.0,
            ElectrodeRole::Cathode => -1.0,
        }
    }

    /// 表示用の名前。
    pub const fn label(self) -> &'static str {
        match self {
            ElectrodeRole::Anode => "anode",
            ElectrodeRole::Cathode => "cathode",
        }
    }
}

/// 電極のモデル（電流の配り方）。ケースファイルの `distribution`（SPEC §3.3）。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ElectrodeModel {
    /// 一様電流密度（面積按分。SPEC §2.4）。既定
    #[default]
    UniformCurrentDensity,
    /// 完全電極モデル（SPEC §2.5）。板は等電位で、皮膚との境目に接触インピーダンスがある
    Complete {
        /// 接触インピーダンス z [Ω·m²]（面積あたりの抵抗。正の有限値）
        contact_impedance: f64,
    },
}

impl ElectrodeModel {
    /// ケースファイルと GUI の選択肢（Python は `facetsetfem.distribution_choices()` で引く。SPEC §6.5）。
    pub const CHOICES: [&'static str; 2] = ["uniform_current_density", "complete_electrode"];

    /// ケースファイルの名前。
    pub const fn label(self) -> &'static str {
        match self {
            ElectrodeModel::UniformCurrentDensity => "uniform_current_density",
            ElectrodeModel::Complete { .. } => "complete_electrode",
        }
    }

    /// 接触インピーダンス [Ω·m²]。一様電流密度なら `None`。
    pub const fn contact_impedance(self) -> Option<f64> {
        match self {
            ElectrodeModel::UniformCurrentDensity => None,
            ElectrodeModel::Complete { contact_impedance } => Some(contact_impedance),
        }
    }

    /// 名前と接触インピーダンスから組み立てる。
    ///
    /// `complete_electrode` には接触インピーダンスが必須で、`uniform_current_density` に
    /// 渡すとエラーにする（書いた値が黙って使われないのを避ける。SPEC §3.3）。
    /// 値そのものの範囲は [`Case::validate`](super::Case::validate) が確かめる。
    pub fn parse(name: &str, contact_impedance: Option<f64>) -> Result<Self> {
        match (name, contact_impedance) {
            ("uniform_current_density", None) => Ok(ElectrodeModel::UniformCurrentDensity),
            ("uniform_current_density", Some(_)) => Err(FacetSetFemError::case(
                crate::tr!(
                    "contact_impedance is given, but the current distribution is uniform_current_density",
                    "contact_impedance が指定されていますが、電流の配り方が uniform_current_density です"
                ),
                crate::tr!(
                    "The contact impedance is used only by complete_electrode (SPEC §2.5). \
                 Either set distribution: complete_electrode or remove contact_impedance",
                    "接触インピーダンスを使うのは complete_electrode だけです（SPEC §2.5）。\
                 distribution: complete_electrode にするか、contact_impedance を消してください"
                ),
            )),
            ("complete_electrode", Some(z)) => Ok(ElectrodeModel::Complete {
                contact_impedance: z,
            }),
            ("complete_electrode", None) => Err(FacetSetFemError::case(
                crate::tr!(
                    "complete_electrode needs a contact impedance, but none is given",
                    "complete_electrode には接触インピーダンスが必要ですが、指定されていません"
                ),
                crate::tr!(
                    "Give contact_impedance in Ω·m² (e.g. 0.01). Fitting it to the measured \
                 inter-electrode resistance is the most reliable way (SPEC §2.5)",
                    "contact_impedance を Ω·m² で指定してください（例: 0.01）。\
                 実測の電極間抵抗に合わせて決めるのが確実です（SPEC §2.5）"
                ),
            )),
            (other, _) => Err(FacetSetFemError::case(
                crate::tr!(
                    "Unknown current distribution: \"{other}\"",
                    "未知の電流の配り方です: \"{other}\""
                ),
                crate::tr!(
                    "Choose one of {}",
                    "{} のどれかを指定してください",
                    Self::CHOICES.join(" / ")
                ),
            )),
        }
    }
}

/// 体表面に置く電極パッチ 1 枚（SPEC §3.3 / §11.1）。
///
/// **シェル要素を持たないモデルのための指定方法。** 人体モデルはソリッド要素だけで
/// 配られるのが普通で、その場合シェル PID では電極を 1 つも置けない。外表面は
/// ソリッドの面から抽出できているので、そこから直接選ぶ。
///
/// GUI では 3D ビュー上のクリックが `center` を、パネルの入力が形（円の半径、または
/// 矩形の寸法と向き）を決める。**保存するのは面の一覧ではなく、この中心と形**。
/// 同じメッシュなら同じ面が選ばれ、ケースファイルを読んでも人が意味を追えるため
/// （面番号の羅列は追えない）。
#[derive(Debug, Clone, PartialEq)]
pub struct SurfacePatch {
    /// 中心 [m]。3D ビューでクリックした点
    pub center: [f64; 3],
    /// 形
    pub shape: PatchShape,
    /// この PID のソリッドが持つ面だけに限る（`None` なら制限しない）
    ///
    /// 首の切断面のように「外表面だが体表面ではない」面を避けるために使う。
    pub pid: Option<PropId>,
}

/// パッチの形（SPEC §11.1）。
#[derive(Debug, Clone, PartialEq)]
pub enum PatchShape {
    /// 円。中心から 3 次元の距離 `radius` [m] までの面を、体表面伝いに広げて選ぶ
    Circle {
        /// 半径 [m]
        radius: f64,
    },
    /// 矩形（角丸可）。面の重心を接平面に投影して選ぶ
    Rect(RectShape),
}

impl SurfacePatch {
    /// 円のパッチ。
    pub fn circle(center: [f64; 3], radius: f64, pid: Option<PropId>) -> Self {
        Self {
            center,
            shape: PatchShape::Circle { radius },
            pid,
        }
    }

    /// 矩形のパッチ。
    pub fn rect(center: [f64; 3], rect: RectShape, pid: Option<PropId>) -> Self {
        Self {
            center,
            shape: PatchShape::Rect(rect),
            pid,
        }
    }

    /// 指定どおりの面積 [m²]。
    ///
    /// 実際に選ばれる面は面 1 枚単位なので、この値とは縁のぶんだけずれる。GUI はこの差を
    /// 見せて、メッシュが電極に対して粗すぎないかを判断させる（SPEC §11.1）。
    pub fn nominal_area(&self) -> f64 {
        match &self.shape {
            PatchShape::Circle { radius } => std::f64::consts::PI * radius * radius,
            PatchShape::Rect(rect) => rect.area(),
        }
    }

    /// エラーメッセージ用の形の説明（例: 「半径 0.025 m」「矩形 0.02 m × 0.02 m」）。
    pub fn describe_shape(&self) -> String {
        match &self.shape {
            PatchShape::Circle { radius } => crate::tr!("radius {radius} m", "半径 {radius} m"),
            PatchShape::Rect(r) => {
                let mut s = crate::tr!(
                    "rectangle {} m × {} m",
                    "矩形 {} m × {} m",
                    r.width,
                    r.height
                );
                if r.corner_radius > 0.0 {
                    s += &crate::tr!(", corner radius {} m", "・角の半径 {} m", r.corner_radius);
                }
                s += &crate::tr!(
                    ", turned {1}° from {0:?}",
                    "・向き {:?} から {}°",
                    r.axis,
                    r.angle
                );
                s
            }
        }
    }

    /// 体表面の面を選ぶ（面の通し番号の昇順）。電極面の解決と GUI のクリックが共に通る。
    pub fn select(&self, picker: &SurfacePicker) -> Result<Vec<u32>> {
        self.check()?;
        match &self.shape {
            PatchShape::Circle { radius } => Ok(picker.select(self.center, *radius, self.pid)),
            PatchShape::Rect(rect) => picker.select_rect(self.center, rect, self.pid),
        }
    }

    /// 接平面の座標系と輪郭（表示用）。クリック点の近くに面が無ければ `None`。
    pub fn outline(&self, picker: &SurfacePicker) -> Result<Option<(PatchFrame, Vec<[f64; 3]>)>> {
        self.check()?;
        Ok(match &self.shape {
            PatchShape::Circle { radius } => picker
                .circle_frame(self.center, *radius, self.pid)
                .map(|f| (f, f.circle_outline(*radius))),
            PatchShape::Rect(rect) => picker
                .rect_frame(self.center, rect, self.pid)?
                .map(|f| (f, f.rect_outline(rect))),
        })
    }

    /// 中心と形が使える値か確かめる。
    ///
    /// 電極面を解決するとき（[`resolve_faces`](super::resolve_faces)）と、GUI のクリックで面を選ぶとき
    /// （Python の `Mesh.pick_patch`）の両方がここを通る。
    ///
    /// **中心が NaN のまま通してはいけない。** ピックに失敗すると NaN が返ることがあり
    /// （実測: `vtkHardwarePicker`）、通すと距離の比較が全て false になって先頭の面が
    /// 選ばれ、見当違いの場所に電極ができる（SPEC §11.1）。
    pub fn check(&self) -> Result<()> {
        match &self.shape {
            PatchShape::Circle { radius } => {
                if !radius.is_finite() || *radius < 0.0 {
                    return Err(FacetSetFemError::case(
                        crate::tr!(
                            "Invalid patch radius: {radius} m",
                            "パッチの半径が不正です: {radius} m"
                        ),
                        crate::tr!(
                            "Give the radius as a finite value of 0 or more (in m)",
                            "半径は 0 以上の有限値で指定してください（単位は m）"
                        ),
                    ));
                }
            }
            PatchShape::Rect(rect) => rect.check()?,
        }
        if self.center.iter().any(|v| !v.is_finite()) {
            return Err(FacetSetFemError::case(
                crate::tr!(
                    "The patch center is not a number: {:?}",
                    "パッチの中心が数値になっていません: {:?}",
                    self.center
                ),
                crate::tr!(
                    "Picking in the 3D view may have failed. Click on the body surface again \
                 (in a case file, give a point on the body surface in m)",
                    "3D ビューのピックに失敗した可能性があります。体表面の上をもう一度クリック\
                 してください（ケースファイルでは、体表面上の点を m で書いてください）"
                ),
            ));
        }
        Ok(())
    }
}

/// 体表面の面 1 枚の指し方（SPEC §11.1）。
///
/// **内部の通し番号ではなく Nastran の識別子で持つ。** ソリッド要素の EID と、
/// その要素内での面番号（0 始まり）なら、読み込み順や内部の索引づけが変わっても
/// 壊れず、ケースファイルを人が読んでも意味を追える。
///
/// ケースファイル（YAML）とエラーメッセージでは**面番号を 1 始まり**で表す
/// （「CTETRA EID=123 の第 2 面」）。0 始まりなのはこの構造体の中だけ。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct FaceRef {
    /// ソリッド要素の EID
    pub element_id: ElemId,
    /// 要素内での面番号（0 始まり）
    pub local_face: u8,
}

impl FaceRef {
    /// 0 始まりの面番号から作る。
    pub fn new(element_id: ElemId, local_face: u8) -> Self {
        Self {
            element_id,
            local_face,
        }
    }
}

/// 電極 1 個。
///
/// 面は「シェル PID の集合」「個別のシェル要素 ID」「体表面のパッチ」の**組み合わせ**で
/// 指定し、さらに**手で足した面・外した面**で調整する（SPEC §3.3 / §11.1）。
///
/// 手編集を面の一覧そのものではなく**差分**で持つのは、パッチの「中心と半径」という
/// 読める指定を残したまま縁だけ直せるようにするため。実測で、半径 25 mm の電極は
/// 923 面あり、解決後の一覧を書き出すと 1 電極で 6〜12 KB になる。
#[derive(Debug, Clone)]
pub struct Electrode {
    /// 表示名
    pub name: String,
    /// 陽極 / 陰極
    pub role: ElectrodeRole,
    /// 総電流 [A]（正の値）
    pub current: f64,
    /// 電極面に含めるシェル PID
    pub shell_pids: Vec<PropId>,
    /// 個別に追加するシェル要素 ID
    pub element_ids: Vec<ElemId>,
    /// 体表面から直接選んだパッチ
    pub patches: Vec<SurfacePatch>,
    /// 手で足した体表面の面
    pub added_faces: Vec<FaceRef>,
    /// 手で外した体表面の面。パッチや `added_faces` より優先する
    pub removed_faces: Vec<FaceRef>,
    /// 電流の配り方（SPEC §2.4 / §2.5）
    pub model: ElectrodeModel,
}

impl Electrode {
    /// 陽極を作る。
    pub fn anode(name: impl Into<String>, current: f64) -> Self {
        Self::new(name, ElectrodeRole::Anode, current)
    }

    /// 陰極を作る。
    pub fn cathode(name: impl Into<String>, current: f64) -> Self {
        Self::new(name, ElectrodeRole::Cathode, current)
    }

    fn new(name: impl Into<String>, role: ElectrodeRole, current: f64) -> Self {
        Self {
            name: name.into(),
            role,
            current,
            shell_pids: Vec::new(),
            element_ids: Vec::new(),
            patches: Vec::new(),
            added_faces: Vec::new(),
            removed_faces: Vec::new(),
            model: ElectrodeModel::default(),
        }
    }

    /// シェル PID を面として追加する。
    pub fn with_shell_pids(mut self, pids: impl IntoIterator<Item = PropId>) -> Self {
        self.shell_pids.extend(pids);
        self
    }

    /// シェル要素 ID を面として追加する。
    pub fn with_element_ids(mut self, ids: impl IntoIterator<Item = ElemId>) -> Self {
        self.element_ids.extend(ids);
        self
    }

    /// 体表面のパッチを面として追加する（SPEC §11.1）。
    pub fn with_patches(mut self, patches: impl IntoIterator<Item = SurfacePatch>) -> Self {
        self.patches.extend(patches);
        self
    }

    /// 手で足した面。
    pub fn with_added_faces(mut self, faces: impl IntoIterator<Item = FaceRef>) -> Self {
        self.added_faces.extend(faces);
        self
    }

    /// 手で外した面。
    pub fn with_removed_faces(mut self, faces: impl IntoIterator<Item = FaceRef>) -> Self {
        self.removed_faces.extend(faces);
        self
    }

    /// 完全電極モデルにする（SPEC §2.5）。`contact_impedance` は Ω·m²。
    pub fn with_contact_impedance(mut self, contact_impedance: f64) -> Self {
        self.model = ElectrodeModel::Complete { contact_impedance };
        self
    }

    /// 流入電流（陰極は負）。
    pub fn signed_current(&self) -> f64 {
        self.role.sign() * self.current
    }
}
