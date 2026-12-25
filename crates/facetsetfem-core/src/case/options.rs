//! 解き方と表示の設定: 前処理・バックエンド・収束判定・基準電位（SPEC §3.3 / §4.3）。

use crate::error::{FacetSetFemError, Result};
use crate::mesh::NodeId;
use crate::solver::amg::AmgOptions;

/// 結果表示に使う電位の基準（SPEC §2.2 / §3.3）。
///
/// E, J は基準に依存しないので、ここを変えても物理量は変わらない。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReferencePotential {
    /// 全節点電位の平均をゼロにする（ソルバの射影と同じ代表元）
    #[default]
    ZeroMean,
    /// 陰極面の面積重み平均電位をゼロにする
    CathodeMean,
    /// 指定した節点の電位をゼロにする
    Node(NodeId),
}

impl ReferencePotential {
    /// 文字列から解釈する（`"zero_mean"` / `"cathode_mean"` / `"node:<節点 ID>"`）。
    pub fn parse(value: &str) -> Result<Self> {
        let hint = || {
            crate::tr!(
                "Specify one of zero_mean / cathode_mean / node:<ID>",
                "zero_mean / cathode_mean / node:<ID> のいずれかを指定してください"
            )
        };
        let value = value.trim().to_ascii_lowercase();
        if let Some(id) = value.strip_prefix("node:") {
            let id = id.trim();
            return id.parse().map(ReferencePotential::Node).map_err(|_| {
                FacetSetFemError::case(
                    crate::tr!(
                        "Cannot interpret as a node ID: \"{id}\"",
                        "節点 ID として解釈できません: \"{id}\""
                    ),
                    hint(),
                )
            });
        }
        match value.as_str() {
            "zero_mean" => Ok(ReferencePotential::ZeroMean),
            "cathode_mean" => Ok(ReferencePotential::CathodeMean),
            other => Err(FacetSetFemError::case(
                crate::tr!(
                    "Unknown reference potential: \"{other}\"",
                    "未知の基準電位です: \"{other}\""
                ),
                hint(),
            )),
        }
    }
}

/// 前処理（SPEC §4.3 / §4.5）。
///
/// **どれを選んでも収束後の答えは同じ**（同じ方程式を解いている）。変わるのは
/// 反復回数と 1 反復のコストだけ。ただしバックエンドの違いと違って、
/// 前処理を変えると反復の道筋が変わるので**ビット列は一致しない**——
/// 収束判定の範囲内で一致する。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Preconditioner {
    /// 前処理なし
    None,
    /// 対角スケーリング
    Jacobi,
    /// 代数マルチグリッド（平滑化凝集。SPEC §4.5）
    ///
    /// 反復回数がメッシュの細かさにほとんど依存しなくなる。1 反復は重くなるので、
    /// 小さい問題や導電率が一様な問題では Jacobi のほうが速い。
    Amg,
}

impl Preconditioner {
    /// 選択肢として示す名前（既定を先頭に）。GUI の一覧とエラーの対処に使う。
    ///
    /// 別名（`"diagonal"` など）は [`Self::parse`] が受け付けるが、ここには載せない。
    pub const CHOICES: [&'static str; 3] = ["jacobi", "amg", "none"];

    /// 表示・記録用の名前。
    pub const fn label(self) -> &'static str {
        match self {
            Preconditioner::None => "none",
            Preconditioner::Jacobi => "jacobi",
            Preconditioner::Amg => "amg",
        }
    }

    /// 文字列から解釈する。
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Preconditioner::None),
            "jacobi" | "diagonal" => Ok(Preconditioner::Jacobi),
            "amg" | "smoothed_aggregation" | "sa" => Ok(Preconditioner::Amg),
            other => Err(FacetSetFemError::case(
                crate::tr!(
                    "Unknown preconditioner: \"{other}\"",
                    "未知の前処理です: \"{other}\""
                ),
                crate::tr!(
                    "Specify one of {}",
                    "{} のいずれかを指定してください",
                    Self::CHOICES.join(" / ")
                ),
            )),
        }
    }
}

/// 計算バックエンド（SPEC §3.3 / §4.4）。
///
/// **どれを選んでも結果はビット単位で同じ**（CLAUDE.md 設計原則 1）。
/// 速度だけが変わる。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Backend {
    /// 規模を見て自動で選ぶ
    #[default]
    Auto,
    /// CPU 逐次
    CpuSerial,
    /// CPU 並列（rayon）
    CpuParallel,
    /// CUDA（`facetsetfem-cuda` クレート）
    ///
    /// `facetsetfem-core` は CUDA に依存しないので、この値を指定しただけでは GPU では動かない。
    /// 呼び出し側が [`crate::solve_with`] に `facetsetfem-cuda` のソルバを渡す必要がある
    /// （SPEC §7 の設計原則）。渡されなければ理由つきのエラーになる。
    Cuda,
}

impl Backend {
    /// 選択肢として示す名前（既定を先頭に）。GUI の一覧とエラーの対処に使う。
    ///
    /// 別名（`"gpu"` など）は [`Self::parse`] が受け付けるが、ここには載せない。
    /// CPU 逐次は打ちやすい `"cpu"` で示す（記録用の名前 [`Self::label`] は `"cpu_serial"`）。
    pub const CHOICES: [&'static str; 4] = ["auto", "cpu", "cpu_parallel", "cuda"];

    /// 表示・記録用の名前。
    pub const fn label(self) -> &'static str {
        match self {
            Backend::Auto => "auto",
            Backend::CpuSerial => "cpu_serial",
            Backend::CpuParallel => "cpu_parallel",
            Backend::Cuda => "cuda",
        }
    }

    /// 文字列から解釈する。
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Backend::Auto),
            "cpu" | "cpu_serial" | "serial" => Ok(Backend::CpuSerial),
            "cpu_parallel" | "parallel" => Ok(Backend::CpuParallel),
            "cuda" | "gpu" => Ok(Backend::Cuda),
            other => Err(FacetSetFemError::case(
                crate::tr!(
                    "Backend not available in this build: \"{other}\"",
                    "このビルドでは使えないバックエンドです: \"{other}\""
                ),
                crate::tr!(
                    "Specify one of {}",
                    "{} のいずれかを指定してください",
                    Self::CHOICES.join(" / ")
                ),
            )),
        }
    }

    /// 並列アセンブリと CPU 並列に切り替える節点数（実測の損益分岐点。SPEC §8 M4）。
    pub const PARALLEL_THRESHOLD: usize = 20_000;

    /// GPU に載せる価値が出る節点数（実測の損益分岐点。SPEC §8 M5）。
    ///
    /// これより小さいと、VRAM への転送とカーネル起動の往復が効いて、
    /// 20 コアの CPU 並列に負ける。実測では 15 万節点で CPU 並列が、
    /// 30 万節点で GPU が勝つので、その間に置いてある。
    pub const GPU_THRESHOLD: usize = 250_000;

    /// `Auto` を CPU のバックエンドに解決する。
    ///
    /// 小さい問題では並列化のオーバーヘッドの方が高くつくので、しきい値で切り替える。
    /// どちらでも結果は同じなので、この判断が答えを変えることはない。
    ///
    /// **`Auto` がここで `Cuda` を選ぶことはない。** `facetsetfem-core` は GPU があるか
    /// どうかを知らないため、GPU を使う判断は呼び出し側（`facetsetfem-py`）が行う。
    pub fn resolve(self, n_nodes: usize) -> Backend {
        match self {
            Backend::Auto => {
                if n_nodes >= Self::PARALLEL_THRESHOLD {
                    Backend::CpuParallel
                } else {
                    Backend::CpuSerial
                }
            }
            other => other,
        }
    }

    /// `Auto` のとき、この規模なら GPU を試す価値があるか。
    ///
    /// 判断材料を 1 箇所にまとめておくための小さな関数。実際に GPU が使えるかは
    /// `facetsetfem-cuda` に聞く。
    pub fn wants_gpu(self, n_nodes: usize) -> bool {
        match self {
            Backend::Cuda => true,
            Backend::Auto => n_nodes >= Self::GPU_THRESHOLD,
            _ => false,
        }
    }
}

/// ソルバ設定（SPEC §3.3 の `solver` 節）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolverOptions {
    /// 相対残差の収束判定しきい値
    pub tolerance: f64,
    /// 最大反復回数
    pub max_iterations: usize,
    /// 前処理
    pub preconditioner: Preconditioner,
    /// AMG の設定（`preconditioner: amg` のときだけ使う）
    pub amg: AmgOptions,
    /// 計算バックエンド
    pub backend: Backend,
}

impl Default for SolverOptions {
    fn default() -> Self {
        Self {
            tolerance: 1.0e-10,
            max_iterations: 50_000,
            preconditioner: Preconditioner::Jacobi,
            amg: AmgOptions::default(),
            backend: Backend::Auto,
        }
    }
}
