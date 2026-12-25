//! Nastran バルクデータのパーサ（SPEC §3.1）。
//!
//! 1000 万節点を実用時間で読むため自前実装にしている（pyNastran 等は使わない）。
//!
//! - [`coord`] — CORD2R / CORD2C / CORD2S による座標変換
//! - [`field`] — 1 行のフィールド分解と Fortran 由来の数値表記の解釈
//! - [`reader`] — 物理行 → 論理カード（継続行・書式混在・セクションの吸収）
//! - [`parse`] — 論理カードの解釈（読み込みの入口）
//! - [`build`] — 読み取ったカード → [`crate::mesh::Mesh`]（ID の解決と参照の整合性）
//! - [`check`] — 要素の形の検査
//! - [`report`] — 読み込みの報告
//! - [`write`] — メッシュ（と電極の面）→ 自由形式のバルクデータ

mod build;
mod check;
pub mod coord;
pub mod field;
pub mod parse;
pub mod reader;
mod report;
pub mod write;

pub use coord::{CoordKind, CoordSystem, CoordSystems};
pub use parse::{read_nastran, read_nastran_from};
pub use reader::{BulkReader, Card};
pub use report::{CardCount, ReadReport};
pub use write::{ShellSet, electrode_shell_sets, write_nastran};
