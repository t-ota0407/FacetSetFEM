//! 論理カードを 1 枚ずつ解釈して [`RawModel`] に溜める（SPEC §3.1）。
//!
//! 溜めたものを [`Mesh`] に組み立てるのは [`super::build`]。
//!
//! 方針は SPEC §3.1 の「厳しく、かつ親切に」。
//! 未対応カードは黙って捨てず、カード名・件数・最初の行番号を集計して報告する。

use super::build::RawModel;
use super::coord::{CoordDefinition, CoordKind};
use super::field::{parse_int, parse_real};
use super::reader::{BulkReader, Card};
use super::report::ReadReport;
use crate::element::{ElementKind, shape};
use crate::error::{ErrorKind, FacetSetFemError, Result};
use crate::mesh::{Mesh, Property};
use crate::provenance::HashingReader;
use crate::units::LengthUnit;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// 内容は理解できるが、電流場解析には使わないカード。件数だけ数える。
const IGNORED_CARDS: &[&str] = &[
    "MAT1", "MAT2", "MAT3", "MAT4", "MAT5", "MAT8", "MAT9", "PARAM", "ENDDATA",
];

/// 節点フィールドのエラーに出す名前（G1〜G10）。
///
/// 要素 1 個につき節点の数だけ引くので、`format!` で作ると 1000 万節点級のモデルで
/// 数億回の文字列確保になる。エラーにならない限り使わない名前なので、固定の表にしておく。
/// 英語と日本語の組で持ち、エラーを作るときに片方を選ぶ（[`FieldName`]）。
///
/// **最も節点の多い要素（Tet10 の 10）以上の長さが要る。** 足りないと `take(n)` が
/// 黙って途中で止まり、接続が 1 要素ずつずれる。
const NODE_FIELD_NAMES: [FieldName; shape::MAX_ELEMENT_NODES] = [
    ("node G1", "節点 G1"),
    ("node G2", "節点 G2"),
    ("node G3", "節点 G3"),
    ("node G4", "節点 G4"),
    ("node G5", "節点 G5"),
    ("node G6", "節点 G6"),
    ("node G7", "節点 G7"),
    ("node G8", "節点 G8"),
    ("node G9", "節点 G9"),
    ("node G10", "節点 G10"),
];

/// エラーに出すフィールド名（英語, 日本語）。読むたびに訳を選ばないよう、
/// エラーを作るときまで組のまま持つ（SPEC §6.6）。
type FieldName = (&'static str, &'static str);

const NODE_ID: FieldName = ("node ID", "節点 ID");
const ELEMENT_ID: FieldName = ("element ID", "要素 ID");
const PROPERTY_ID: FieldName = ("property ID (PID)", "プロパティ ID (PID)");
const COORD_ID: FieldName = ("coordinate system ID (CID)", "座標系 ID (CID)");

/// Nastran バルクデータファイルを読み込む。
///
/// `length_unit` はファイル中の座標値の単位。座標は読み込み時に SI（m）へ換算される
/// （CLAUDE.md 設計原則 7 / SPEC §3.2）。
pub fn read_nastran(path: impl AsRef<Path>, length_unit: LengthUnit) -> Result<(Mesh, ReadReport)> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| {
        FacetSetFemError::io(
            path,
            crate::tr!(
                "Cannot open the Nastran file",
                "Nastran ファイルを開けません"
            ),
            e,
        )
        .with_hint(crate::tr!(
            "Check that the path is correct and that you have read permission",
            "パスが正しいか、読み取り権限があるかを確認してください"
        ))
    })?;
    // 読んだバイト列をその場でハッシュに流す（SPEC §5.5）。実行サマリを書く時点で
    // ファイルを読み直すと、その間に書き換えられていても気づけない。
    // 1 MiB のバッファは大規模ファイルでシステムコール回数を抑えるため
    let mut reader = BufReader::with_capacity(1 << 20, HashingReader::new(file));
    let (mesh, mut report) = read_nastran_from(&mut reader, path, length_unit)?;
    // ENDDATA の後ろも含めたファイル全体のハッシュにする（sha256sum と同じ値になる）
    std::io::copy(&mut reader, &mut std::io::sink()).map_err(|e| {
        FacetSetFemError::io(
            path,
            crate::tr!(
                "Cannot read the rest of the file to compute its hash",
                "ハッシュを取るためにファイルの残りを読めません"
            ),
            e,
        )
    })?;
    report.sha256 = Some(reader.into_inner().finish());
    Ok((mesh, report))
}

/// 任意の [`BufRead`] から読み込む（テストや、メモリ上のバイト列を読むため）。
pub fn read_nastran_from<R: BufRead>(
    reader: R,
    name: impl AsRef<Path>,
    length_unit: LengthUnit,
) -> Result<(Mesh, ReadReport)> {
    let name = name.as_ref();
    let mut bulk = BulkReader::new(reader);
    let mut card = Card::new();
    let mut model = RawModel::new(length_unit);
    loop {
        match bulk.next_card(&mut card) {
            Ok(true) => model.add_card(&card).map_err(|e| e.or_file(name))?,
            Ok(false) => break,
            Err(e) => return Err(e.or_file(name)),
        }
    }
    model
        .finish(name, bulk.lines_read())
        .map_err(|e| e.or_file(name))
}

impl RawModel {
    fn add_card(&mut self, card: &Card) -> Result<()> {
        let name = card.name();
        match name {
            "GRID" => self.count_and(name, |s| s.grid(card)),
            "CTETRA" => self.count_and(name, |s| s.tetra(card)),
            "CPENTA" => self.count_and(name, |s| s.solid(card, ElementKind::Penta6, 15)),
            "CHEXA" => self.count_and(name, |s| s.solid(card, ElementKind::Hex8, 20)),
            "CTRIA3" => self.count_and(name, |s| s.shell(card, ElementKind::Tria3)),
            "CQUAD4" => self.count_and(name, |s| s.shell(card, ElementKind::Quad4)),
            "CTRIA6" => self.count_and(name, |s| s.tria6(card)),
            "PSOLID" => self.count_and(name, |s| s.property(card, "PSOLID")),
            "PSHELL" => self.count_and(name, |s| s.property(card, "PSHELL")),
            "CORD2R" => self.count_and(name, |s| s.coord(card, CoordKind::Rectangular)),
            "CORD2C" => self.count_and(name, |s| s.coord(card, CoordKind::Cylindrical)),
            "CORD2S" => self.count_and(name, |s| s.coord(card, CoordKind::Spherical)),
            "INCLUDE" => Err(FacetSetFemError::unsupported(crate::tr!(
                "Including external files with INCLUDE is not supported",
                "INCLUDE による外部ファイルの取り込みは未対応です"
            ))
            .with_line(card.line())
            .with_card("INCLUDE")
            .with_hint(crate::tr!(
                "Merge the included contents into a single file before loading it \
                 (INCLUDE support is planned in SPEC §3.1)",
                "取り込み先の内容を 1 つのファイルにまとめてから読み込ませてください\
                 （INCLUDE の対応は SPEC §3.1 の予定項目です）"
            ))),
            _ if IGNORED_CARDS.contains(&name) => {
                *self.card_counts.entry(name.to_string()).or_insert(0) += 1;
                Ok(())
            }
            _ => {
                self.note_unsupported(name, card.line());
                Ok(())
            }
        }
    }

    fn count_and<F>(&mut self, name: &str, f: F) -> Result<()>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        *self.card_counts.entry(name.to_string()).or_insert(0) += 1;
        f(self)
    }

    fn note_unsupported(&mut self, name: &str, line: usize) {
        let e = self
            .unsupported
            .entry(name.to_string())
            .or_insert((0, line));
        e.0 += 1;
    }

    /// `GRID ID CP X1 X2 X3 CD PS SEID`
    fn grid(&mut self, card: &Card) -> Result<()> {
        let id = field_id(card, 1, NODE_ID)?;
        let cp = field_int(card, 2)?.unwrap_or(0);
        if !(0..=u32::MAX as i64).contains(&cp) {
            return Err(FacetSetFemError::syntax(crate::tr!(
                "The definition coordinate system CP is out of range: {cp}",
                "定義座標系 CP が範囲外です: {cp}"
            ))
            .with_line(card.line())
            .with_card("GRID")
            .with_field(2)
            .with_entity(crate::tr!("node ID={id}", "節点 ID={id}"))
            .with_hint(crate::tr!(
                "Write a coordinate system ID of 0 or more in CP",
                "CP には 0 以上の座標系 ID を書いてください"
            )));
        }
        // CD（変位座標系）はスカラー場では意味を持たないので読み飛ばす（SPEC §3.1）
        let x = field_real(card, 3, 0.0)?;
        let y = field_real(card, 4, 0.0)?;
        let z = field_real(card, 5, 0.0)?;
        if cp != 0 {
            self.node_cp.push((self.node_ids.len() as u32, cp as u32));
        }
        self.node_ids.push(id);
        // 座標変換と単位換算は全カードを読んでからまとめて行う（SPEC §3.1）
        self.node_coords.push(x);
        self.node_coords.push(y);
        self.node_coords.push(z);
        Ok(())
    }

    /// `CORD2R / CORD2C / CORD2S CID RID A1 A2 A3 B1 B2 B3 / C1 C2 C3`
    fn coord(&mut self, card: &Card, kind: CoordKind) -> Result<()> {
        let cid = field_id(card, 1, COORD_ID)?;
        let rid = field_int(card, 2)?.unwrap_or(0);
        if !(0..=u32::MAX as i64).contains(&rid) {
            return Err(FacetSetFemError::syntax(crate::tr!(
                "The reference coordinate system RID is out of range: {rid}",
                "参照座標系 RID が範囲外です: {rid}"
            ))
            .with_line(card.line())
            .with_card(kind.card_name())
            .with_field(2)
            .with_entity(format!("CID={cid}"))
            .with_hint(crate::tr!(
                "Write a coordinate system ID of 0 or more in RID",
                "RID には 0 以上の座標系 ID を書いてください"
            )));
        }
        let point = |start: usize| -> Result<[f64; 3]> {
            Ok([
                field_real(card, start, 0.0)?,
                field_real(card, start + 1, 0.0)?,
                field_real(card, start + 2, 0.0)?,
            ])
        };
        let definition = CoordDefinition {
            cid,
            rid: rid as u32,
            kind,
            a: point(3)?,
            b: point(6)?,
            c: point(9)?,
            line: card.line(),
        };
        if self.coord_definitions.insert(cid, definition).is_some() {
            self.warnings.push(crate::tr!(
                "{} CID={cid} is defined more than once (the one on line {} is used)",
                "{} の CID={cid} が複数回定義されています（{} 行目のものを使います）",
                kind.card_name(),
                card.line()
            ));
        }
        Ok(())
    }

    /// `CTETRA EID PID G1 G2 G3 G4 [G5 ... G10]`
    ///
    /// G5〜G10（辺の中点）が全て空欄なら 1 次の Tet4、全て書かれていれば 2 次の Tet10。
    /// Nastran は中点の一部だけを書くことも許すが、そういう要素は形状関数が別物になるので
    /// 扱わない（空欄の欄を挙げてエラーにする）。
    fn tetra(&mut self, card: &Card) -> Result<()> {
        let last = card.last_non_blank(3);
        if last <= 3 + 4 {
            return self.solid(card, ElementKind::Tet4, 10);
        }
        let eid = field_id(card, 1, ELEMENT_ID)?;
        if last > 3 + 10 {
            return Err(FacetSetFemError::syntax(crate::tr!(
                "CTETRA has more node fields than the 10 it can hold",
                "CTETRA の節点の欄が、書ける上限の 10 個を超えています"
            ))
            .with_line(card.line())
            .with_card("CTETRA")
            .with_field(last - 1)
            .with_entity(crate::tr!("element EID={eid}", "要素 EID={eid}"))
            .with_hint(crate::tr!(
                "CTETRA takes G1–G4 (corners) and optionally G5–G10 (mid-side nodes). \
                 Check the continuation lines",
                "CTETRA に書けるのは G1〜G4（頂点）と、必要なら G5〜G10（辺の中点）だけです。\
                 継続行を確認してください"
            )));
        }
        let blank = blank_node_fields(card, 4..10);
        if !blank.is_empty() {
            return Err(FacetSetFemError::unsupported(crate::tr!(
                "A CTETRA with only some of its mid-side nodes is not supported (blank: {})",
                "辺の中点の一部だけを書いた CTETRA には対応していません（空欄: {}）",
                blank.join(", ")
            ))
            .with_line(card.line())
            .with_card("CTETRA")
            .with_entity(crate::tr!("element EID={eid}", "要素 EID={eid}"))
            .with_hint(crate::tr!(
                "Write all six mid-side nodes G5–G10 (second-order element), \
                 or leave all of them blank (first-order element)",
                "辺の中点 G5〜G10 を 6 つとも書く（2 次要素）か、すべて空欄にしてください（1 次要素）"
            )));
        }
        self.solid(card, ElementKind::Tet10, 10)
    }

    /// `CTETRA / CPENTA / CHEXA EID PID G1 G2 ...`
    fn solid(&mut self, card: &Card, kind: ElementKind, higher_order_nodes: usize) -> Result<()> {
        let n = kind.node_count();
        let eid = field_id(card, 1, ELEMENT_ID)?;
        let pid = field_id(card, 2, PROPERTY_ID)?;
        let last = card.last_non_blank(3);
        if last > 3 + n {
            return Err(FacetSetFemError::unsupported(crate::tr!(
                "The {1}-node version of {0} (second-order element) is not supported",
                "{} の {} 節点版（2 次要素）は未対応です",
                kind.card_name(),
                higher_order_nodes
            ))
            .with_line(card.line())
            .with_card(kind.card_name())
            .with_entity(crate::tr!("element EID={eid}", "要素 EID={eid}"))
            .with_hint(crate::tr!(
                "Second-order elements are supported for CTETRA (10 nodes) only (SPEC §2.3). \
                 Convert to the {}-node {}, or use a tetrahedral mesh",
                "2 次要素は CTETRA（10 節点）だけに対応しています（SPEC §2.3）。\
                 {} 節点の {} に変換するか、四面体のメッシュを使ってください",
                n,
                kind.card_name()
            )));
        }
        self.push_element(card, kind, eid, pid)
    }

    /// 要素の ID・PID・節点 ID を溜める。
    fn push_element(&mut self, card: &Card, kind: ElementKind, eid: u32, pid: u32) -> Result<()> {
        let block = self.blocks.entry(kind).or_default();
        block.ids.push(eid);
        block.pids.push(pid);
        block.lines.push(card.line() as u32);
        for (k, name) in NODE_FIELD_NAMES.iter().take(kind.node_count()).enumerate() {
            block.conn_ids.push(field_id(card, 3 + k, *name)?);
        }
        Ok(())
    }

    /// `CTRIA6 EID PID G1 G2 G3 [G4 G5 G6] [THETA ZOFFS T1 T2 T3 TFLAG]`
    ///
    /// G4〜G6（辺の中点）が全て空欄なら 1 次の Tria3、全て書かれていれば 2 次の Tria6。
    /// 一部だけのものは CTETRA と同じく扱わない。後ろに構造用の欄が続くので、
    /// CTETRA のように「最後の空でない欄」では判定できず、G4〜G6 を 1 つずつ見る。
    fn tria6(&mut self, card: &Card) -> Result<()> {
        let blank = blank_node_fields(card, 3..6);
        match blank.len() {
            0 => self.shell(card, ElementKind::Tria6),
            3 => self.shell(card, ElementKind::Tria3),
            _ => {
                let eid = field_id(card, 1, ELEMENT_ID)?;
                Err(FacetSetFemError::unsupported(crate::tr!(
                    "A CTRIA6 with only some of its mid-side nodes is not supported (blank: {})",
                    "辺の中点の一部だけを書いた CTRIA6 には対応していません（空欄: {}）",
                    blank.join(", ")
                ))
                .with_line(card.line())
                .with_card("CTRIA6")
                .with_entity(crate::tr!("element EID={eid}", "要素 EID={eid}"))
                .with_hint(crate::tr!(
                    "Write all three mid-side nodes G4–G6, or leave all of them blank",
                    "辺の中点 G4〜G6 を 3 つとも書くか、すべて空欄にしてください"
                )))
            }
        }
    }

    /// `CTRIA3 / CQUAD4 EID PID G1 ... [THETA/MCID ZOFFS]`
    fn shell(&mut self, card: &Card, kind: ElementKind) -> Result<()> {
        let eid = field_id(card, 1, ELEMENT_ID)?;
        let pid = field_id(card, 2, PROPERTY_ID)?;
        // THETA/MCID・ZOFFS 以降は構造解析用なので読み飛ばす
        self.push_element(card, kind, eid, pid)
    }

    /// `PSOLID PID MID ...` / `PSHELL PID MID1 T ...`
    fn property(&mut self, card: &Card, kind: &'static str) -> Result<()> {
        let pid = field_id(card, 1, PROPERTY_ID)?;
        let mid = field_int(card, 2)?.and_then(|v| u32::try_from(v).ok());
        let prop = Property {
            pid,
            mid,
            card: kind,
        };
        if let Some(prev) = self.properties.insert(pid, prop) {
            if prev.card == kind {
                self.warnings.push(crate::tr!(
                    "{kind} PID={pid} is defined more than once (the one on line {} is used)",
                    "{kind} の PID={pid} が複数回定義されています（{} 行目のものを使います）",
                    card.line()
                ));
            } else {
                return Err(FacetSetFemError::model(crate::tr!(
                    "PID={pid} is defined by both {} and {kind}",
                    "PID={pid} が {} と {kind} の両方で定義されています",
                    prev.card
                ))
                .with_line(card.line())
                .with_card(kind)
                .with_hint(crate::tr!(
                    "A PID identifies a region (PSOLID) or a candidate electrode surface (PSHELL), \
                     so it must be unique across all property cards. Change one of the PIDs",
                    "PID は領域（PSOLID）と電極候補面（PSHELL）を識別する鍵なので、\
                     全プロパティカードを通して一意でなければなりません。片方の PID を変更してください"
                )));
            }
        }
        Ok(())
    }
}

// --- フィールド読み取りのヘルパ ---------------------------------------------

fn field_int(card: &Card, i: usize) -> Result<Option<i64>> {
    let s = card.field(i);
    if s.is_empty() {
        return Ok(None);
    }
    parse_int(s).map(Some).ok_or_else(|| {
        FacetSetFemError::syntax(crate::tr!(
            "Cannot interpret as an integer: \"{s}\"",
            "整数として解釈できません: \"{s}\""
        ))
        .with_line(card.line())
        .with_card(card.name())
        .with_field(i)
        .with_hint(crate::tr!(
            "Write a signed decimal integer",
            "符号付きの十進整数を書いてください"
        ))
    })
}

fn field_real(card: &Card, i: usize, default: f64) -> Result<f64> {
    let s = card.field(i);
    if s.is_empty() {
        return Ok(default);
    }
    parse_real(s).ok_or_else(|| {
        FacetSetFemError::syntax(crate::tr!(
            "Cannot interpret as a real number: \"{s}\"",
            "実数として解釈できません: \"{s}\""
        ))
        .with_line(card.line())
        .with_card(card.name())
        .with_field(i)
        .with_hint(crate::tr!(
            "Write it in a Nastran real format (e.g. 1.0, 7., .5, 1.5+3, 2.5E-2)",
            "Nastran の実数形式（例: 1.0, 7., .5, 1.5+3, 2.5E-2）で書いてください"
        ))
    })
}

/// 節点の欄 `range`（0 が G1）のうち、空欄のものの名前。
fn blank_node_fields(card: &Card, range: std::ops::Range<usize>) -> Vec<&'static str> {
    range
        .filter(|&k| card.field(3 + k).is_empty())
        .map(|k| field_name(NODE_FIELD_NAMES[k]))
        .collect()
}

/// 表示言語に合わせたフィールド名。
fn field_name((en, ja): FieldName) -> &'static str {
    if crate::i18n::is_ja() { ja } else { en }
}

/// ID フィールド（1 以上の整数）を読む。
fn field_id(card: &Card, i: usize, what: FieldName) -> Result<u32> {
    // 名前はエラーのときだけ選ぶ（要素の節点ごとに呼ばれるので、正常系で言語を引かない）
    let Some(v) = field_int(card, i)? else {
        let what = field_name(what);
        return Err(
            FacetSetFemError::syntax(crate::tr!("{what} is empty", "{what} が空です"))
                .with_line(card.line())
                .with_card(card.name())
                .with_field(i)
                .with_hint(crate::tr!(
                    "This field is required. Write an integer of 1 or more",
                    "必須フィールドです。1 以上の整数を書いてください"
                )),
        );
    };
    if v < 1 || v > u32::MAX as i64 {
        let what = field_name(what);
        return Err(FacetSetFemError::new(
            ErrorKind::Model,
            crate::tr!("{what} is out of range: {v}", "{what} が範囲外です: {v}"),
        )
        .with_line(card.line())
        .with_card(card.name())
        .with_field(i)
        .with_hint(crate::tr!(
            "An ID must be between 1 and {}",
            "ID は 1 以上 {} 以下でなければなりません",
            u32::MAX
        )));
    }
    Ok(v as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY: &str = "\
$ 単位四面体 1 個
BEGIN BULK
GRID    1               0.0     0.0     0.0
GRID    2               1.0     0.0     0.0
GRID    3               0.0     1.0     0.0
GRID    4               0.0     0.0     1.0
PSOLID  1       1
CTETRA  10      1       1       2       3       4
ENDDATA
";

    fn read(text: &str, unit: LengthUnit) -> Result<(Mesh, ReadReport)> {
        read_nastran_from(text.as_bytes(), Path::new("<test>"), unit)
    }

    #[test]
    fn reads_a_single_tet() {
        let (mesh, report) = read(TINY, LengthUnit::Meter).unwrap();
        assert_eq!(mesh.nodes.len(), 4);
        assert_eq!(mesh.n_solid_elements(), 1);
        assert_eq!(mesh.solid_pids(), vec![1]);
        assert_eq!(mesh.solid_properties.len(), 1);
        assert_eq!(mesh.solid_properties[0].mid, Some(1));
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        let v = mesh.tet4_signed_volumes();
        assert!((v[0] - 1.0 / 6.0).abs() < 1e-15);
    }

    #[test]
    fn converts_units_to_si() {
        let (mesh, _) = read(TINY, LengthUnit::Millimeter).unwrap();
        let (lo, hi) = mesh.bounding_box().unwrap();
        assert_eq!(lo, [0.0, 0.0, 0.0]);
        // 1 mm = 1e-3 m
        assert!((hi[0] - 1.0e-3).abs() < 1e-18);
        let v = mesh.tet4_signed_volumes();
        assert!((v[0] - 1.0e-9 / 6.0).abs() < 1e-24);
    }

    #[test]
    fn free_format_is_equivalent() {
        let free = "\
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,0.0,1.0,0.0
GRID,4,,0.0,0.0,1.0
PSOLID,1,1
CTETRA,10,1,1,2,3,4
";
        let (a, _) = read(TINY, LengthUnit::Meter).unwrap();
        let (b, _) = read(free, LengthUnit::Meter).unwrap();
        assert_eq!(a.nodes.coords(), b.nodes.coords());
        assert_eq!(
            a.block(ElementKind::Tet4).unwrap().conn(),
            b.block(ElementKind::Tet4).unwrap().conn()
        );
    }

    #[test]
    fn cards_may_appear_in_any_order() {
        let reordered = "\
CTETRA,10,1,1,2,3,4
PSOLID,1,1
GRID,4,,0.0,0.0,1.0
GRID,3,,0.0,1.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,1,,0.0,0.0,0.0
";
        let (mesh, _) = read(reordered, LengthUnit::Meter).unwrap();
        assert_eq!(mesh.n_solid_elements(), 1);
        let v = mesh.tet4_signed_volumes();
        assert!((v[0] - 1.0 / 6.0).abs() < 1e-15);
    }

    #[test]
    fn missing_node_reports_element_and_line() {
        let text = "GRID,1,,0.0,0.0,0.0\nCTETRA,10,1,1,2,3,4\n";
        let e = read(text, LengthUnit::Meter).unwrap_err();
        let s = e.to_string();
        assert!(s.contains("節点 ID 2"), "{s}");
        assert!(s.contains("EID=10"), "{s}");
        assert!(s.contains("対処"), "{s}");
    }

    #[test]
    fn duplicate_node_ids_are_rejected() {
        let text = "GRID,1,,0.0,0.0,0.0\nGRID,1,,1.0,0.0,0.0\nCTETRA,10,1,1,1,1,1\n";
        let e = read(text, LengthUnit::Meter).unwrap_err();
        assert!(e.to_string().contains("節点 ID が重複"));
    }

    #[test]
    fn duplicate_element_ids_are_rejected() {
        let mut text = TINY.replace(
            "ENDDATA",
            "CTETRA  10      1       1       2       3       4\nENDDATA",
        );
        text.push('\n');
        let e = read(&text, LengthUnit::Meter).unwrap_err();
        assert!(e.to_string().contains("要素 ID が重複"), "{e}");
    }

    #[test]
    fn degenerate_tet_is_rejected() {
        let text = "\
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,0.0,1.0,0.0
GRID,4,,1.0,1.0,0.0
CTETRA,10,1,1,2,3,4
";
        let e = read(text, LengthUnit::Meter).unwrap_err();
        assert!(e.to_string().contains("退化"), "{e}");
    }

    #[test]
    fn inverted_tet_is_only_a_warning() {
        let text = "\
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,0.0,0.0,1.0
GRID,4,,0.0,1.0,0.0
CTETRA,10,1,1,2,3,4
";
        let (_, report) = read(text, LengthUnit::Meter).unwrap();
        assert!(
            report.warnings.iter().any(|w| w.contains("反転")),
            "{:?}",
            report.warnings
        );
    }

    /// 頂点 (0,0,0), (1,0,0), (0,1,0), (0,0,1) の四面体と、その辺の中点の GRID（ID 1〜10）。
    const TET10_GRIDS: &str = "\
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,0.0,1.0,0.0
GRID,4,,0.0,0.0,1.0
GRID,5,,0.5,0.0,0.0
GRID,6,,0.5,0.5,0.0
GRID,7,,0.0,0.5,0.0
GRID,8,,0.0,0.0,0.5
GRID,9,,0.5,0.0,0.5
GRID,10,,0.0,0.5,0.5
PSOLID,1,1
";

    fn node_ids(mesh: &Mesh, e: usize) -> Vec<u32> {
        mesh.solids[0]
            .conn_of(e)
            .iter()
            .map(|&i| mesh.nodes.id(i))
            .collect()
    }

    #[test]
    fn a_ten_node_ctetra_is_read_as_tet10() {
        // 自由形式: 親の行に G1〜G6、継続行に G7〜G10
        let text = format!("{TET10_GRIDS}CTETRA,10,1,1,2,3,4,5,6\n,7,8,9,10\n");
        let (mesh, report) = read(&text, LengthUnit::Meter).unwrap();
        assert_eq!(mesh.solids.len(), 1);
        assert_eq!(mesh.solids[0].kind(), ElementKind::Tet10);
        assert_eq!(node_ids(&mesh, 0), (1..=10).collect::<Vec<u32>>());
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    }

    #[test]
    fn a_ten_node_ctetra_in_small_field_format_is_read() {
        // 小フィールド: 1 行に 8 欄（G1〜G6）、継続行に G7〜G10
        let text = format!(
            "{TET10_GRIDS}{:<8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}+\n\
             {:<8}{:>8}{:>8}{:>8}{:>8}\n",
            "CTETRA", 10, 1, 1, 2, 3, 4, 5, 6, "+", 7, 8, 9, 10
        );
        let (mesh, _) = read(&text, LengthUnit::Meter).unwrap();
        assert_eq!(mesh.solids[0].kind(), ElementKind::Tet10);
        assert_eq!(node_ids(&mesh, 0), (1..=10).collect::<Vec<u32>>());
    }

    #[test]
    fn ctetra_with_blank_mid_side_nodes_is_first_order() {
        // G5〜G10 が全て空欄なら 1 次
        let text = format!("{TET10_GRIDS}CTETRA,10,1,1,2,3,4,,\n,,,,\n");
        let (mesh, _) = read(&text, LengthUnit::Meter).unwrap();
        assert_eq!(mesh.solids[0].kind(), ElementKind::Tet4);
    }

    #[test]
    fn ctetra_with_some_mid_side_nodes_gives_a_helpful_error() {
        // 自由形式では行末の空欄が落ちるので、空欄は行の途中に置く
        let text = format!("{TET10_GRIDS}CTETRA,10,1,1,2,3,4,5,,7\n,8,,10\n");
        let e = read(&text, LengthUnit::Meter).unwrap_err();
        let s = e.to_string();
        assert!(s.contains("一部だけ"), "{s}");
        assert!(s.contains("G6") && s.contains("G9"), "{s}");
        assert!(!s.contains("G7"), "{s}");
    }

    #[test]
    fn signed_coordinates_in_free_format_are_kept() {
        // 行末の `+1.0` を継続マーカーとみなして捨て、z が黙って 0 になっていた
        let text = "\
GRID,1,,+0.5,0.0,-1.0
GRID,2,,1.0,0.0,-1.0
GRID,3,,0.0,+1.0,-1.0
GRID,4,,0.0,0.0,+1.0
CTETRA,1,1,1,2,3,4
";
        let (mesh, _) = read(text, LengthUnit::Meter).unwrap();
        assert_eq!(mesh.nodes.coord(0), [0.5, 0.0, -1.0]);
        assert_eq!(mesh.nodes.coord(2), [0.0, 1.0, -1.0]);
        assert_eq!(mesh.nodes.coord(3), [0.0, 0.0, 1.0]);
    }

    #[test]
    fn blank_fields_before_a_continuation_do_not_shift_the_next_line() {
        // B の z を空欄にした座標系。以前は C の x が B の z に入り、節点が黙って別の場所に置かれた
        let model = |b_z: &str| {
            format!(
                "GRID,1,1,0.0,0.0,0.0\nGRID,2,1,1.0,0.0,0.0\nGRID,3,1,0.0,1.0,0.0\n\
                 GRID,4,1,0.0,0.0,1.0\nCTETRA,1,1,1,2,3,4\n\
                 CORD2R,1,0,0.,0.,0.,0.,1.,{b_z}\n,1.,0.,2.\n"
            )
        };
        let (blank, _) = read(&model(""), LengthUnit::Meter).unwrap();
        let (zero, _) = read(&model("0."), LengthUnit::Meter).unwrap();
        assert_eq!(blank.nodes.coords(), zero.nodes.coords());

        // THETA は構造用の欄。空欄の G4 に入れて「中点が一部だけ」と言わない
        let text = format!("{TET10_GRIDS}CTETRA,10,1,1,2,3,4\nCTRIA6,101,101,1,2,3,,,\n,0.0\n");
        let (mesh, _) = read(&text, LengthUnit::Meter).unwrap();
        assert_eq!(mesh.shells[0].kind(), ElementKind::Tria3);
    }

    #[test]
    fn a_pid_used_by_solids_and_shells_is_listed_for_both() {
        let text = "\
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,0.0,1.0,0.0
GRID,4,,0.0,0.0,1.0
CTETRA,1,7,1,2,3,4
CTRIA3,2,7,1,3,2
PSOLID,7,1
";
        let (mesh, report) = read(text, LengthUnit::Meter).unwrap();
        assert_eq!(mesh.solid_properties.len(), 1);
        assert_eq!(mesh.shell_properties.len(), 1);
        assert_eq!(report.warnings.len(), 1, "{:?}", report.warnings);
        assert!(
            report.warnings[0].contains("シェル"),
            "{:?}",
            report.warnings
        );
        // 書き出したものを読み直せる（同じ PID を PSOLID と PSHELL の両方で定義しない）
        let path = std::env::temp_dir().join(format!("facetsetfem-pid-{}.bdf", std::process::id()));
        super::super::write_nastran(&path, &mesh, &[], LengthUnit::Meter).unwrap();
        let (again, _) = read_nastran(&path, LengthUnit::Meter).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(again.solid_properties, mesh.solid_properties);
    }

    #[test]
    fn second_order_pentahedra_are_still_rejected() {
        let text = "\
GRID,1,,0.0,0.0,0.0
CPENTA,10,1,1,2,3,4,5,6
,7,8,9
";
        let e = read(text, LengthUnit::Meter).unwrap_err();
        let s = e.to_string();
        assert!(s.contains("2 次要素"), "{s}");
        assert!(s.contains("CTETRA（10 節点）"), "{s}");
    }

    #[test]
    fn an_inverted_ten_node_ctetra_is_only_a_warning() {
        // 頂点 G2 と G3 を入れ替え、中点もそれに合わせて並べる
        let text = format!("{TET10_GRIDS}CTETRA,10,1,1,3,2,4,7,6\n,5,8,10,9\n");
        let (mesh, report) = read(&text, LengthUnit::Meter).unwrap();
        assert_eq!(mesh.solids[0].kind(), ElementKind::Tet10);
        assert!(
            report.warnings.iter().any(|w| w.contains("反転")),
            "{:?}",
            report.warnings
        );
    }

    #[test]
    fn a_folded_ten_node_ctetra_is_an_error() {
        // G5（辺 G1-G2 の中点）を反対側の頂点の先まで動かすと、要素が裏返る
        let text = TET10_GRIDS.replace("GRID,5,,0.5,0.0,0.0", "GRID,5,,-0.25,1.5,0.0")
            + "CTETRA,10,1,1,2,3,4,5,6\n,7,8,9,10\n";
        let e = read(&text, LengthUnit::Meter).unwrap_err();
        assert!(e.to_string().contains("ヤコビアンの符号"), "{e}");
    }

    #[test]
    fn ctria6_is_read_with_or_without_its_mid_side_nodes() {
        // G4〜G6 があれば 2 次の Tria6、全て空欄なら 1 次の Tria3。後ろの THETA などは読み飛ばす
        let text = format!(
            "{TET10_GRIDS}PSHELL,101,1,0.1\nCTRIA6,100,101,1,3,2,7,6,5\n,0.0\n\
             CTRIA6,101,101,1,2,4,,,\n"
        );
        let (mesh, _) = read(&text, LengthUnit::Meter).unwrap();
        let kinds: Vec<ElementKind> = mesh.shells.iter().map(|b| b.kind()).collect();
        assert_eq!(kinds, [ElementKind::Tria3, ElementKind::Tria6]);
        let tria6 = mesh.block(ElementKind::Tria6).unwrap();
        let ids: Vec<u32> = tria6.conn_of(0).iter().map(|&i| mesh.nodes.id(i)).collect();
        assert_eq!(ids, [1, 3, 2, 7, 6, 5]);
    }

    #[test]
    fn ctria6_with_some_mid_side_nodes_gives_a_helpful_error() {
        let text = format!("{TET10_GRIDS}CTRIA6,100,101,1,3,2,7,,5\n");
        let e = read(&text, LengthUnit::Meter).unwrap_err();
        let s = e.to_string();
        assert!(s.contains("一部だけ") && s.contains("G5"), "{s}");
    }

    #[test]
    fn mixed_orders_are_a_warning_when_reading() {
        // 表示だけならできるので読み込みは通す。解く前には止める（mesh::check_orders）
        let text = format!(
            "{TET10_GRIDS}GRID,11,,1.0,1.0,1.0\n\
             CTETRA,10,1,1,2,3,4,5,6\n,7,8,9,10\n\
             CTETRA,11,1,2,3,4,11\n"
        );
        let (mesh, report) = read(&text, LengthUnit::Meter).unwrap();
        assert_eq!(mesh.solids.len(), 2);
        assert!(
            report.warnings.iter().any(|w| w.contains("混ざって")),
            "{:?}",
            report.warnings
        );
    }

    #[test]
    fn grid_in_a_cylindrical_system_is_converted() {
        // CID 7 は基本座標系に揃えた円筒座標。(r=2, θ=90°, z=3) → (0, 2, 3)
        let text = "\
CORD2C,7,0,0.0,0.0,0.0,0.0,0.0,1.0
,1.0,0.0,0.0
GRID,1,7,2.0,90.0,3.0
GRID,2,,1.0,0.0,0.0
GRID,3,,0.0,1.0,0.0
GRID,4,,0.0,0.0,1.0
PSOLID,1,1
CTETRA,10,1,1,2,3,4
";
        let (mesh, report) = read(text, LengthUnit::Meter).unwrap();
        let p = mesh.nodes.coord(0);
        assert!(p[0].abs() < 1e-12, "{p:?}");
        assert!((p[1] - 2.0).abs() < 1e-12, "{p:?}");
        assert!((p[2] - 3.0).abs() < 1e-12, "{p:?}");
        // CP を使わない節点はそのまま
        assert_eq!(mesh.nodes.coord(1), [1.0, 0.0, 0.0]);
        assert!(report.unsupported.is_empty(), "{:?}", report.unsupported);
    }

    #[test]
    fn a_metre_read_can_take_on_another_unit_without_rereading() {
        // GUI は寸法を見せるために m として読み、選ばれた単位に付け替える。
        // 最初からその単位で読んだものとビット単位で同じ座標にならなければならない
        // （座標変換を含むメッシュでも）
        let text = "\
CORD2C,7,0,0.1,0.2,0.3,0.1,0.2,1.3
,1.1,0.2,0.3
GRID,1,7,2.3,37.0,3.1
GRID,2,,1.7,0.3,0.1
GRID,3,,0.2,1.9,0.4
GRID,4,,0.3,0.1,1.3
PSOLID,1,1
CTETRA,10,1,1,2,3,4
";
        let (as_metre, metre_report) = read(text, LengthUnit::Meter).unwrap();
        for unit in [
            LengthUnit::Millimeter,
            LengthUnit::Centimeter,
            LengthUnit::Inch,
            LengthUnit::Meter,
        ] {
            let (direct, report) = read(text, unit).unwrap();
            let relabelled = as_metre.reinterpret_length_unit(unit).unwrap();
            assert_eq!(relabelled.nodes.coords(), direct.nodes.coords(), "{unit}");
            assert_eq!(relabelled.length_unit, unit);
            // 形状のチェックは寸法によらないので、警告も同じ
            assert_eq!(report.warnings, metre_report.warnings);
        }
        // m 以外で読んだものからは付け替えない（割り戻しで丸めが入る）
        let (as_mm, _) = read(text, LengthUnit::Millimeter).unwrap();
        assert!(as_mm.reinterpret_length_unit(LengthUnit::Meter).is_err());
    }

    #[test]
    fn coordinate_transform_happens_before_the_unit_conversion() {
        // 円筒座標の r は長さなので単位換算の対象、θ は度なので対象外
        let text = "\
CORD2C,7,0,0.0,0.0,0.0,0.0,0.0,1.0
,1.0,0.0,0.0
GRID,1,7,2.0,90.0,3.0
GRID,2,,1.0,0.0,0.0
GRID,3,,0.0,1.0,0.0
GRID,4,,0.0,0.0,1.0
PSOLID,1,1
CTETRA,10,1,1,2,3,4
";
        let (mesh, _) = read(text, LengthUnit::Millimeter).unwrap();
        let p = mesh.nodes.coord(0);
        assert!((p[1] - 2.0e-3).abs() < 1e-18, "{p:?}");
        assert!((p[2] - 3.0e-3).abs() < 1e-18, "{p:?}");
    }

    #[test]
    fn grid_referencing_an_undefined_system_is_reported() {
        let text = "GRID,1,7,0.0,0.0,0.0\n";
        let e = read(text, LengthUnit::Meter).unwrap_err();
        let s = e.to_string();
        assert!(s.contains("CID=7"), "{s}");
        assert!(s.contains("節点 ID=1"), "{s}");
    }

    #[test]
    fn rectangular_system_shifts_the_origin() {
        let text = "\
CORD2R,5,0,10.0,20.0,30.0,10.0,20.0,31.0
,11.0,20.0,30.0
GRID,1,5,1.0,2.0,3.0
GRID,2,,1.0,0.0,0.0
GRID,3,,0.0,1.0,0.0
GRID,4,,0.0,0.0,1.0
PSOLID,1,1
CTETRA,10,1,1,2,3,4
";
        let (mesh, _) = read(text, LengthUnit::Meter).unwrap();
        assert_eq!(mesh.nodes.coord(0), [11.0, 22.0, 33.0]);
    }

    #[test]
    fn include_is_rejected() {
        let text = "INCLUDE 'other.bdf'\nGRID,1,,0.0,0.0,0.0\n";
        let e = read(text, LengthUnit::Meter).unwrap_err();
        assert!(e.to_string().contains("INCLUDE"));
    }

    #[test]
    fn unsupported_cards_are_reported_not_dropped_silently() {
        let text = format!(
            "{}\nCBAR,99,1,1,2,0.0,0.0,1.0\n",
            TINY.trim_end().replace("ENDDATA", "")
        );
        let (_, report) = read(&text, LengthUnit::Meter).unwrap();
        assert_eq!(report.unsupported.len(), 1);
        assert_eq!(report.unsupported[0].name, "CBAR");
        assert_eq!(report.unsupported[0].count, 1);
    }

    #[test]
    fn orphan_nodes_are_warned() {
        let text = format!("{}GRID,99,,5.0,5.0,5.0\n", TINY.replace("ENDDATA", ""));
        let (_, report) = read(&text, LengthUnit::Meter).unwrap();
        assert!(
            report.warnings.iter().any(|w| w.contains("孤立節点")),
            "{:?}",
            report.warnings
        );
    }

    #[test]
    fn pid_collision_between_psolid_and_pshell_is_an_error() {
        let text = "\
GRID,1,,0.0,0.0,0.0
PSOLID,1,1
PSHELL,1,1,0.1
";
        let e = read(text, LengthUnit::Meter).unwrap_err();
        assert!(e.to_string().contains("両方で定義"), "{e}");
    }

    #[test]
    fn shells_are_read_into_their_own_blocks() {
        let text = format!(
            "{}CTRIA3,100,101,1,2,3\nPSHELL,101,1,0.1\n",
            TINY.replace("ENDDATA", "")
        );
        let (mesh, _) = read(&text, LengthUnit::Meter).unwrap();
        assert_eq!(mesh.n_shell_elements(), 1);
        assert_eq!(mesh.shell_pids(), vec![101]);
        assert_eq!(mesh.n_elements(), 2);
    }

    #[test]
    fn empty_file_is_an_error() {
        let e = read("$ 何も無い\n", LengthUnit::Meter).unwrap_err();
        assert!(e.to_string().contains("GRID"));
    }
}
