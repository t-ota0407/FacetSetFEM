//! カードから読み取った生のモデルを [`Mesh`] に組み立てる（SPEC §3.1）。

use super::check::{check_isoparametric_geometry, check_tet4_geometry, check_tet10_geometry};
use super::coord::{self, CoordDefinition};
use super::report::{CardCount, ReadReport};
use crate::element::ElementKind;
use crate::error::{FacetSetFemError, Result, format_sample_list};
use crate::mesh::{ElemId, ElementBlock, IdMap, Mesh, NodeId, NodeIndex, Nodes, PropId, Property};
use crate::units::LengthUnit;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// エラー一覧に並べる最大件数。
pub(super) const SAMPLE_LIMIT: usize = 20;

/// 要素種ごとの、まだ ID 解決していない生の接続。
#[derive(Debug, Default)]
pub(super) struct RawBlock {
    pub ids: Vec<ElemId>,
    pub pids: Vec<PropId>,
    pub conn_ids: Vec<NodeId>,
    /// 要素ごとの行番号（エラー報告用）
    pub lines: Vec<u32>,
}

/// カードから読み取ったままのモデル。カードは**出現順に依存しない**ので、要素の接続は
/// 節点 ID のまま溜めておき、[`RawModel::finish`] で最後にまとめて索引へ解決する。
#[derive(Debug)]
pub(super) struct RawModel {
    pub unit: LengthUnit,
    pub node_ids: Vec<NodeId>,
    /// ファイルに書かれたままの座標。単位換算と座標変換は [`RawModel::finish`] でまとめて行う
    pub node_coords: Vec<f64>,
    /// CP が 0 でない節点だけの `(節点索引, CID)`。ほとんどの入力では空
    pub node_cp: Vec<(u32, u32)>,
    /// CORD2R / CORD2C / CORD2S の定義
    pub coord_definitions: BTreeMap<u32, CoordDefinition>,
    pub blocks: BTreeMap<ElementKind, RawBlock>,
    pub properties: BTreeMap<PropId, Property>,
    pub card_counts: BTreeMap<String, usize>,
    /// 未対応のカードの `(件数, 最初の行番号)`
    pub unsupported: BTreeMap<String, (usize, usize)>,
    pub warnings: Vec<String>,
}

impl RawModel {
    pub fn new(unit: LengthUnit) -> Self {
        Self {
            unit,
            node_ids: Vec::new(),
            node_coords: Vec::new(),
            node_cp: Vec::new(),
            coord_definitions: BTreeMap::new(),
            blocks: BTreeMap::new(),
            properties: BTreeMap::new(),
            card_counts: BTreeMap::new(),
            unsupported: BTreeMap::new(),
            warnings: Vec::new(),
        }
    }

    /// 溜めたカードを [`Mesh`] に組み立て、参照の整合性と要素の形を検査する（SPEC §3.1）。
    pub fn finish(mut self, name: &Path, lines: usize) -> Result<(Mesh, ReadReport)> {
        self.convert_coordinates()?;
        if self.node_ids.is_empty() {
            return Err(FacetSetFemError::model(crate::tr!(
                "There are no GRID cards",
                "GRID カードが 1 枚もありません"
            ))
            .with_hint(crate::tr!(
                "Check that the bulk data section (BEGIN BULK ... ENDDATA) contains GRID cards \
                 and that the file is not empty",
                "バルクデータセクション（BEGIN BULK 〜 ENDDATA）に GRID があるか、\
                 ファイルが空でないかを確認してください"
            )));
        }

        let elements = self.resolve_elements()?;
        let (solid_properties, shell_properties) = self.resolve_properties(&elements);
        self.warn_orphans(&elements.referenced);

        let mesh = Mesh {
            nodes: Nodes::new(self.node_ids, self.node_coords),
            solids: elements.solids,
            shells: elements.shells,
            solid_properties,
            shell_properties,
            length_unit: self.unit,
            source: Some(name.to_path_buf()),
        };
        let mut warnings = self.warnings;
        if mesh.n_solid_elements() == 0 {
            warnings.push(crate::tr!(
                "There are no solid elements (CTETRA / CPENTA / CHEXA). The model cannot be analysed",
                "ソリッド要素（CTETRA / CPENTA / CHEXA）が 1 つもありません。解析はできません"
            ));
        }
        check_tet4_geometry(&mesh, &mut warnings)?;
        check_isoparametric_geometry(&mesh)?;
        check_tet10_geometry(&mesh, &mut warnings)?;
        // 次数の混在・中点の食い違いは解く前にも必ず止める（SPEC §2.3）。
        // 表示だけしたい場合があるので、読み込みでは警告に留める（孤立節点と同じ扱い）
        if let Err(e) = crate::mesh::check_orders(&mesh) {
            warnings.push(match e.hint() {
                Some(hint) => format!("{} ({hint})", e.message()),
                None => e.message().to_string(),
            });
        }

        let report = ReadReport {
            file: name.to_path_buf(),
            lines,
            card_counts: self.card_counts.into_iter().collect(),
            unsupported: self
                .unsupported
                .into_iter()
                .map(|(name, (count, first_line))| CardCount {
                    name,
                    count,
                    first_line,
                })
                .collect(),
            warnings,
            sha256: None,
        };
        Ok((mesh, report))
    }

    /// 座標変換と単位換算（SPEC §3.1 / §3.2）。
    fn convert_coordinates(&mut self) -> Result<()> {
        // CORD2* の A・B・C はファイルの単位で書かれているので、変換を先に済ませ、
        // SI への換算は最後にまとめて掛ける
        if !self.node_cp.is_empty() {
            let systems = coord::resolve(&self.coord_definitions)?;
            for &(index, cid) in &self.node_cp {
                let Some(system) = systems.get(cid) else {
                    return Err(FacetSetFemError::model(crate::tr!(
                        "The coordinate system CID={cid} referenced by GRID is not defined",
                        "GRID が参照する座標系 CID={cid} が定義されていません"
                    ))
                    .with_card("GRID")
                    .with_entity(crate::tr!(
                        "node ID={}",
                        "節点 ID={}",
                        self.node_ids[index as usize]
                    ))
                    .with_hint(crate::tr!(
                        "Define that CID with CORD2R / CORD2C / CORD2S",
                        "CORD2R / CORD2C / CORD2S でその CID を定義してください"
                    )));
                };
                let k = index as usize * 3;
                let local = [
                    self.node_coords[k],
                    self.node_coords[k + 1],
                    self.node_coords[k + 2],
                ];
                self.node_coords[k..k + 3].copy_from_slice(&system.to_basic(local));
            }
        }
        let scale = self.unit.to_meters();
        if scale != 1.0 {
            for value in &mut self.node_coords {
                *value *= scale;
            }
        }
        Ok(())
    }

    /// 要素の接続を節点の索引へ解決する。節点 ID・要素 ID の重複もここで見つける。
    fn resolve_elements(&mut self) -> Result<ResolvedElements> {
        let idmap = IdMap::build(&self.node_ids).map_err(|dups| {
            let list: Vec<String> = dups.iter().map(|d| d.to_string()).collect();
            FacetSetFemError::model(crate::tr!(
                "Duplicate node IDs ({}): {}",
                "節点 ID が重複しています（{} 件）: {}",
                dups.len(),
                format_sample_list(&list, SAMPLE_LIMIT)
            ))
            .with_card("GRID")
            .with_hint(crate::tr!(
                "Two or more GRID cards have the same ID. Remove the duplicates",
                "同じ ID の GRID が 2 枚以上あります。重複を取り除いてください"
            ))
        })?;

        let mut solids: Vec<ElementBlock> = Vec::new();
        let mut shells: Vec<ElementBlock> = Vec::new();
        let mut all_element_ids: Vec<(ElemId, &'static str)> = Vec::new();
        let mut referenced = vec![false; self.node_ids.len()];

        for (kind, raw) in std::mem::take(&mut self.blocks) {
            let n = kind.node_count();
            let mut conn: Vec<NodeIndex> = Vec::with_capacity(raw.conn_ids.len());
            for (e, chunk) in raw.conn_ids.chunks_exact(n).enumerate() {
                for (k, &gid) in chunk.iter().enumerate() {
                    let Some(idx) = idmap.get(gid) else {
                        return Err(FacetSetFemError::model(crate::tr!(
                            "Node ID {gid} is not defined as a GRID",
                            "節点 ID {gid} が GRID として定義されていません"
                        ))
                        .with_line(raw.lines[e] as usize)
                        .with_card(kind.card_name())
                        .with_field(3 + k)
                        .with_entity(crate::tr!("element EID={}", "要素 EID={}", raw.ids[e]))
                        .with_hint(crate::tr!(
                            "Add a GRID card with ID {gid}, or fix the node IDs of the {}",
                            "GRID カードに ID {gid} を追加するか、{} の節点 ID を修正してください",
                            kind.card_name()
                        )));
                    };
                    referenced[idx as usize] = true;
                    conn.push(idx);
                }
            }
            for &id in &raw.ids {
                all_element_ids.push((id, kind.card_name()));
            }
            let block = ElementBlock::new(kind, raw.ids, raw.pids, conn);
            if kind.is_solid() {
                solids.push(block);
            } else {
                shells.push(block);
            }
        }

        // 要素 ID の重複
        all_element_ids.sort_unstable();
        let mut dup_elems: Vec<String> = Vec::new();
        for w in all_element_ids.windows(2) {
            if w[0].0 == w[1].0 {
                dup_elems.push(format!("EID={} ({} / {})", w[0].0, w[0].1, w[1].1));
            }
        }
        if !dup_elems.is_empty() {
            dup_elems.dedup();
            return Err(FacetSetFemError::model(crate::tr!(
                "Duplicate element IDs ({}): {}",
                "要素 ID が重複しています（{} 件）: {}",
                dup_elems.len(),
                format_sample_list(&dup_elems, SAMPLE_LIMIT)
            ))
            .with_hint(crate::tr!(
                "Element IDs must be unique across all element cards",
                "要素 ID は全要素カードを通して一意でなければなりません"
            )));
        }
        Ok(ResolvedElements {
            solids,
            shells,
            referenced,
        })
    }

    /// 要素が使っている PID のプロパティを、ソリッドとシェルに分けて集める（PID の昇順）。
    fn resolve_properties(
        &mut self,
        elements: &ResolvedElements,
    ) -> (Vec<Property>, Vec<Property>) {
        let warnings = &mut self.warnings;
        let mut solid_properties: Vec<Property> = Vec::new();
        let mut shell_properties: Vec<Property> = Vec::new();
        // 同じ PID をソリッドとシェルの両方が使っていれば、両方の一覧に載せる
        let mut used: BTreeSet<(PropId, bool)> = BTreeSet::new();
        for block in elements.solids.iter().chain(&elements.shells) {
            for &pid in block.pids() {
                used.insert((pid, block.kind().is_solid()));
            }
        }
        for &(pid, is_solid) in &used {
            let (expected, kind) = if is_solid {
                ("PSOLID", crate::tr!("solid", "ソリッド"))
            } else {
                ("PSHELL", crate::tr!("shell", "シェル"))
            };
            let property = match self.properties.get(&pid) {
                Some(p) => {
                    if p.card != expected {
                        warnings.push(crate::tr!(
                            "PID={pid} is defined by {}, but is referenced by {} elements",
                            "PID={pid} は {} で定義されていますが、{} 要素から参照されています",
                            p.card,
                            kind
                        ));
                    }
                    p.clone()
                }
                None => {
                    // 領域一覧が欠けると GUI で σ を割り当てられなくなるので補完する
                    warnings.push(crate::tr!(
                        "Some elements reference PID={pid}, but there is no matching {} card. \
                         It was registered as a region automatically",
                        "PID={pid} を参照する要素がありますが、対応する {} カードがありません。\
                         領域として自動的に登録しました",
                        expected
                    ));
                    Property {
                        pid,
                        mid: None,
                        card: expected,
                    }
                }
            };
            if is_solid {
                solid_properties.push(property);
            } else {
                shell_properties.push(property);
            }
        }
        let unused: Vec<String> = self
            .properties
            .keys()
            .filter(|&&pid| !used.contains(&(pid, true)) && !used.contains(&(pid, false)))
            .map(|pid| pid.to_string())
            .collect();
        if !unused.is_empty() {
            warnings.push(crate::tr!(
                "Some properties are not referenced by any element ({}): PID={}",
                "どの要素からも参照されていないプロパティがあります（{} 件）: PID={}",
                unused.len(),
                format_sample_list(&unused, SAMPLE_LIMIT)
            ));
        }
        (solid_properties, shell_properties)
    }

    /// どの要素からも参照されていない節点を警告にする。
    fn warn_orphans(&mut self, referenced: &[bool]) {
        let orphans: Vec<String> = referenced
            .iter()
            .enumerate()
            .filter(|&(_, &r)| !r)
            .map(|(i, _)| self.node_ids[i].to_string())
            .collect();
        if !orphans.is_empty() {
            self.warnings.push(crate::tr!(
                "Some isolated nodes are not referenced by any element ({}): ID={}",
                "どの要素からも参照されていない孤立節点があります（{} 件）: ID={}",
                orphans.len(),
                format_sample_list(&orphans, SAMPLE_LIMIT)
            ));
        }
    }
}

/// 節点の索引に解決した要素。
struct ResolvedElements {
    solids: Vec<ElementBlock>,
    shells: Vec<ElementBlock>,
    /// 節点ごとの、どれかの要素が参照しているか
    referenced: Vec<bool>,
}
