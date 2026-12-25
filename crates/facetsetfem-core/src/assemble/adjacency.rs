//! 節点 → 要素の表（SPEC §4.2 / §8 M4）。
//!
//! 非ゼロ構造の構築（[`super::sparsity`]）、並列アセンブリ（[`super::stiffness`]）、
//! 2 次への引き上げ（[`crate::mesh::quadratic`]）で使う。

use crate::assemble::rowwise::row_pointers;
use crate::mesh::Mesh;
use crate::parallel::{ITEMS_PER_BUCKET, bucket_scatter, drop_in_background, split_by_sizes};
use rayon::prelude::*;

/// 節点ごとに、それに接するソリッド要素の通し番号を持つ表。
#[derive(Debug, Clone, Default)]
pub struct NodeElements {
    /// 長さ `節点数 + 1`
    offsets: Vec<usize>,
    /// 要素の通し番号。節点ごとに**昇順**
    elements: Vec<u32>,
}

impl NodeElements {
    /// 節点 `node` に接する要素（通し番号の昇順）。
    pub fn of(&self, node: usize) -> &[u32] {
        &self.elements[self.offsets[node]..self.offsets[node + 1]]
    }

    /// 節点数。
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// 空か。
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// 節点 → 要素の表を作る。
///
/// 要素の節点参照をすべて `(節点, 要素)` の組にして、振り分けソート
/// （`parallel::bucket_scatter`）で並べる。組の順はそのまま「節点ごとに、要素の通し番号の
/// 昇順」なので、要素を順にたどって逐次に積んだ表と 1 件もずれない。以前は逐次で、
/// 1000 万節点（参照 2.4 億件）で 0.8 秒かかっていた。
pub fn build_node_elements(mesh: &Mesh) -> NodeElements {
    node_elements_with(mesh, ITEMS_PER_BUCKET)
}

/// [`build_node_elements`] の本体。振り分けの 1 組あたりの枚数の目安を外から変えられる
/// （テストで組を極端に小さくして、振り分けの経路を確かめる）。
fn node_elements_with(mesh: &Mesh, per_bucket: usize) -> NodeElements {
    let n = mesh.nodes.len();
    // ブロックごとの参照の通し番号の始まり。ブロックの中では要素あたりの節点数が一定なので、
    // 参照の通し番号から要素と局所節点番号が決まる
    let mut blocks = Vec::with_capacity(mesh.solids.len());
    let (mut first_ref, mut first_element) = (0usize, 0usize);
    for block in &mesh.solids {
        let per_element = block.kind().node_count();
        blocks.push((first_ref, first_element, block, per_element));
        first_ref += block.len() * per_element;
        first_element += block.len();
    }
    let reference = |k: usize| -> (u32, u32) {
        let at = blocks.partition_point(|&(start, ..)| start <= k) - 1;
        let (start, first_element, block, per_element) = blocks[at];
        let (i, local) = ((k - start) / per_element, (k - start) % per_element);
        (block.conn_of(i)[local], (first_element + i) as u32)
    };
    // 節点で粗く振り分ける。組の中は参照の通し番号の順（＝要素の通し番号の順）に並ぶ
    let mut scattered = bucket_scatter(first_ref, n, per_bucket, |k| reference(k).0, reference);
    let shift = scattered.shift;

    // 組ごとに、節点ごとの計数ソートで仕上げる。組の中はすでに要素の順なので、節点ごとに
    // 数えて並べ直すだけで「節点ごとに要素の昇順」になる（比較ソートが要らない）。
    // 組は節点の範囲 [b << shift, (b + 1) << shift) を受け持つので、書き込む要素の区間も
    // 区間の始まり（offsets）の範囲も組どうしで重ならない
    let mut offsets = vec![0usize; n + 1];
    offsets[n] = first_ref;
    let mut elements = vec![0u32; first_ref];
    let element_pieces = split_by_sizes(&mut elements, scattered.sizes.iter().copied());
    let starts = row_pointers(&scattered.sizes);
    let buckets = scattered.buckets_mut();
    buckets
        .into_par_iter()
        .zip(element_pieces)
        .zip(offsets[..n].par_chunks_mut(1 << shift))
        .zip(starts)
        .enumerate()
        .for_each(|(b, (((pairs, out), offsets), start))| {
            let first_node = b << shift;
            let mut cursor = vec![0usize; offsets.len()];
            for &(node, _) in pairs.iter() {
                cursor[node as usize - first_node] += 1;
            }
            let mut at = 0usize;
            for (offset, count) in offsets.iter_mut().zip(cursor.iter_mut()) {
                *offset = start + at;
                let c = *count;
                *count = at;
                at += c;
            }
            for &(node, element) in pairs.iter() {
                let slot = &mut cursor[node as usize - first_node];
                out[*slot] = element;
                *slot += 1;
            }
        });
    drop_in_background(scattered.items);
    NodeElements { offsets, elements }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// nx × ny × nz の格子（間隔 1）を Kuhn 分割した直方体。
    fn box_mesh(nx: usize, ny: usize, nz: usize) -> Mesh {
        crate::testing::kuhn_box([nx, ny, nz], [nx as f64, ny as f64, nz as f64])
    }

    #[test]
    fn the_parallel_table_matches_the_serial_procedure() {
        // 要素を通し番号の順にたどって逐次に積んだ表と 1 件もずれない。組を極端に小さく
        // した場合（振り分けの組が数千個）から既定の大きさまで
        let mesh = box_mesh(14, 9, 7);
        let n = mesh.nodes.len();
        let mut expected: Vec<Vec<u32>> = vec![Vec::new(); n];
        for e in mesh.iter_solids() {
            for &node in e.conn {
                expected[node as usize].push(e.index as u32);
            }
        }
        for per_bucket in [1, 7, 64, ITEMS_PER_BUCKET] {
            let table = node_elements_with(&mesh, per_bucket);
            assert_eq!(table.len(), n);
            for (node, list) in expected.iter().enumerate() {
                assert_eq!(
                    table.of(node),
                    &list[..],
                    "組の目安 {per_bucket}: 節点 {node}"
                );
            }
        }
    }

    #[test]
    fn node_element_lists_are_sorted_and_complete() {
        let mesh = box_mesh(2, 2, 2);
        let adjacency = build_node_elements(&mesh);
        assert_eq!(adjacency.len(), mesh.nodes.len());
        let references: usize = (0..adjacency.len()).map(|i| adjacency.of(i).len()).sum();
        assert_eq!(references, mesh.n_solid_elements() * 4);
        for node in 0..adjacency.len() {
            let list = adjacency.of(node);
            assert!(!list.is_empty(), "節点 {node} がどの要素にも属していません");
            assert!(list.windows(2).all(|w| w[0] < w[1]), "昇順でない: {list:?}");
        }
        // 逆向きにも整合している
        for e in mesh.iter_solids() {
            for &node in e.conn {
                assert!(adjacency.of(node as usize).contains(&(e.index as u32)));
            }
        }
    }
}
