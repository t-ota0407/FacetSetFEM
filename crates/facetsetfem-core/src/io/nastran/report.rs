//! 読み込みの報告（SPEC §6.2 の「読み込みレポート」）。

use std::fmt;
use std::path::PathBuf;

/// 未対応カードの集計。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardCount {
    /// カード名
    pub name: String,
    /// 出現回数
    pub count: usize,
    /// 最初に現れた行番号
    pub first_line: usize,
}

/// 読み込みレポート（SPEC §6.2 の「読み込みレポート」に出す内容）。
#[derive(Debug, Clone, Default)]
pub struct ReadReport {
    /// 読み込んだファイル
    pub file: PathBuf,
    /// 読んだ物理行数
    pub lines: usize,
    /// 認識したカードごとの件数（カード名の昇順）
    pub card_counts: Vec<(String, usize)>,
    /// 未対応だったカードの集計
    pub unsupported: Vec<CardCount>,
    /// 警告（致命的ではないが利用者が知るべきこと）
    pub warnings: Vec<String>,
    /// 読み込んだファイル全体の SHA-256（16 進小文字。`sha256sum` と同じ値）
    ///
    /// **解いたメッシュそのもののハッシュ**として実行サマリに残す（SPEC §5.5）。
    /// ファイルから読んだときだけ入る（[`read_nastran_from`] では `None`）。
    pub sha256: Option<String>,
}

impl fmt::Display for ReadReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ja = crate::i18n::is_ja();
        let file = self.file.display();
        let lines = self.lines;
        if ja {
            writeln!(f, "読み込み: {file} （{lines} 行）")?;
        } else {
            writeln!(f, "Read: {file} ({lines} lines)")?;
        }
        for (name, count) in &self.card_counts {
            if ja {
                writeln!(f, "  {name:<8} {count} 件")?;
            } else {
                writeln!(f, "  {name:<8} {count}")?;
            }
        }
        for u in &self.unsupported {
            let (name, count, first) = (&u.name, u.count, u.first_line);
            if ja {
                writeln!(
                    f,
                    "  [未対応] {name} {count} 件（最初の出現: {first} 行目）"
                )?;
            } else {
                writeln!(
                    f,
                    "  [unsupported] {name} ×{count} (first seen at line {first})"
                )?;
            }
        }
        let head = if ja { "警告" } else { "warning" };
        for w in &self.warnings {
            writeln!(f, "  [{head}] {w}")?;
        }
        Ok(())
    }
}
