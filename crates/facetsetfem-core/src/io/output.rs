//! 書き出すファイルの作成と、そのときのエラー（SPEC §5.5）。
//!
//! 「作れない」「途中で書けなくなった」の説明と直し方は形式に依らず同じなので、ここにだけ書く。
//! `what` は書き出すものの名前で、（英語, 日本語）の組。日本語は後ろに「を」が続く形で渡す。

use crate::error::{FacetSetFemError, Result};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// ファイルを作り、中身を `body` に書かせる。
pub(crate) fn write_file(
    path: &Path,
    what: (&str, &str),
    body: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> Result<()> {
    let mut w = BufWriter::new(create_file(path, what)?);
    body(&mut w)
        .and_then(|()| w.flush())
        .map_err(|e| write_error(path, what, e))
}

/// ファイルを作る。
pub(crate) fn create_file(path: &Path, what: (&str, &str)) -> Result<File> {
    File::create(path).map_err(|e| {
        let (en, ja) = what;
        FacetSetFemError::io(
            path,
            crate::tr!("Cannot create the {en}", "{ja}を作成できません"),
            e,
        )
        .with_hint(crate::tr!(
            "Check that the output directory exists and that you have write permission",
            "出力先のディレクトリが存在し、書き込み権限があるかを確認してください"
        ))
    })
}

/// 書いている途中のエラー。
pub(crate) fn write_error(path: &Path, what: (&str, &str), e: io::Error) -> FacetSetFemError {
    let (en, ja) = what;
    FacetSetFemError::io(
        path,
        crate::tr!("Failed to write the {en}", "{ja}を書き込めませんでした"),
        e,
    )
    .with_hint(crate::tr!(
        "Check the free disk space",
        "ディスクの空き容量を確認してください"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_writer_says_which_file_and_how_to_fix_it() {
        // 収束履歴の CSV だけ直し方を言わなかった
        let path = Path::new("無いディレクトリ/x.csv");
        let e = crate::post::write_convergence_csv(path, &[1.0]).unwrap_err();
        assert!(e.message().contains("収束履歴 CSV"), "{e}");
        assert!(e.to_string().contains("x.csv"), "{e}");
        assert!(e.to_string().contains("書き込み権限"), "{e}");
    }
}
