//! CUDA のエラーを `facetsetfem-core` のエラーに直す。
//!
//! CLAUDE.md 設計原則 6 に従い、「何が」「どこで」「どうすれば直るか」を残す。
//! ドライバのエラーコードだけでは何も分からないので、必ず何をしていたかの説明を添える。

use cudarc::driver::DriverError;
use cudarc::driver::sys::CUresult;
use facetsetfem_core::error::FacetSetFemError;

/// CUDA ドライバのエラーを、文脈つきの [`FacetSetFemError`] にする。
///
/// VRAM の不足だけは利用者の側で避けられるので、内部エラー（実装の不備）にはせず、
/// CPU で解く方法を添える。
pub(crate) fn cuda_error(what: impl std::fmt::Display, e: &DriverError) -> FacetSetFemError {
    let message = facetsetfem_core::tr!("{what} (CUDA: {e})", "{what}（CUDA: {e}）");
    if e.0 != CUresult::CUDA_ERROR_OUT_OF_MEMORY {
        return FacetSetFemError::internal(message);
    }
    FacetSetFemError::unsupported(message).with_hint(facetsetfem_core::tr!(
        "The GPU ran out of memory. Close other programs that use the GPU (nvidia-smi lists \
         them), or use backend: cpu_parallel, which needs main memory only and gives exactly \
         the same answer",
        "GPU のメモリ（VRAM）が足りません。GPU を使っているほかのプログラムを終了する\
         （nvidia-smi で一覧できます）か、backend: cpu_parallel を使ってください。\
         主記憶だけで解け、答えはまったく同じです"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use facetsetfem_core::error::ErrorKind;

    #[test]
    fn running_out_of_vram_is_not_an_internal_error() {
        // エラーの文面はドライバに問い合わせるので、ドライバのある機械でだけ確かめる
        if !crate::driver_present() {
            return;
        }
        let e = cuda_error("x", &DriverError(CUresult::CUDA_ERROR_OUT_OF_MEMORY));
        assert_eq!(e.kind(), ErrorKind::Unsupported);
        assert!(e.to_string().contains("cpu_parallel"), "{e}");
        let e = cuda_error("x", &DriverError(CUresult::CUDA_ERROR_INVALID_VALUE));
        assert_eq!(e.kind(), ErrorKind::Internal);
    }
}
