//! GPU のテストの入口。GPU が無い環境でだけ飛ばす。
//!
//! 飛ばすのは、**そもそも GPU で解けない機械のときだけ**（ドライバ・NVRTC・倍精度の使える
//! GPU のどれかが無い）。GPU があるのに初期化に失敗したら、それは本物の不具合なので落とす。
//! 以前は初期化の失敗をすべて飛ばしていて、カーネルがコンパイルできなくなっても
//! 全部のテストが通ってしまった。

use facetsetfem_cuda::CudaBackend;

/// GPU 0 のバックエンド。GPU で解けない機械なら `None`（テストは黙って通す）。
pub fn gpu() -> Option<CudaBackend> {
    let reason = if !facetsetfem_cuda::driver_present() {
        Some("CUDA のドライバが無い")
    } else if !facetsetfem_cuda::nvrtc_present() {
        Some("NVRTC（CUDA Toolkit）が無い")
    } else {
        match facetsetfem_cuda::probe_devices().into_iter().next() {
            None => Some("GPU が無い"),
            Some(Ok(info)) if !info.supports_f64() => Some("GPU 0 で倍精度が使えない"),
            Some(_) => None,
        }
    };
    if let Some(reason) = reason {
        eprintln!("{reason}ので飛ばします");
        return None;
    }
    Some(CudaBackend::new(0).expect("GPU があるのに初期化できません"))
}

/// [`gpu`] の結果を取り出す。`None` ならテストをそこで終える。
#[macro_export]
macro_rules! gpu_or_skip {
    () => {
        match $crate::gpu::gpu() {
            Some(b) => b,
            None => return,
        }
    };
}
