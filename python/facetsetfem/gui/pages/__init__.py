"""プロパティパネルの各ページ（SPEC §6.1 / §6.2）。

モデルツリーで選んだ項目に応じて、メインウィンドウの右側にどれか 1 つが出る。
どのページも状態は持たず、[`Session`] を読み書きするだけ（**GUI にロジックは置かない**。
SPEC §7）。描画や Undo の記録はメインウィンドウに頼む。
"""

from .electrode import ElectrodePage
from .mesh import MeshPage
from .region import RegionPage
from .result import ResultPage
from .solver import SolverPage

__all__ = ["ElectrodePage", "MeshPage", "RegionPage", "ResultPage", "SolverPage"]
