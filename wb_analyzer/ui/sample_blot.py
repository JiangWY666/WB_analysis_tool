"""内置 16 位示例 WB 双膜生成器：无需外部文件即可体验完整的定量与双膜归一化流程。"""

from __future__ import annotations

import numpy as np

from ..imageio import BlotImage, blot_from_array

DEMO_LC_TITLE = "示例_Actin_内参"
DEMO_TARGET_TITLE = "示例_目标蛋白"

_HEIGHT = 260
_WIDTH = 680


def _synthesize_blot(
    depths: list[float], *, seed: int, center_y: float = 130.0
) -> BlotImage:
    """合成贴近真实化学发光/胶片曝光特征的 16 位 6 泳道 WB 膜。"""
    yy = np.arange(_HEIGHT, dtype=float)
    xx = np.arange(_WIDTH, dtype=float)

    # 轻微平滑背景照明起伏 + 胶片颗粒噪声，保持清晰背景与足够留白
    bg_grad = 320.0 * np.sin(xx[None, :] / 190.0) + 220.0 * np.cos(yy[:, None] / 95.0)
    rng = np.random.default_rng(seed)
    raw = np.full((_HEIGHT, _WIDTH), 58500.0, dtype=float) + bg_grad
    raw += rng.normal(0.0, 220.0, size=(_HEIGHT, _WIDTH))

    v_prof = np.exp(-0.5 * ((yy - center_y) / 10.5) ** 2)
    for index, depth in enumerate(depths):
        cx = 44.0 + index * 100.0 + 32.0
        # 严格的泳道间零串扰软边缘：确保剖面谷底干净、分隔线稳定落在泳道间隙
        u = np.abs(xx - cx) / 31.0
        h_prof = np.where(u < 1.0, np.power(np.clip(1.0 - u ** 4, 0.0, 1.0), 1.3), 0.0)
        # 微弱左右亮度衰减与泳道位置轻度漂移，更接近真实条带
        lane_shift = (index % 2 - 0.5) * 1.4
        v_lane = np.exp(-0.5 * ((yy - (center_y + lane_shift)) / 10.5) ** 2)
        band = float(depth) * (v_lane[:, None] * 0.85 + v_prof[:, None] * 0.15) * h_prof[None, :]
        raw -= band

    arr = np.clip(raw, 0.0, 65535.0).astype(np.uint16)
    return blot_from_array(arr, path=None)


def make_demo_blot_pair() -> tuple[tuple[str, BlotImage], tuple[str, BlotImage]]:
    """返回 ``((内参标题, 内参BlotImage), (目标标题, 目标BlotImage))``。

    内参 6 泳道强度近似均一（±6% 自然波动），目标蛋白呈现 1.0× / 1.8× / 0.55×
    生物学梯度，便于体验“双膜定量 → 归一化 → Fold Change”的完整链路。
    """
    lc_blot = _synthesize_blot(
        [26000.0, 25300.0, 27000.0, 26400.0, 25900.0, 26600.0],
        seed=202601,
    )
    target_blot = _synthesize_blot(
        [14600.0, 15100.0, 27200.0, 26400.0, 8100.0, 8600.0],
        seed=202602,
    )
    return (DEMO_LC_TITLE, lc_blot), (DEMO_TARGET_TITLE, target_blot)


__all__ = ["DEMO_LC_TITLE", "DEMO_TARGET_TITLE", "make_demo_blot_pair"]
