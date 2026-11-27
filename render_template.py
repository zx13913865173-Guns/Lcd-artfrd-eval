"""固定渲染模板与四配置渲染（对应论文 Section 3 的渲染控制协议）。

为保证配置间唯一变化因素是**元素位置与尺寸**，所有配置共享同一模板：
相同调色板、字体族、纹理与渲染引擎（论文 Section 3）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 固定模板参数（改动会破坏渲染控制协议）
TEMPLATE = {
    "palette": [(245, 245, 245), (30, 30, 30), (200, 60, 60),
                (60, 120, 200), (240, 200, 80), (80, 160, 110)],
    "background": (255, 255, 255),
    "font_family": "DejaVuSans",
    "texture": "flat",
    "engine": "pillow",
    "border_width": 2,
}

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


@dataclass
class RenderTemplate:
    canvas_size: tuple = (1024, 768)
    template: dict = None

    def __post_init__(self):
        self.template = dict(TEMPLATE) if self.template is None else self.template

    def _font(self, size: int = 18):
        for path in _FONT_CANDIDATES:
            if os.path.exists(path):
                try:
                    return ImageFont.truetype(path, size)
                except OSError:
                    continue
        return ImageFont.load_default()


def render_layout(boxes: np.ndarray, canvas_size: tuple = (1024, 768),
                  template: dict = None, content_seed: int = 0) -> Image.Image:
    """按固定模板渲染单个布局，返回 PIL 图像。

    参数
    ----
    boxes : (N, 4) 归一化框 (x, y, w, h)，左上角原点。
    canvas_size : (W, H)。
    template : 模板参数，默认 TEMPLATE。
    content_seed : 决定填充内容的随机种子；同一画布跨配置必须传同一 seed，
                   以保证内容一致、只有布局不同。
    """
    tmpl = TEMPLATE if template is None else template
    W, H = canvas_size
    img = Image.new("RGB", (W, H), tmpl["background"])
    draw = ImageDraw.Draw(img)
    font = RenderTemplate(canvas_size)._font(18)
    rng = np.random.default_rng(content_seed)

    for i, (x, y, w, h) in enumerate(boxes):
        x0, y0 = x * W, y * H
        x1, y1 = (x + w) * W, (y + h) * H
        color = tmpl["palette"][i % len(tmpl["palette"])]
        draw.rectangle([x0, y0, x1, y1], outline=color,
                       width=tmpl["border_width"])
        # 固定文本内容（内容不随配置变化，只随画布变化）
        label = f"T{rng.integers(0, 10)}"
        draw.text((x0 + 4, y0 + 4), label, fill=color, font=font)
    return img


def render_configs(layouts: Sequence, out_dir: str,
                   canvas_size: tuple = (1024, 768)) -> list:
    """批量渲染多配置布局，落盘并返回 (image, meta) 列表。

    同一 canvas_id 的所有配置使用同一 content_seed，落实“同画布配对”与
    “仅布局变化”的约束。
    """
    os.makedirs(out_dir, exist_ok=True)
    rendered = []
    for layout in layouts:
        img = render_layout(layout.boxes, canvas_size, TEMPLATE,
                            content_seed=layout.canvas_id)
        fname = f"canvas{layout.canvas_id:04d}_{layout.config}.png"
        path = os.path.join(out_dir, fname)
        img.save(path)
        rendered.append((path, {"canvas_id": layout.canvas_id,
                                "config": layout.config}))
    return rendered
