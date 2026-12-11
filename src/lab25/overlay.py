"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    px1 = max(0, min(img_w, int(round(x1 * img_w / 1000.0))))
    py1 = max(0, min(img_h, int(round(y1 * img_h / 1000.0))))
    px2 = max(0, min(img_w, int(round(x2 * img_w / 1000.0))))
    py2 = max(0, min(img_h, int(round(y2 * img_h / 1000.0))))
    return [px1, py1, px2, py2]


def _load_font(size: int):
    """Load default font at the requested size when Pillow supports it."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_labeled_box(
    draw: ImageDraw.ImageDraw,
    box,
    img_w: int,
    img_h: int,
    color: tuple[int, int, int],
    label: str,
    line_w: int,
    font,
) -> None:
    """Draw a bounding box and its corner label tag if box is present."""
    if box is None or len(box) != 4:
        return
    px1, py1, px2, py2 = norm1000_to_pixels(box, img_w, img_h)
    rx1 = max(0, min(img_w - 1, min(px1, px2)))
    ry1 = max(0, min(img_h - 1, min(py1, py2)))
    rx2 = max(rx1, min(img_w - 1, max(px1, px2)))
    ry2 = max(ry1, min(img_h - 1, max(py1, py2)))
    draw.rectangle([rx1, ry1, rx2, ry2], outline=color, width=line_w)

    pad = 3
    tb = draw.textbbox((0, 0), label, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tag_w = tw + 2 * pad
    tag_h = th + 2 * pad
    ty1 = ry1 - tag_h if ry1 >= tag_h else ry1
    tx1 = min(rx1, max(0, img_w - tag_w))
    draw.rectangle([tx1, ty1, min(img_w - 1, tx1 + tag_w), min(img_h - 1, ty1 + tag_h)], fill=color)
    draw.text((tx1 + pad - tb[0], ty1 + pad - tb[1]), label, fill=(255, 255, 255), font=font)


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
    img_w, img_h = im.size
    draw = ImageDraw.Draw(im)
    min_dim = min(img_w, img_h)
    line_w = max(3, int(round(min_dim / 150.0)))
    font = _load_font(max(12, int(round(min_dim / 35.0))))

    _draw_labeled_box(draw, gold_box, img_w, img_h, GOLD_COLOR, "GOLD", line_w, font)
    _draw_labeled_box(draw, pred_box, img_w, img_h, PRED_COLOR, "PRED", line_w, font)

    if caption:
        pad = 4
        tb = draw.textbbox((0, 0), caption, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        draw.rectangle([0, 0, min(img_w - 1, tw + 2 * pad), min(img_h - 1, th + 2 * pad)], fill=(0, 0, 0))
        draw.text((pad - tb[0], pad - tb[1]), caption, fill=(255, 255, 255), font=font)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, format="PNG")
    return out
