# -*- coding: utf-8 -*-
"""文档装载与页图渲染。

对应 spec FR-1，落实 DA-3（内容 MD5 去重）、DA-4（RGBA / 调色板模式归一）、
DA-5（webp 支持）。把 PDF 与图片统一转换为「页图序列」，供 table_parser 消费。

关键设计：
  长边归一  百炼视觉模型按图像分辨率计 image_tokens，长边不统一会导致同一份
            文档在不同 dpi 下成本不可比。统一归一到 [min_long_edge, max_long_edge]
            区间后，token 消耗与识别精度都变成可控变量。
  行带切块  长宽比过大的页面（如整页扫描的长表）单次输入会被压缩到不可读，
            按行带切块并保留重叠，避免表格行被切断在块边界上。
  三级缓存  缓存键为 (文件MD5, 渲染参数哈希, 页号, 块号)，重复运行零渲染成本。
"""

import hashlib
import os
from dataclasses import dataclass
from io import BytesIO
from typing import List

import pymupdf
from PIL import Image

CHUNK_READ_SIZE = 1024 * 1024

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")

# 页面主体文字的阅读方向（PyMuPDF 屏幕坐标系，y 向下）到「把页图转正所需旋转角」的映射。
# 实测 071.pdf：1530 个文本 span 中 1521 个 dir=(0,-1)，即文字在屏幕上自下而上阅读
# （GB 标准的横排表竖放在竖版页上），此时把页图顺时针转 90 度（PIL 的 ROTATE_270）
# 才能正立。旋转页对 VLM 是灾难：实测同一行取数请求，旋转页取回 Zr/Mo/Sn 全为破折号，
# 正立页则与人工放大核对的结果一致。
_DIRECTION_ROTATION = {
    (1.0, 0.0): 0,
    (0.0, -1.0): 270,
    (-1.0, 0.0): 180,
    (0.0, 1.0): 90,
}

_TRANSPOSE_OPS = {
    90: Image.ROTATE_90,
    180: Image.ROTATE_180,
    270: Image.ROTATE_270,
}

# 方向判定的最小样本量与最小占比：样本太少或方向不集中时不做旋转，
# 宁可保持原样也不按噪声猜测（不做兜底）
_ORIENTATION_MIN_SPANS = 20
_ORIENTATION_MIN_SHARE = 0.7


def detect_pdf_orientation(page):
    """按文本行方向判定页面是否需要旋转回正立，返回 0/90/180/270。

    只依赖文本矩阵的方向向量，不依赖文本内容，因此 DA-6 那种
    「CMap 损坏、抽出来是乱码」的文本层同样可用：字形错了，方向还在。
    无文本层或方向不集中时返回 0，表示保持原样。
    """
    counts = {}
    total = 0
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            weight = len(line.get("spans", [])) or 1
            direction = tuple(round(v, 2) for v in line.get("dir", (1.0, 0.0)))
            counts[direction] = counts.get(direction, 0) + weight
            total += weight

    if total < _ORIENTATION_MIN_SPANS:
        return 0
    direction, weight = max(counts.items(), key=lambda item: item[1])
    if weight / float(total) < _ORIENTATION_MIN_SHARE:
        return 0
    return _DIRECTION_ROTATION.get(direction, 0)


class DocLoadError(ValueError):
    """文件无法装载或渲染。"""


@dataclass
class PageImage:
    """一张页图（或页图的一个行带切块）。"""

    file_name: str
    file_md5: str
    page: int
    path: str
    width: int
    height: int
    tile_index: int = 0
    tile_total: int = 1
    source_width: int = 0
    source_height: int = 0
    # 该页为转正而施加的旋转角（0/90/180/270），0 表示未旋转
    orientation: int = 0
    # 渲染身份：渲染参数指纹 + 旋转角。下游缓存键必须带上它，
    # 否则旋转策略变更后仍会重放到旧页图上的旧识别结果
    render_key: str = ""

    @property
    def is_tiled(self):
        return self.tile_total > 1

    @property
    def long_edge(self):
        return max(self.width, self.height)

    @property
    def pixels(self):
        return self.width * self.height

    def describe(self):
        tile = "" if not self.is_tiled else " 块%d/%d" % (self.tile_index + 1, self.tile_total)
        rotated = "" if not self.orientation else " 旋转%d度转正" % self.orientation
        return "%s p%d%s %dx%d（原始 %dx%d）%s" % (
            self.file_name, self.page, tile,
            self.width, self.height, self.source_width, self.source_height, rotated,
        )


def file_md5(path):
    """分块计算文件内容 MD5，用于 DA-3 去重与缓存键。"""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_READ_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _params_fingerprint(dpi, min_long_edge, max_long_edge, max_pixels,
                        aspect_threshold, overlap_ratio):
    """把渲染参数压成短哈希，作为缓存子目录名。参数变了缓存自然失效。"""
    raw = "%d|%d|%d|%d|%s|%s" % (dpi, min_long_edge, max_long_edge, max_pixels,
                                 aspect_threshold, overlap_ratio)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]


def make_render_key(params_fingerprint, orientation):
    """渲染身份 = 渲染参数指纹 + 旋转角。

    旋转角必须进身份：同一份 PDF 在旋转策略变更前后渲染出的页图内容不同，
    而页号与块号不变，若不进身份，下游缓存会把旧页图上的识别结果重放到新页图上。
    """
    raw = "%s|o%d" % (params_fingerprint, orientation)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]


def to_rgb(image):
    """把任意模式的图像归一为 RGB，透明区域合成到白底（DA-4）。

    RGBA / LA 以及带透明色的调色板图像若直接 convert("RGB")，
    透明像素会变成黑色，在表格上表现为大片黑块，因此必须先贴白底。
    """
    if image.mode == "RGB":
        return image

    needs_alpha = image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    )
    if needs_alpha:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        return background

    return image.convert("RGB")


def fit_long_edge(image, min_long_edge, max_long_edge):
    """把长边归一到 [min_long_edge, max_long_edge]，返回 (图像, 是否发生缩放)。

    已经在区间内的图像不缩放，避免无谓的重采样损失。
    """
    width, height = image.size
    long_edge = max(width, height)

    if long_edge > max_long_edge:
        scale = max_long_edge / float(long_edge)
        resample = Image.LANCZOS
    elif long_edge < min_long_edge:
        scale = min_long_edge / float(long_edge)
        resample = Image.BICUBIC
    else:
        return image, False

    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return image.resize(new_size, resample), True


def fit_pixel_budget(image, max_pixels):
    """把像素量压到 max_pixels 以内，返回 (图像, 是否发生缩放)。

    Phase 0 实测：qwen3-vl-plus 的 image_tokens 按 32x32 像素折 1 token，
    且在 2496 token（约 2.56MP）处硬封顶。超出封顶后服务端会自行降采样，
    token 照付满额而细节丢失，因此必须由本项目用 LANCZOS 主动压到封顶以下，
    把降采样质量掌握在自己手里。
    """
    width, height = image.size
    pixels = width * height
    if pixels <= max_pixels:
        return image, False

    scale = (max_pixels / float(pixels)) ** 0.5
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return image.resize(new_size, Image.LANCZOS), True


def normalize_resolution(image, min_long_edge, max_long_edge, max_pixels):
    """先归一长边，再压像素预算。返回 (图像, 长边是否缩放, 像素是否缩放)。

    顺序不可颠倒：长边归一可能把小图放大，放大后仍需受像素预算约束。
    """
    fitted, edge_scaled = fit_long_edge(image, min_long_edge, max_long_edge)
    fitted, pixel_scaled = fit_pixel_budget(fitted, max_pixels)
    return fitted, edge_scaled, pixel_scaled


def compute_tiles(width, height, aspect_threshold, overlap_ratio):
    """按行带切块，返回 [(top, bottom)] 列表。

    只有长宽比超过阈值的页面才切块。每块高度取 width * aspect_threshold，
    使单块长宽比刚好落在阈值内；块间按 overlap_ratio 重叠，避免表格行被切断。
    """
    if width <= 0 or height <= 0:
        raise DocLoadError("非法的页图尺寸: %dx%d" % (width, height))

    if height / float(width) <= aspect_threshold:
        return [(0, height)]

    band_height = max(1, int(round(width * aspect_threshold)))
    overlap = int(round(band_height * overlap_ratio))
    step = band_height - overlap
    if step <= 0:
        raise DocLoadError(
            "切块步长非法: band_height=%d overlap=%d（overlap_ratio=%s 过大）"
            % (band_height, overlap, overlap_ratio)
        )

    bands = []
    top = 0
    while top < height:
        bottom = min(height, top + band_height)
        bands.append((top, bottom))
        if bottom >= height:
            break
        top += step
    return bands


def _render_pdf_pages(path, dpi):
    """用 PyMuPDF 逐页渲染 PDF 为 RGB 位图，并按文本方向转正。

    返回 [(页号, 正立后的 RGB 图像, 旋转角)]。转正在渲染后立即做，使下游
    所有阶段（勘察、取数、视觉作答）拿到的都是正立页图。
    """
    pages = []
    with pymupdf.open(path) as document:
        if document.page_count == 0:
            raise DocLoadError("PDF 无页面: %s" % path)
        for index, page in enumerate(document):
            orientation = detect_pdf_orientation(page)
            pixmap = page.get_pixmap(dpi=dpi, alpha=False)
            image = to_rgb(Image.open(BytesIO(pixmap.tobytes("png"))))
            if orientation:
                image = image.transpose(_TRANSPOSE_OPS[orientation])
            pages.append((index + 1, image, orientation))
    return pages


def _load_image_file(path):
    """装载单张图片文件并归一为 RGB（DA-4 / DA-5）。"""
    ext = os.path.splitext(path)[1].lower()
    if ext not in IMAGE_EXTENSIONS:
        raise DocLoadError("不支持的图片格式 %r: %s" % (ext, path))
    with Image.open(path) as image:
        image.load()
        return to_rgb(image)


def load_document(path, config, cache_dir=None):
    """把单个 PDF 或图片文件装载为 PageImage 列表。

    cache_dir 为 None 时不落盘缓存，直接在内存中处理并返回临时路径为空的
    PageImage；正常流水线应传入 config.path("paths.page_image_cache")。
    """
    if not os.path.isfile(path):
        raise DocLoadError("文件不存在: %s" % path)

    render = config.section("render")
    dpi = render["dpi"]
    min_edge = render["min_long_edge"]
    max_edge = render["max_long_edge"]
    max_pixels = render["max_pixels"]
    aspect = render["tile_aspect_threshold"]
    overlap = render["tile_overlap_ratio"]

    digest = file_md5(path)
    ext = os.path.splitext(path)[1].lower()
    file_name = os.path.basename(path)

    if cache_dir:
        target_dir = os.path.join(cache_dir, digest,
                                  _params_fingerprint(dpi, min_edge, max_edge,
                                                      max_pixels, aspect, overlap))
        os.makedirs(target_dir, exist_ok=True)
    else:
        target_dir = None

    params_fingerprint = _params_fingerprint(dpi, min_edge, max_edge,
                                             max_pixels, aspect, overlap)

    if ext == ".pdf":
        source_pages = _render_pdf_pages(path, dpi)
    elif ext in IMAGE_EXTENSIONS:
        # 图片文件没有文本矩阵可判方向，保持原样；扫描件的旋转检测见 spec OQ-15
        source_pages = [(1, _load_image_file(path), 0)]
    else:
        raise DocLoadError(
            "不支持的文件类型 %r: %s（仅支持 pdf 与 %s）" % (ext, path, list(IMAGE_EXTENSIONS))
        )

    results = []
    for page_number, image, orientation in source_pages:
        source_width, source_height = image.size
        render_key = make_render_key(params_fingerprint, orientation)
        fitted, _, _ = normalize_resolution(image, min_edge, max_edge, max_pixels)
        width, height = fitted.size
        bands = compute_tiles(width, height, aspect, overlap)
        tile_total = len(bands)

        for tile_index, (top, bottom) in enumerate(bands):
            region = fitted if tile_total == 1 else fitted.crop((0, top, width, bottom))

            if target_dir:
                out_path = os.path.join(
                    target_dir, "p%03d_t%d_o%d.png" % (page_number, tile_index, orientation)
                )
                # 缓存命中判据：文件存在且尺寸一致，避免参数变更后读到旧图
                if os.path.exists(out_path):
                    with Image.open(out_path) as cached:
                        if cached.size == region.size:
                            results.append(PageImage(
                                file_name=file_name, file_md5=digest, page=page_number,
                                path=out_path, width=region.size[0], height=region.size[1],
                                tile_index=tile_index, tile_total=tile_total,
                                source_width=source_width, source_height=source_height,
                                orientation=orientation, render_key=render_key,
                            ))
                            continue
                region.save(out_path, format="PNG")
            else:
                out_path = ""

            results.append(PageImage(
                file_name=file_name, file_md5=digest, page=page_number,
                path=out_path, width=region.size[0], height=region.size[1],
                tile_index=tile_index, tile_total=tile_total,
                source_width=source_width, source_height=source_height,
                orientation=orientation, render_key=render_key,
            ))

    if not results:
        raise DocLoadError("未产出任何页图: %s" % path)
    return results


def load_document_to_memory(path, config):
    """不落盘、直接返回 [(page, tile_index, tile_total, PIL.Image)]，供分辨率上限探测使用。"""
    render = config.section("render")
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        source_pages = _render_pdf_pages(path, render["dpi"])
    elif ext in IMAGE_EXTENSIONS:
        source_pages = [(1, _load_image_file(path))]
    else:
        raise DocLoadError("不支持的文件类型 %r: %s" % (ext, path))

    out = []
    for page_number, image, _orientation in source_pages:
        fitted, _, _ = normalize_resolution(image, render["min_long_edge"],
                                            render["max_long_edge"], render["max_pixels"])
        width, height = fitted.size
        bands = compute_tiles(width, height, render["tile_aspect_threshold"],
                              render["tile_overlap_ratio"])
        for tile_index, (top, bottom) in enumerate(bands):
            region = fitted if len(bands) == 1 else fitted.crop((0, top, width, bottom))
            out.append((page_number, tile_index, len(bands), region))
    return out


def summarize(pages):
    """汇总一组 PageImage 的分辨率统计，供 Phase 0 校准报表使用。"""
    if not pages:
        return {}
    pixels = [p.pixels for p in pages]
    long_edges = [p.long_edge for p in pages]
    return {
        "page_images": len(pages),
        "tiled": sum(1 for p in pages if p.is_tiled),
        "pixels_min": min(pixels),
        "pixels_median": sorted(pixels)[len(pixels) // 2],
        "pixels_max": max(pixels),
        "long_edge_min": min(long_edges),
        "long_edge_max": max(long_edges),
    }
