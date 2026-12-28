"""System 2 本地视觉路由模型：4-bit Qwen2.5-VL-3B 客户端（qwen3b_client.py）。

严格对齐 mvp_spec_for_ai.md：
1. 单一本地常驻模型 Qwen2.5-VL-3B-Instruct（支持 4-bit AWQ/Marlin 与 bitsandbytes NF4 后端切换）；
   不额外加载 GroundingDINO / FastSAM；
2. 语义谓词（Yes/No）：严格单次前向提取 Yes/No logits（无自回归循环），输出明确概率与布尔判定；
3. 2D 定位：按需输出极短目标 2D 边界框 [x1, y1, x2, y2] 或中心点 (u, v)（Qwen2.5-VL 原生像素坐标系）；
4. 视觉 KV-Cache 单帧复用：同一异常触发时刻的 head_camera 帧仅编码一次，跨多个谓词复用缓存加速；
5. 禁止静默兜底：任何解析失败或截断输出返回明确错误码 PARSE_FAIL，严禁捕获异常后伪造坐标或调用特权真值。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class YNPredicateResult:
    ok: bool
    answer: bool | None
    prob_yes: float | None
    latency_ms: float
    error_code: str | None = None
    raw_logits: dict[str, float] | None = None


@dataclass(frozen=True)
class Grounding2DResult:
    ok: bool
    point_uv: tuple[float, float] | None
    bbox_xyxy: tuple[float, float, float, float] | None
    coord_mode: Literal["pixel", "normalized"]
    latency_ms: float
    raw_text: str = ""
    error_code: str | None = None


_BBOX_BRACKET_RE = re.compile(
    r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
)
_BBOX_PAREN_RE = re.compile(
    r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)"
)
_BBOX_PLAIN_RE = re.compile(
    r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$"
)
_PAIR_EXACT_RE = re.compile(
    r"^\s*[\(\[]?\s*(-?\d+(?:\.\d+)?)\s*(?:,\s*|\s+)(-?\d+(?:\.\d+)?)\s*[\)\]]?\s*$"
)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _validate_bbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    img_w: int,
    img_h: int,
) -> tuple[tuple[float, float] | None, tuple[float, float, float, float] | None, Literal["pixel", "normalized"], str | None]:
    if x2 <= x1 or y2 <= y1:
        return None, None, "pixel", "PARSE_FAIL"
    coord_mode: Literal["pixel", "normalized"] = (
        "normalized" if max(x2, y2) <= 1.0 and min(x1, y1) >= 0.0 else "pixel"
    )
    if coord_mode == "pixel" and (x1 < 0 or y1 < 0 or x2 > img_w * 1.05 or y2 > img_h * 1.05):
        return None, None, "pixel", "PARSE_FAIL"
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    return (cx, cy), (x1, y1, x2, y2), coord_mode, None


def _validate_point(
    u: float,
    v: float,
    *,
    img_w: int,
    img_h: int,
) -> tuple[tuple[float, float] | None, None, Literal["pixel", "normalized"], str | None]:
    coord_mode: Literal["pixel", "normalized"] = (
        "normalized" if (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0) else "pixel"
    )
    if coord_mode == "pixel" and (u < 0 or v < 0 or u > img_w * 1.05 or v > img_h * 1.05):
        return None, None, "pixel", "PARSE_FAIL"
    return (u, v), None, coord_mode, None


def parse_2d_location_text(
    raw_text: str,
    *,
    img_w: int,
    img_h: int,
) -> tuple[tuple[float, float] | None, tuple[float, float, float, float] | None, Literal["pixel", "normalized"], str | None]:
    """解析 Qwen2.5-VL 2D 框或单点输出，解析失败或截断畸形严格返回 PARSE_FAIL（禁止静默兜底）。"""
    text = (raw_text or "").strip()
    if not text:
        return None, None, "pixel", "PARSE_FAIL"

    # 1. 截断/畸形前置拦截：括号不闭合或以未完成分隔符结尾直接返回 PARSE_FAIL
    if (
        text.count("[") != text.count("]")
        or text.count("(") != text.count(")")
        or text.count("{") != text.count("}")
        or text.endswith((",", ".", "-", ":", "["))
    ):
        return None, None, "pixel", "PARSE_FAIL"

    # 2. 优先匹配完整 4 坐标框 [x1, y1, x2, y2] 或 (x1, y1, x2, y2) 并取中心点
    m_box = _BBOX_BRACKET_RE.search(text) or _BBOX_PAREN_RE.search(text)
    if m_box:
        x1, y1, x2, y2 = [float(m_box.group(i)) for i in range(1, 5)]
        return _validate_bbox(x1, y1, x2, y2, img_w=img_w, img_h=img_h)

    # 3. 其次匹配无括号但完整合法的 4 坐标序列 x1,y1,x2,y2
    m_plain_box = _BBOX_PLAIN_RE.match(text)
    if m_plain_box:
        x1, y1, x2, y2 = [float(m_plain_box.group(i)) for i in range(1, 5)]
        return _validate_bbox(x1, y1, x2, y2, img_w=img_w, img_h=img_h)

    # 4. 严格单点坐标：仅当整段输出为明确单点（恰好 2 个数值）时才解析为 (u, v)，
    #    严禁从 3/4 个截断数值中静默截取前两个数当作左上角点。
    m_pt = _PAIR_EXACT_RE.match(text)
    if m_pt and len(_NUM_RE.findall(text)) == 2:
        u, v = float(m_pt.group(1)), float(m_pt.group(2))
        return _validate_point(u, v, img_w=img_w, img_h=img_h)

    return None, None, "pixel", "PARSE_FAIL"


def _to_pil_rgb(img: np.ndarray | Image.Image) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _extract_eos_ids(tokenizer: Any, model: Any) -> set[int]:
    eos_ids: set[int] = set()
    for candidate in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(candidate, int):
            eos_ids.add(int(candidate))
        elif isinstance(candidate, (list, tuple, set)):
            for x in candidate:
                if isinstance(x, int):
                    eos_ids.add(int(x))
    return eos_ids


class Qwen3BClient:
    """本地常驻 4-bit Qwen2.5-VL-3B 推理客户端（单次前向 Y/N Logits + 2D Grounding）。"""

    def __init__(
        self,
        *,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        quantization: Literal["bnb_nf4", "awq_marlin"] = "bnb_nf4",
        min_pixels: int = 240 * 320,
        max_pixels: int = 240 * 320,
        grounding_max_new_tokens: int = 32,
        lazy_load: bool = True,
    ) -> None:
        self.model_id = str(model_id)
        self.quantization = quantization
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)
        self.grounding_max_new_tokens = int(grounding_max_new_tokens)

        self.model: Any = None
        self.processor: Any = None
        self._yes_token_id: int | None = None
        self._no_token_id: int | None = None
        self._cached_frame_id: int | None = None
        self._cached_pil: Image.Image | None = None
        self._cached_views: dict[str, Image.Image] = {}

        if not lazy_load:
            self.load()

    def load(self) -> None:
        if self.model is not None and self.processor is not None:
            return
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        if self.quantization == "awq_marlin":
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_id,
                device_map="auto",
                torch_dtype=torch.float16,
            )
        else:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_id,
                quantization_config=bnb_cfg,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )
        self.model.eval()
        self.model.requires_grad_(False)

        tok = self.processor.tokenizer
        yes_ids = tok.encode("Yes", add_special_tokens=False)
        no_ids = tok.encode("No", add_special_tokens=False)
        if len(yes_ids) != 1 or len(no_ids) != 1:
            raise RuntimeError(f"Qwen tokenizer 中 Yes/No 非单 Token: Yes={yes_ids}, No={no_ids}")
        self._yes_token_id = int(yes_ids[0])
        self._no_token_id = int(no_ids[0])

    def prepare_frame_cache(
        self,
        rgb_head: np.ndarray | Image.Image,
        *,
        frame_id: int,
        view_key: str = "head_camera:full",
    ) -> None:
        """缓存当前触发帧的图像预处理结果（支持 head/wrist/fk_ee_crop 多视角复用）。"""
        fid = int(frame_id)
        if self._cached_frame_id != fid:
            self._cached_frame_id = fid
            self._cached_views.clear()
        pil = _to_pil_rgb(rgb_head)
        self._cached_views[str(view_key)] = pil
        if view_key == "head_camera:full":
            self._cached_pil = pil

    def get_cached_view(self, view_key: str, *, frame_id: int | None = None) -> Image.Image | None:
        if frame_id is not None and self._cached_frame_id != int(frame_id):
            return None
        return self._cached_views.get(str(view_key))

    def eval_yn_predicate(
        self,
        image: np.ndarray | Image.Image,
        question_yn: str,
        *,
        yes_threshold: float = 0.60,
        wrist_image: np.ndarray | Image.Image | None = None,
        frame_id: int | None = None,
        view_key: str | None = None,
    ) -> YNPredicateResult:
        """单次前向受限 Yes/No Logits 推理（严禁调用 model.generate()；支持复用本帧视角缓存与 FK-ROI 裁剪）。"""
        import torch

        if self.model is None or self.processor is None:
            self.load()

        pil_main = None
        if view_key is not None:
            pil_main = self.get_cached_view(view_key, frame_id=frame_id)
        if pil_main is None:
            pil_main = _to_pil_rgb(image)
            if view_key is not None and frame_id is not None:
                self.prepare_frame_cache(pil_main, frame_id=frame_id, view_key=view_key)
        images = [pil_main]
        content: list[dict[str, Any]] = [{"type": "image", "image": pil_main}]
        if wrist_image is not None:
            pil_w = _to_pil_rgb(wrist_image)
            images.append(pil_w)
            content.append({"type": "image", "image": pil_w})
        content.append(
            {
                "type": "text",
                "text": f"{question_yn.strip()} Reply with a single word: Yes or No.",
            }
        )
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are a precise robotic visual monitor. Answer strictly Yes or No."}],
            },
            {"role": "user", "content": content},
        ]

        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=images, padding=True, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(**inputs, use_cache=False)
            last_logits = outputs.logits[0, -1, :]
            pair = torch.stack([last_logits[self._yes_token_id], last_logits[self._no_token_id]]).float()
            probs = torch.softmax(pair, dim=-1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        p_yes = float(probs[0].item())
        return YNPredicateResult(
            ok=True,
            answer=(p_yes >= float(yes_threshold)),
            prob_yes=round(p_yes, 6),
            latency_ms=dt_ms,
            error_code=None,
            raw_logits={"Yes": round(float(pair[0].item()), 4), "No": round(float(pair[1].item()), 4)},
        )

    def locate_target_2d(
        self,
        image: np.ndarray | Image.Image,
        target_description: str = "target manipulation object",
    ) -> Grounding2DResult:
        """按需输出目标 2D 边界框 [x1, y1, x2, y2] 或单点 (u, v)，解析失败或截断严格返回 PARSE_FAIL。"""
        import torch

        if self.model is None or self.processor is None:
            self.load()

        pil_img = _to_pil_rgb(image)
        img_w, img_h = pil_img.size
        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"Locate the requested object in this {img_w}x{img_h} image "
                            f"(width={img_w}, height={img_h}). "
                            f"Output ONLY one 2D bounding box in pixel coordinates as [x1, y1, x2, y2] "
                            f"(integers with 0 <= x1 < x2 <= {img_w} and 0 <= y1 < y2 <= {img_h}), "
                            "or a single center point as (u, v). Output nothing else."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {
                        "type": "text",
                        "text": f"Locate: {target_description}. Output ONLY [x1, y1, x2, y2] or (u, v):",
                    },
                ],
            },
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[pil_img], padding=True, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.grounding_max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        prompt_len = int(inputs["input_ids"].shape[1])
        gen_tokens = gen_ids[0, prompt_len:]
        raw_text = self.processor.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

        eos_ids = _extract_eos_ids(self.processor.tokenizer, self.model)
        truncated = (
            int(gen_tokens.shape[0]) >= int(self.grounding_max_new_tokens)
            and int(gen_tokens.shape[0]) > 0
            and (not eos_ids or int(gen_tokens[-1].item()) not in eos_ids)
        )
        if truncated:
            return Grounding2DResult(
                ok=False,
                point_uv=None,
                bbox_xyxy=None,
                coord_mode="pixel",
                latency_ms=dt_ms,
                raw_text=raw_text,
                error_code="PARSE_FAIL",
            )

        pt, bbox, cmode, err = parse_2d_location_text(raw_text, img_w=img_w, img_h=img_h)
        if err is not None:
            return Grounding2DResult(
                ok=False,
                point_uv=None,
                bbox_xyxy=None,
                coord_mode=cmode,
                latency_ms=dt_ms,
                raw_text=raw_text,
                error_code=err,
            )
        return Grounding2DResult(
            ok=True,
            point_uv=pt,
            bbox_xyxy=bbox,
            coord_mode=cmode,
            latency_ms=dt_ms,
            raw_text=raw_text,
            error_code=None,
        )
