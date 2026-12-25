"""端侧 System 2：4-bit Qwen2.5-VL-3B 单次前向受限 Logits 探针（Qwen3BProbe）。

严格红线：
1. 模型锁定为 `Qwen/Qwen2.5-VL-3B-Instruct`（4-bit NF4）；
2. AutoProcessor 锁死 `min_pixels = max_pixels = 336 * 196 = 65856`；
3. 严禁调用 `model.generate()` 自回归解码循环，仅执行单次 `model(**inputs)` 前向提取末位 logits；
4. Playbook 中所有 choices 必须通过 Qwen2.5 tokenizer 单 Token 静态校验，失败即停机（HALT）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from ..config_loader import (
    PROJECT_ROOT,
    HaltConditionError,
    load_json,
    resolve_project_path,
)


@dataclass
class ProbeResult:
    pred: str
    probs: dict[str, float]
    wall_ms: float
    raw_logits: dict[str, float]


def verify_choices_single_token(tokenizer: Any, playbook: dict[str, Any]) -> dict[str, int]:
    """静态校验 Playbook 所有 stage 的 choices 在 Qwen2.5 tokenizer 中均严格对应 1 个 Token。"""
    letter_to_id: dict[str, int] = {}
    for stage in playbook.get("stages", []):
        stage_id = stage.get("stage_id", "<unknown>")
        choices = stage.get("s2_probe", {}).get("choices", [])
        for ch in choices:
            ids = tokenizer.encode(ch, add_special_tokens=False)
            if len(ids) != 1:
                raise HaltConditionError(
                    "TOKENIZER_CHECK_FAILED",
                    f"Stage '{stage_id}' 的选项 '{ch}' 编码为 {len(ids)} 个 Token（要求严格 1 个 Token）",
                    {"stage_id": stage_id, "choice": ch, "token_ids": ids},
                )
            letter_to_id[ch] = int(ids[0])
    return letter_to_id


def build_user_prompt(
    *,
    user_template: str,
    overlay_legends: dict[str, str],
    overlay_mode: str,
    question: str,
    choices: list[str],
) -> str:
    if overlay_mode not in overlay_legends:
        raise ValueError(f"overlay_legends 缺少模式 '{overlay_mode}'")
    choices_csv = ", ".join(choices)
    return (
        user_template
        .replace("{overlay_legend}", overlay_legends[overlay_mode])
        .replace("{question}", question)
        .replace("{choices_csv}", choices_csv)
    )


class Qwen3BProbe:
    """本地 4-bit Qwen2.5-VL-3B 单次前向受限 Logits 分类器。"""

    def __init__(
        self,
        frozen_cfg: dict[str, Any],
        *,
        project_root: Path = PROJECT_ROOT,
        model_path_override: str | None = None,
        lazy_load: bool = False,
    ) -> None:
        self.s2_cfg = frozen_cfg["system2_local_supervisor"]
        self.model_id = model_path_override or str(self.s2_cfg["vlm_model"])
        self.min_pixels = int(self.s2_cfg["processor_min_pixels"])
        self.max_pixels = int(self.s2_cfg["processor_max_pixels"])
        if self.min_pixels != 65856 or self.max_pixels != 65856:
            raise HaltConditionError(
                "FROZEN_INVARIANT_VIOLATION",
                f"AutoProcessor 像素锁死值异常: min={self.min_pixels}, max={self.max_pixels}（必须 65856）",
            )
        if self.s2_cfg.get("inference_mode") != "single_forward_constrained_logits":
            raise HaltConditionError("FROZEN_INVARIANT_VIOLATION", "必须使用 single_forward_constrained_logits")

        sys_path = resolve_project_path(self.s2_cfg["system_prompt_path"], project_root)
        usr_path = resolve_project_path(self.s2_cfg["user_template_path"], project_root)
        leg_path = resolve_project_path(self.s2_cfg["overlay_legends_path"], project_root)

        self.system_prompt = sys_path.read_text(encoding="utf-8").strip()
        self.user_template = usr_path.read_text(encoding="utf-8").strip()
        self.overlay_legends = load_json(leg_path)

        self.model: Any = None
        self.processor: Any = None
        self._token_id_cache: dict[str, int] = {}

        if not lazy_load:
            self.load()

    def load(self) -> None:
        """加载 4-bit NF4 Qwen2.5-VL-3B 与锁死像素的 AutoProcessor。"""
        if self.model is not None and self.processor is not None:
            return
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        self.model.eval()
        self.model.requires_grad_(False)

    def verify_playbook_tokens(self, playbook: dict[str, Any]) -> dict[str, int]:
        """校验 Playbook 全部选项在 Qwen2.5 tokenizer 中为单 Token，并缓存 token ID。"""
        if self.processor is None:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.model_id)
        else:
            tok = self.processor.tokenizer
        mapping = verify_choices_single_token(tok, playbook)
        self._token_id_cache.update(mapping)
        return mapping

    def _get_choice_token_ids(self, choices: list[str]) -> list[int]:
        tok = self.processor.tokenizer
        ids: list[int] = []
        for ch in choices:
            if ch not in self._token_id_cache:
                enc = tok.encode(ch, add_special_tokens=False)
                if len(enc) != 1:
                    raise HaltConditionError(
                        "TOKENIZER_CHECK_FAILED",
                        f"运行期选项 '{ch}' 非单 Token（编码为 {enc}），严禁 fallback 到 model.generate()",
                        {"choice": ch, "token_ids": enc},
                    )
                self._token_id_cache[ch] = int(enc[0])
            ids.append(self._token_id_cache[ch])
        return ids

    def warmup(self, n: int = 3) -> None:
        """正式计时前执行若干次热身前向，消除首次 CUDA kernel 编译毛刺。"""
        if self.model is None:
            self.load()
        dummy = Image.fromarray(np.zeros((196, 336, 3), dtype=np.uint8), mode="RGB")
        for _ in range(max(1, int(n))):
            self.probe(
                dummy,
                overlay_mode="clean_crop_336x196",
                question="Is the tabletop visible?",
                choices=["Y", "N"],
            )

    def probe(
        self,
        image: Image.Image,
        *,
        overlay_mode: str,
        question: str,
        choices: list[str],
    ) -> ProbeResult:
        """执行单次前向受限 logits 提取（绝不调用 model.generate()）。"""
        if self.model is None or self.processor is None:
            self.load()

        if image.size != (336, 196):
            raise ValueError(f"输入图像尺寸必须为 (336, 196)，当前: {image.size}")

        choice_ids = self._get_choice_token_ids(choices)
        user_text = build_user_prompt(
            user_template=self.user_template,
            overlay_legends=self.overlay_legends,
            overlay_mode=overlay_mode,
            question=question,
            choices=choices,
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": user_text},
                ],
            },
        ]

        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[prompt_text],
            images=[image],
            padding=True,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(**inputs, use_cache=False)
            last_logits = outputs.logits[0, -1, :]
            selected = last_logits[choice_ids].float()
            probs_t = torch.softmax(selected, dim=-1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        selected_list = selected.detach().cpu().tolist()
        probs_list = probs_t.detach().cpu().tolist()
        best_idx = int(np.argmax(probs_list))
        return ProbeResult(
            pred=choices[best_idx],
            probs={ch: round(float(p), 6) for ch, p in zip(choices, probs_list)},
            wall_ms=wall_ms,
            raw_logits={ch: round(float(lg), 4) for ch, lg in zip(choices, selected_list)},
        )
