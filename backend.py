"""模型后端 + JSON 桥接。

换模型 / 接训练代码，主要改这个文件：
  - 换模型：改 config.MODEL_ID
  - 换推理方式：改 HFBackend.generate（当前是 transformers 单次推理）
  - 训练时：可以把 HFBackend 换成"可微分的策略"（forward 输出 logits 而非文本）
"""
import io
import json
import re

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

from .config import MODEL_ID, USE_4BIT

# ---------- 让 3B 输出 JSON 的 prompt（替代官方的命令语言 prompt） ----------
QWEN_SYSTEM_ACT = (
    "You are playing a browser game. Output ONE JSON action: {\"tool\":\"...\", \"params\":{...}}.\n"
    "Tools: press_key{key}, hold_keys{keys,duration_ms}, click{x,y}, move{x,y}, wait{duration_ms}, skip{}.\n"
    "Rules:\n"
    "- press_key is a SHORT tap (for starting, jumping, or a single small move).\n"
    "- hold_keys is a LONG press (for running, steering, or continuous fire).\n"
    "- Choose the duration based on the game: short taps (100-300ms) to steer/adjust,\n"
    "  long holds (1000-4000ms) only when you need to keep moving in one direction.\n"
    "- If the screen did NOT change after your last input, you likely died or got stuck:\n"
    "  press Space/Enter to restart, or try a DIFFERENT direction, do NOT repeat the same key.\n"
    "Example start: {\"tool\":\"press_key\",\"params\":{\"key\":\"Space\"}}\n"
    "Example steer: {\"tool\":\"hold_keys\",\"params\":{\"keys\":[\"ArrowLeft\"],\"duration_ms\":300}}\n"
    "Output ONLY the JSON, nothing else."
)

QWEN_SYSTEM_PLAN = (
    "You are a game coach. Look at the screenshots and brief, then output:\n"
    "SCREEN: <what's on screen>\n"
    "LEARNED: <what inputs did/didn't do>\n"
    "PLAN: <best tactic for next 30s>\n"
    "ACT: <one JSON action like the player would output>"
)


class HFBackend:
    """VLM 后端，接口对齐官方 brain.generate(system, images, prompt, prefill, max_new, mode)。

    USE_4BIT=True 时用 bitsandbytes 4-bit 量化加载（7B 约 6GB，T4 单卡可跑）；
    False 时用 fp16 全精度加载。
    """

    def __init__(self, model_id=None):
        self.model_id = model_id or MODEL_ID
        self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        if USE_4BIT:
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_id, device_map='auto', quantization_config=quant,
                trust_remote_code=True
            ).eval()
        else:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_id, device_map='auto', torch_dtype=torch.float16,
                trust_remote_code=True
            ).eval()

    def generate(self, system, images, prompt, prefill, max_new, mode, temperature=0.0):
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
        content = []
        for im in images:
            content.append({"type": "image", "image": im})
        content.append({"type": "text", "text": prompt})
        msgs.append({"role": "user", "content": content})
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        ids = out[0][inputs["input_ids"].shape[1]:]
        return self.processor.decode(ids, skip_special_tokens=True)


def extract_json(text):
    """从模型输出里抠出 JSON 对象。"""
    if not text:
        return None
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.DOTALL)
    if m:
        t = m.group(1).strip()
    try:
        o = json.loads(t)
        return o if isinstance(o, dict) else None
    except Exception:
        pass
    m = re.search(r"\{.*\}", t, re.DOTALL)
    if m:
        try:
            o = json.loads(m.group(0))
            return o if isinstance(o, dict) else None
        except Exception:
            pass
    return None


def json_to_command(data):
    """JSON 动作 -> 命令语言，桥接回 command.parse_qwen_program。"""
    tool = (data or {}).get("tool")
    params = (data or {}).get("params") or {}
    if tool == "press_key":
        return f"tap {params.get('key', 'Space')}"
    if tool == "hold_keys":
        keys = "+".join(params.get("keys", []))
        return f"hold {keys} {params.get('duration_ms', 400)}"
    if tool == "click":
        return f"click {params.get('x', 500)} {params.get('y', 500)}"
    if tool == "move":
        return f"move {params.get('x', 500)} {params.get('y', 500)}"
    if tool == "wait":
        return f"wait {params.get('duration_ms', 300)}"
    return "skip"
