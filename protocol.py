"""协议层：键名规范化 + 说明书解析(GameBrief) + 动作校验(sanitize_action)。

这一层是"模型输出 <-> 合法 Action"之间的翻译与保险。
"""
import re

from .config import ARROWS, WASD, FORBIDDEN_KEYS, KEY_ALIASES


def normalize_key_token(token: str) -> str | None:
    """把各种键名写法统一成标准键名，过滤危险键。"""
    t = str(token).strip().strip("\"'`.,:[]{}()")
    if not t:
        return None
    low = t.lower()
    if low in KEY_ALIASES:
        k = KEY_ALIASES[low]
    elif len(t) == 1:
        k = low if t.isalpha() else t
    elif re.fullmatch(r"f\d{1,2}", low):
        k = low.upper()
    else:
        k = t
    if k in FORBIDDEN_KEYS:
        return None
    if len(k) == 1 and " " <= k <= "~":
        return k
    if k in {"Alt", "Control", "Shift", "Space", "Enter", "Escape", "Tab", "Backspace",
             "Delete", "PageUp", "PageDown", "Home", "End", "Insert",
             "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"}:
        return k
    return None


class GameBrief:
    """从说明书解析出的"这游戏怎么操作"画像。"""

    def __init__(self, arrows, wasd, mouse, right_click, hold_fire, turn_based,
                 named_keys, explicit_letters, start_keys, explicit_start_keys=()):
        self.arrows, self.wasd, self.mouse = arrows, wasd, mouse
        self.right_click, self.hold_fire, self.turn_based = right_click, hold_fire, turn_based
        self.named_keys, self.explicit_letters = named_keys, explicit_letters
        self.start_keys, self.explicit_start_keys = start_keys, explicit_start_keys

    @property
    def move_keys(self):
        if self.arrows:
            return list(ARROWS)
        if self.wasd:
            return list(WASD)
        return []

    def key_map(self):
        """WASD <-> 方向键 映射（游戏只用其中一种时）。"""
        if self.arrows == self.wasd:
            return {}
        src, dst = (WASD, ARROWS) if self.arrows else (ARROWS, WASD)
        return {a: b for a, b in zip(src, dst) if a not in set(self.explicit_letters)}


def parse_game_brief(description: str, controls: str) -> GameBrief:
    """读说明书文字，判断方向键/WASD/鼠标/开始键。"""
    desc = str(description or "")
    ctrl = str(controls or "")
    text = f"{ctrl} {desc}".strip()
    low = text.lower()
    arrows = "arrow" in low
    wasd = bool(re.search(r"\bwasd\b|\bw\s*[/,]\s*a\s*[/,]\s*s\s*[/,]\s*d\b", low))
    mouse = bool(re.search(r"\b(mouse|click|right-click|left-click|aim|cursor|pointer|hover|drag)\b", low))
    right_click = bool(re.search(r"\bright[- ]?click\b", low))
    hold_fire = bool(re.search(r"\bhold\b.*\bleft\s+mouse\b|\bfire\s+continuously\b|\bhold\s+to\s+fire\b", low))
    turn_based = bool(re.search(r"\bturn[- ]?based\b|\bone\s+grid\s+step\b|\bper\s+press\b", low))
    named = []
    for word, canon in (("space", "Space"), ("enter", "Enter"), ("escape", "Escape"),
                        ("shift", "Shift"), ("tab", "Tab"), ("control", "Control")):
        if re.search(rf"\b{word}\b", low) and canon not in named:
            named.append(canon)
    letters = sorted({c.lower() for c in re.findall(r"['\"]([A-Za-z0-9])['\"]", text) if c.isalnum()})

    # 明确的开始键：找 "press/hit/tap <键> to start/play/begin" 这种明确表述
    # 例："Press Space to start" -> explicit_start = ("Space",)
    # 这样菜单逃脱会优先按 Space，而不是去点鼠标按钮
    explicit_start = []
    for m in re.finditer(
            r"(?:press|hit|tap|push)\s+(?:the\s+)?(?:key\s+)?['\"]?([a-z0-9]+)['\"]?(?:\s+key)?\s+to\s+(?:re)?(?:start|play|begin)",
            text, re.IGNORECASE):
        nk = normalize_key_token(m.group(1))
        if nk and nk not in explicit_start:
            explicit_start.append(nk)
    if "any key" in low and "Space" not in explicit_start:
        explicit_start.append("Space")

    start_cands = list(explicit_start)
    for k in named:
        if k in ("Space", "Enter") and k not in start_cands:
            start_cands.append(k)
    for fb in ("Enter", "Space"):
        if fb not in start_cands:
            start_cands.append(fb)
    return GameBrief(arrows, wasd, mouse, right_click, hold_fire, turn_based,
                     tuple(named), tuple(letters), tuple(start_cands[:6]),
                     tuple(explicit_start))


def sanitize_action(tool, params, width, height, *, coords_are_normalized=True):
    """校验并 clamp 动作参数，保证返回的 Action 永不被 harness 拒绝。"""
    from gga.protocol import Action
    t = str(tool or "skip").strip().lower()
    p = dict(params or {})

    def _to_px(vx, vy):
        x = float(vx)
        y = float(vy)
        if coords_are_normalized:
            return (int(round(max(0.0, min(999.0, x)) * max(1, width - 1) / 999.0)),
                    int(round(max(0.0, min(999.0, y)) * max(1, height - 1) / 999.0)))
        return (int(round(max(0.0, min(float(width - 1), x)))),
                int(round(max(0.0, min(float(height - 1), y)))))

    if t == "skip":
        return Action("skip", {})
    if t == "wait":
        return Action("wait", {"duration_ms": int(max(1, min(10000, int(p.get("duration_ms", 200)))))})
    if t == "click":
        if "x" not in p or "y" not in p:
            return Action("skip", {})
        x, y = _to_px(p["x"], p["y"])
        btn = str(p.get("button", "left")).lower()
        if btn not in ("left", "middle", "right"):
            btn = "left"
        return Action("click", {"x": x, "y": y, "button": btn})
    if t == "move":
        if "x" not in p or "y" not in p:
            return Action("skip", {})
        x, y = _to_px(p["x"], p["y"])
        return Action("move", {"x": x, "y": y})
    if t == "drag":
        if not all(k in p for k in ("x", "y", "x2", "y2")):
            return Action("skip", {})
        x1, y1 = _to_px(p["x"], p["y"])
        x2, y2 = _to_px(p["x2"], p["y2"])
        return Action("drag", {"x": x1, "y": y1, "x2": x2, "y2": y2,
                               "hold_ms": int(max(1, min(10000, int(p.get("hold_ms", 100)))))})
    if t == "scroll":
        if "x" not in p or "y" not in p:
            return Action("skip", {})
        x, y = _to_px(p["x"], p["y"])
        return Action("scroll", {"x": x, "y": y, "dx": 0,
                                 "dy": int(max(-3000, min(3000, int(p.get("dy", 200)))))})
    if t in ("press_key", "key_down", "key_up"):
        nk = normalize_key_token(str(p.get("key", "")))
        if nk is None:
            return Action("skip", {})
        if t == "press_key" and p.get("hold_ms") is not None:
            return Action("press_key", {"key": nk, "hold_ms": int(max(1, min(10000, int(p["hold_ms"]))))})
        return Action(t, {"key": nk})
    if t == "hold_keys":
        raw = p.get("keys") if isinstance(p.get("keys"), list) else []
        keys = []
        for k in raw:
            nk = normalize_key_token(str(k))
            if nk is not None:
                keys.append(nk)
        keys = keys[:8]
        if not keys:
            return Action("skip", {})
        return Action("hold_keys", {"keys": keys, "duration_ms": int(max(1, min(10000, int(p.get("duration_ms", 400)))))})
    if t == "sequence":
        raw_steps = p.get("steps") if isinstance(p.get("steps"), list) else []
        clean_steps = []
        for st in raw_steps[:200]:
            if not isinstance(st, dict):
                continue
            item = {}
            if isinstance(st.get("keys"), list):
                ks = []
                for k in st["keys"]:
                    nk = normalize_key_token(str(k))
                    if nk and nk not in ks:
                        ks.append(nk)
                item["keys"] = ks[:8]
            if isinstance(st.get("buttons"), list):
                item["buttons"] = list(dict.fromkeys(b for b in st["buttons"] if str(b).lower() in ("left", "middle", "right")))
            if "x" in st and "y" in st and st["x"] is not None and st["y"] is not None:
                item["x"], item["y"] = int(st["x"]), int(st["y"])
            if "duration_ms" in st:
                item["duration_ms"] = int(max(0, min(10000, int(st.get("duration_ms", 0)))))
            clean_steps.append(item)
        if not clean_steps:
            return Action("skip", {})
        return Action("sequence", {"steps": clean_steps})
    return Action("skip", {})
