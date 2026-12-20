"""命令语言层：把命令文本解析成 ops，再把 ops 编译成 Action。"""
import re

from .config import (NUM_RE, VERBS, LMB_WORDS, RMB_WORDS, QWEN_MAX_PROGRAM_MS,
                     QWEN_TRAIL_HOLD_MS)
from .protocol import normalize_key_token, sanitize_action


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _pick_line(text):
    """从模型输出里挑出真正的命令那一行。"""
    clean = str(text or "").replace("`", " ").replace("*", " ")
    m = re.search(r"ACT\s*:\s*([^\n]*)", clean)
    if m and m.group(1).strip():
        return m.group(1)
    for line in clean.splitlines():
        w = line.replace(";", " ").split()
        if w and w[0].lower().rstrip(":") in VERBS:
            return line
    return clean.splitlines()[0] if clean.strip() else ""


def parse_qwen_program(text, brief=None):
    """把命令语言解析成 ops 列表。

    例："hold ArrowRight 600; click 500 300"
      → [{"op":"hold","keys":["ArrowRight"],"ms":600},
         {"op":"click","xy":(500,300),"b":"left"}]
    """
    kmap = brief.key_map() if brief is not None else {}
    ops = []
    for part in re.split(r"[;|]", _pick_line(text)):
        toks = re.sub(r"[,()=]", " ", part).split()
        if not toks:
            continue
        verb = toks[0].lower().rstrip(":")
        args = toks[1:]
        nums = [float(a) for a in args if NUM_RE.match(a)]
        words = [a for a in args if not NUM_RE.match(a)]

        def xy(i=0):
            return (int(_clamp(int(nums[i]), 0, 999)), int(_clamp(int(nums[i + 1]), 0, 999)))

        try:
            if verb in ("click", "lclick") and len(nums) >= 2:
                ops.append({"op": "click", "xy": xy(), "b": "left"})
            elif verb in ("rclick", "rightclick") and len(nums) >= 2:
                ops.append({"op": "click", "xy": xy(), "b": "right"})
            elif verb in ("move", "hover", "aim") and len(nums) >= 2:
                ops.append({"op": "move", "xy": xy(), "ms": int(nums[2]) if len(nums) >= 3 else 0})
            elif verb in ("drag", "swipe") and len(nums) >= 4:
                ops.append({"op": "drag", "xy": xy(0), "xy2": xy(2)})
            elif verb in ("scroll", "wheel") and len(nums) >= 2:
                ops.append({"op": "scroll", "xy": xy(0), "dy": int(nums[2]) if len(nums) >= 3 else 200})
            elif verb in ("tap", "press", "key") and words:
                keys = []
                for w in words:
                    for r in w.split("+"):
                        nk = normalize_key_token(r)
                        if nk:
                            mk = kmap.get(nk, nk)
                            if mk not in keys:
                                keys.append(mk)
                n = int(_clamp(int(nums[0]), 1, 20)) if nums else 1
                if len(keys) == 1:
                    ops.append({"op": "tap", "key": keys[0], "n": n})
                elif keys:
                    ops.append({"op": "hold", "keys": keys[:8], "buttons": [], "xy": None, "ms": 120})
            elif verb in ("hold", "keys"):
                keys, buts = [], []
                for w in words:
                    for r in w.split("+"):
                        lk = r.lower().strip()
                        if lk in LMB_WORDS:
                            buts.append("left")
                        elif lk in RMB_WORDS:
                            buts.append("right")
                        else:
                            nk = normalize_key_token(r)
                            if nk:
                                mk = kmap.get(nk, nk)
                                if mk not in keys:
                                    keys.append(mk)
                pos, ms = None, None
                if len(nums) >= 3:
                    pos, ms = xy(0), int(_clamp(int(nums[2]), 0, 10000))
                elif len(nums) == 2:
                    pos = xy(0)
                elif len(nums) == 1:
                    ms = int(_clamp(int(nums[0]), 0, 10000))
                if keys or buts:
                    ops.append({"op": "hold", "keys": keys[:8], "buttons": sorted(set(buts)),
                                "xy": pos, "ms": ms})
            elif verb in ("wait", "sleep", "idle"):
                ops.append({"op": "wait", "ms": int(_clamp(int(nums[0]), 0, 10000)) if nums else 300})
            elif verb in ("skip", "noop"):
                ops.append({"op": "wait", "ms": 300})
        except (ValueError, IndexError):
            continue
        if len(ops) >= 12:
            break
    return ops


def _as_dict(t):
    if isinstance(t, dict):
        return t
    if hasattr(t, "model_dump"):
        return t.model_dump()
    return dict(getattr(t, "__dict__", {}))


class QwenToolTable:
    """运行时检查 harness 工具 schema（有哪些工具、sequence 的参数上限等）。"""

    def __init__(self, tools):
        self.schemas = {}
        for t in tools or []:
            d = _as_dict(t)
            name = d.get("name") or getattr(t, "name", None)
            schema = d.get("parameters") or d.get("input_schema") or d.get("schema") or {}
            if name:
                self.schemas[str(name)] = schema if isinstance(schema, dict) else {}
        seq = self.schemas.get("sequence", {})
        steps = (seq.get("properties") or {}).get("steps") or {}
        items = steps.get("items") or {}
        self.step_fields = set((items.get("properties") or {}).keys())
        self.max_steps = int(steps.get("maxItems") or 200)
        dur = (items.get("properties") or {}).get("duration_ms") or {}
        self.max_dur = int(dur.get("maximum") or 10000)

    def has(self, name):
        return (not self.schemas) or (name in self.schemas)


class ProgramCommandCompiler:
    """把 ops 编译成 Action：单步用对应工具，多步编成 sequence 宏。"""

    def __init__(self, width, height, table, pointer, box=None):
        from gga.protocol import Action
        self.Action = Action
        self.w = max(1, int(width))
        self.h = max(1, int(height))
        self.t = table
        self.box = box or (0, 0, self.w, self.h)
        self.px, self.py = pointer if pointer else (self.w // 2, self.h // 2)
        self.committed_ms = 0

    def pix(self, xy):
        x0, y0, x1, y1 = self.box
        span_x = max(1, x1 - x0 - 1)
        span_y = max(1, y1 - y0 - 1)
        return (int(_clamp(x0 + _clamp(xy[0], 0, 999) * span_x / 999.0, 0, self.w - 1)),
                int(_clamp(y0 + _clamp(xy[1], 0, 999) * span_y / 999.0, 0, self.h - 1)))

    def single(self, o):
        if o["op"] == "click" and self.t.has("click"):
            x, y = self.pix(o["xy"])
            self.px, self.py = x, y
            return sanitize_action("click", {"x": x, "y": y, "button": o["b"]}, self.w, self.h, coords_are_normalized=False)
        if o["op"] == "tap" and o["n"] == 1 and self.t.has("press_key"):
            return sanitize_action("press_key", {"key": o["key"]}, self.w, self.h, coords_are_normalized=False)
        if o["op"] == "move" and not o["ms"] and self.t.has("move"):
            x, y = self.pix(o["xy"])
            self.px, self.py = x, y
            return sanitize_action("move", {"x": x, "y": y}, self.w, self.h, coords_are_normalized=False)
        if o["op"] == "scroll" and self.t.has("scroll"):
            x, y = self.pix(o["xy"])
            self.px, self.py = x, y
            return sanitize_action("scroll", {"x": x, "y": y, "dy": o["dy"]}, self.w, self.h, coords_are_normalized=False)
        if o["op"] == "hold" and self.t.has("hold_keys") and not o["buttons"]:
            if o["keys"]:
                ms = o["ms"] if o["ms"] else 400
                if o["xy"]:
                    x, y = self.pix(o["xy"])
                    self.px, self.py = x, y
                return sanitize_action("hold_keys", {"keys": o["keys"], "duration_ms": ms}, self.w, self.h, coords_are_normalized=False)
        if o["op"] == "wait" and self.t.has("wait"):
            return sanitize_action("wait", {"duration_ms": o["ms"]}, self.w, self.h, coords_are_normalized=False)
        return None

    def sequence(self, ops):
        steps, total = [], 0
        cap = max(4, self.t.max_steps) - 1

        def add(keys, buttons, ms, pos=None):
            nonlocal total
            if len(steps) >= cap:
                return
            if pos is not None:
                self.px, self.py = pos
            ms = int(_clamp(ms, 0, self.t.max_dur))
            steps.append({"keys": list(keys), "buttons": list(buttons), "x": self.px, "y": self.py, "duration_ms": ms})
            total += ms

        for i, o in enumerate(ops):
            if total >= QWEN_MAX_PROGRAM_MS or len(steps) >= cap:
                break
            last = i == len(ops) - 1
            k = o["op"]
            if k == "click":
                add([], [], 20, self.pix(o["xy"])); add([], [o["b"]], 50); add([], [], 40)
            elif k == "move":
                add([], [], max(40, o["ms"]), self.pix(o["xy"]))
            elif k == "drag":
                a, b = self.pix(o["xy"]), self.pix(o["xy2"])
                add([], [], 30, a); add([], ["left"], 60, a)
                for j in range(1, 7):
                    add([], ["left"], 30, (a[0] + (b[0] - a[0]) * j // 6, a[1] + (b[1] - a[1]) * j // 6))
                add([], ["left"], 60, b); add([], [], 30)
            elif k == "scroll":
                add([], [], 40, self.pix(o["xy"]))
            elif k == "tap":
                for _ in range(o["n"]):
                    add([o["key"]], [], 70); add([], [], 40)
            elif k == "hold":
                ms = o["ms"] if o["ms"] is not None else (QWEN_TRAIL_HOLD_MS if last else 300)
                add(o["keys"], o["buttons"], ms, self.pix(o["xy"]) if o["xy"] else None)
            elif k == "wait":
                add([], [], o["ms"])
        steps.append({"keys": [], "buttons": [], "x": self.px, "y": self.py, "duration_ms": 0})
        self.committed_ms = max(0, total)
        if self.t.step_fields:
            steps = [{k: v for k, v in s.items() if k in self.t.step_fields} for s in steps]
        return sanitize_action("sequence", {"steps": steps}, self.w, self.h, coords_are_normalized=False)

    def compile(self, ops, use_sequence=True):
        if not ops:
            return self.Action("skip", {})
        if len(ops) == 1:
            act = self.single(ops[0])
            if act is not None:
                return act
        if use_sequence and self.t.has("sequence"):
            return self.sequence(ops)
        return self.single(ops[0]) or self.Action("skip", {})
