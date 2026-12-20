"""主 Agent：组装各层，实现竞赛要求的 step(obs, tools) -> Action。

决策顺序：菜单逃脱 -> commit 窗口 -> 卡死/VLM -> 编译返回。
"""
import hashlib
import io
import time
from collections import deque

import numpy as np
from PIL import Image

from .backend import HFBackend, QWEN_SYSTEM_ACT, extract_json, json_to_command
from .coach import EpochBackgroundCoach
from .command import ProgramCommandCompiler, QwenToolTable, parse_qwen_program
from .config import (QWEN_BIG_CHANGE, QWEN_COMMIT_MAX_S, QWEN_UNSTICK_AFTER, STATIC_DISTANCE)
from .controls import MenuEscapeManager, safe_unstick_probes
from .protocol import parse_game_brief
from .vision import GameAreaCropper, Scene


class Agent:
    def __init__(self):
        self.brain = HFBackend()
        self.enable_start_step = True
        self.enable_crop = True
        self.enable_coach = False       # coach 默认关（3B 先跑通单角色）
        self.act_seconds = 0.25
        self.commit_max_s = QWEN_COMMIT_MAX_S
        self.plan_every_s = 15.0
        self.plan_min_gap_s = 6.0
        self.act_max_tokens = 64
        self.plan_max_tokens = 200
        self.coach = EpochBackgroundCoach(self.brain) if self.enable_coach else None
        self.table = None
        self._tools_id = None
        self.lat_est = 0.4
        self.decisions = []
        self._new_game(None)

    # ---------- 状态初始化 ----------
    def _new_game(self, info):
        self.epoch = getattr(self, "epoch", 0) + 1
        info = info or {}
        self.desc_text = str(info.get("description", "")).strip()
        self.controls_text = str(info.get("controls", "")).strip()
        self.width = int(info.get("width") or 1280)
        self.height = int(info.get("height") or 720)
        self.brief = parse_game_brief(self.desc_text, self.controls_text)
        self.unstick_probes = safe_unstick_probes(self.brief)
        self.start_mgr = (MenuEscapeManager(self.brief, start_patience_s=6.0, escape_every_steps=2)
                          if self.enable_start_step else None)
        self.cropper = GameAreaCropper(enabled=self.enable_crop)
        self.steps = 0
        self.notes = ""
        self.coach_act = None
        self.plan_t = None
        self.pending_plan = None
        self.log = deque(maxlen=8)
        self.frames = deque(maxlen=48)
        self.prev_small = None
        self.last_change_t = 0.0
        self.last_scene_change_t = None
        self.frozen = 0
        self.scores = deque(maxlen=6)
        self.pointer = None
        self.use_sequence = True
        self.seq_refusals = 0
        self.last_tool = None
        self.noop = {}
        self.unstick_i = 0
        self.mode = "init"
        self.run_entry = None
        self.next_entry = None
        self.commit_until = -1.0
        self.win_active = 0.0
        self.last_elapsed = float("inf")
        self.desc = None

    @staticmethod
    def _small_gray(img):
        return np.asarray(img.convert("L").resize((96, 54), Image.BILINEAR), dtype=np.float32) / 255.0

    @staticmethod
    def _screen_key(small):
        q = (small[::4, ::4] * 15.0).astype(np.uint8)
        return hashlib.md5(q.tobytes()).hexdigest()[:12]

    @staticmethod
    def _refusal_text(last):
        if isinstance(last, dict) and not last.get("ok", True):
            return str(last.get("error") or "refused")[:160]
        return ""

    # ---------- 主接口 ----------
    def step(self, obs, tools):
        from gga.protocol import Action
        el = float(getattr(obs, "elapsed_s", 0.0) or 0.0)
        info = getattr(obs, "info", None) or {}
        last_action = getattr(obs, "last_action", None)
        desc = str(info.get("description", ""))

        if self.table is None or id(tools) != self._tools_id:
            self.table = QwenToolTable(tools)
            self._tools_id = id(tools)

        # 新游戏检测
        if desc != self.desc:
            self._new_game(info)
            self.desc = desc
        self.last_elapsed = el

        # 帧处理：算画面变化
        frame = Image.open(io.BytesIO(getattr(obs, "image", b"") or b"")).convert("RGB")
        small = self._small_gray(frame)
        delta = 1.0 if self.prev_small is None else float(np.abs(small - self.prev_small).mean())
        self.prev_small = small
        active = delta
        if active >= STATIC_DISTANCE:
            self.last_change_t = el
        static_s = max(0.0, el - self.last_change_t)
        self.frozen = self.frozen + 1 if active < STATIC_DISTANCE else 0
        self.frames.append((el, getattr(obs, "image", b"")))
        self.steps += 1

        # 裁剪更新
        self.cropper.update(frame, self.width, self.height)

        # 1) 菜单逃脱（最高优先，不用 VLM）
        if self.start_mgr is not None:
            sc = Scene(getattr(obs, "image", b""))
            self.start_mgr.observe(el, sc, getattr(obs, "image", b""), static_s, active >= STATIC_DISTANCE)
            res = self.start_mgr.maybe_step_action(el, sc, self.width, self.height)
            if res is not None:
                act, label = res
                if act.tool == "skip":
                    return Action("skip", {})
                print(f"  [菜单] t={el:.1f}s {label}")
                return act

        refused = self._refusal_text(last_action)

        # 2) commit 窗口：上一个宏没跑完 -> skip
        if (self.commit_max_s > 0 and self.run_entry is not None
                and el + self.lat_est < self.commit_until - 0.05 and delta <= QWEN_BIG_CHANGE and not refused):
            return Action("skip", {})

        # 3) 卡死自救 或 调 VLM
        if self.frozen >= QWEN_UNSTICK_AFTER and self.frozen % 2 == 0:
            self.mode = "unstick"
            text = self.unstick_probes[self.unstick_i % len(self.unstick_probes)]
            self.unstick_i += 1
            print(f"  [卡死] t={el:.1f}s 试 {text}")
        else:
            self.mode = "act"
            view = self.cropper.render_view(frame)
            buf = io.BytesIO()
            view.convert("RGB").save(buf, format="JPEG", quality=85)
            prompt = self._act_prompt(info, el, refused)
            try:
                t_vlm = time.time()
                raw = self.brain.generate(QWEN_SYSTEM_ACT, [view], prompt, "", self.act_max_tokens, "line")
                lat = time.time() - t_vlm
                data = extract_json(raw)
                text = json_to_command(data) if data else ""
                if not text or text == "skip":
                    print(f"  [VLM {lat:.1f}s 解析失败] {str(raw)[:60]!r}")
                else:
                    print(f"  [VLM {lat:.1f}s] {str(raw)[:50]!r} -> {text}")
                    self.decisions.append({"el": el, "lat": lat, "cmd": text})
            except Exception as e:
                print("[actor error]", e)
                text = ""

        ops = parse_qwen_program(text, self.brief)
        if not ops and self.log:
            ops = self._last_good()
        return self._send(ops, el)

    # ---------- prompt / 发送 ----------
    def _act_prompt(self, info, el, refused):
        parts = [f"Brief: {info.get('description', '')}",
                 f"Controls: {info.get('controls', '')}",
                 f"Game time: {el:.0f}s"]
        if self.notes:
            parts.append(f"Coach notes: {self.notes}")
        parts.append("Recent inputs (screen change):")
        for e in list(self.log)[-4:]:
            ch = "?" if e["change"] is None else f"{100 * e['change']:.0f}%"
            parts.append(f"  t={e['t']:.0f}s: {e['cmd'][:50]} -> {ch}")
        if refused:
            parts.append(f"WARNING: refused {refused}")
        if self.frozen >= 3:
            parts.append("WARNING: screen NOT changing, try different keys")
        parts.append("Your action (JSON):")
        return "\n".join(parts)

    def _send(self, ops, el):
        from gga.protocol import Action
        if not ops:
            self.log.append({"t": el, "cmd": "skip", "change": None, "ops": None})
            return Action("skip", {})
        comp = ProgramCommandCompiler(self.width, self.height, self.table, self.pointer, self.cropper.box)
        action = comp.compile(ops, self.use_sequence)
        self.pointer = (comp.px, comp.py)
        self.last_tool = action.tool
        cmd = "; ".join(str(o)[:40] for o in ops)
        self.log.append({"t": el, "cmd": cmd, "change": None, "ops": ops})
        self.log = deque(list(self.log)[-8:], maxlen=8)
        print(f"  [动作] t={el:.1f}s -> {action.tool} | {cmd[:50]}")
        return action

    def _last_good(self):
        for e in reversed(list(self.log)):
            if e["ops"] and e["change"] is not None and e["change"] >= STATIC_DISTANCE:
                return e["ops"]
        return None
