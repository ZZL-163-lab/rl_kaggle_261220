"""主 Agent：组装各层，实现竞赛要求的 step(obs, tools) -> Action。

决策顺序：菜单逃脱 -> commit 窗口 -> 卡死/VLM -> 编译返回。

日志开关：Agent(verbose=True) 会输出大量诊断日志（每步的输入/输出/中间态），
方便定位问题；默认 verbose=False 只输出关键动作。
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
    def __init__(self, verbose=False):
        """verbose=True 打开大量诊断日志。"""
        self.verbose = verbose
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

    # ---------- 日志 ----------
    def _log(self, *args):
        """统一日志出口：verbose=False 时静默（不打印诊断信息）。"""
        if self.verbose:
            print(*args)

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

        # verbose 诊断：打印解析出的游戏画像
        self._log(f"\n[新游戏] epoch={self.epoch} 宽x高={self.width}x{self.height}")
        self._log(f"[新游戏] 描述: {self.desc_text[:100]}")
        self._log(f"[新游戏] 操作: {self.controls_text[:100]}")
        self._log(f"[新游戏] 方向键={self.brief.arrows} WASD={self.brief.wasd} "
                  f"鼠标={self.brief.mouse} 开始键={self.brief.start_keys} "
                  f"移动键={self.brief.move_keys}")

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
        prog_left = float(getattr(obs, "program_left_s", 0.0) or 0.0)
        held = getattr(obs, "held", None) or {}

        self._log(f"\n[step #{self.steps}] t={el:.1f}s prog_left={prog_left:.1f}s "
                  f"held={held} mode={self.mode}")

        if self.table is None or id(tools) != self._tools_id:
            self.table = QwenToolTable(tools)
            self._tools_id = id(tools)
            self._log(f"[step] 工具表已更新，可用工具={list(self.table.schemas.keys())}")

        # 新游戏检测
        if desc != self.desc:
            self._new_game(info)
            self.desc = desc
        self.last_elapsed = el

        # 帧处理：算画面变化
        raw_img = getattr(obs, "image", b"") or b""
        frame = Image.open(io.BytesIO(raw_img)).convert("RGB")
        small = self._small_gray(frame)
        delta = 1.0 if self.prev_small is None else float(np.abs(small - self.prev_small).mean())
        self.prev_small = small
        active = delta
        if active >= STATIC_DISTANCE:
            self.last_change_t = el
        static_s = max(0.0, el - self.last_change_t)
        self.frozen = self.frozen + 1 if active < STATIC_DISTANCE else 0
        self.frames.append((el, raw_img))
        self.steps += 1

        # 【bug修复】把画面变化回填到上一步日志，供 VLM 反馈和 _last_good 使用
        if self.log and self.log[-1]["change"] is None:
            self.log[-1]["change"] = delta

        self._log(f"[step] 画面尺寸={frame.size} delta={delta:.4f} frozen={self.frozen} "
                  f"static_s={static_s:.1f}s")

        # 裁剪更新
        self.cropper.update(frame, self.width, self.height)
        self._log(f"[step] 裁剪框={self.cropper.box}")

        # 1) 菜单逃脱（最高优先，不用 VLM）
        if self.start_mgr is not None:
            sc = Scene(raw_img)
            self.start_mgr.observe(el, sc, raw_img, static_s, active >= STATIC_DISTANCE)
            res = self.start_mgr.maybe_step_action(el, sc, self.width, self.height)
            if res is not None:
                act, label = res
                if act.tool == "skip":
                    self._log(f"[step] 菜单逃脱返回 skip")
                    return Action("skip", {})
                print(f"  [菜单] t={el:.1f}s {label}")   # 关键动作始终打印
                self._log(f"[step] 菜单逃脱 -> {act.tool} {act.params}")
                return act

        refused = self._refusal_text(last_action)
        if refused:
            self._log(f"[step] 上一步被拒: {refused}")

        # 2) commit 窗口：上一个宏没跑完 -> skip
        if (self.commit_max_s > 0 and self.run_entry is not None
                and el + self.lat_est < self.commit_until - 0.05 and delta <= QWEN_BIG_CHANGE and not refused):
            self._log(f"[step] commit 窗口内 -> skip（宏执行到 {self.commit_until:.1f}s）")
            return Action("skip", {})

        # 3) 卡死自救 或 调 VLM
        if self.frozen >= QWEN_UNSTICK_AFTER and self.frozen % 2 == 0:
            self.mode = "unstick"
            text = self.unstick_probes[self.unstick_i % len(self.unstick_probes)]
            self.unstick_i += 1
            print(f"  [卡死] t={el:.1f}s 试 {text}")
            self._log(f"[step] 卡死自救，候选动作列表={self.unstick_probes}")
        else:
            self.mode = "act"
            view = self.cropper.render_view(frame)
            buf = io.BytesIO()
            view.convert("RGB").save(buf, format="JPEG", quality=85)
            prompt = self._act_prompt(info, el, refused)
            self._log(f"[VLM 输入] 裁剪后画面={view.size}，prompt 全文:\n{prompt}\n--- prompt 结束 ---")
            try:
                t_vlm = time.time()
                raw = self.brain.generate(QWEN_SYSTEM_ACT, [view], prompt, "", self.act_max_tokens, "line")
                lat = time.time() - t_vlm
                self._log(f"[VLM 输出] 耗时={lat:.2f}s 原始输出全文: {raw!r}")
                data = extract_json(raw)
                text = json_to_command(data) if data else ""
                self._log(f"[VLM 解析] JSON={data} -> 命令={text!r}")
                if not text or text == "skip":
                    print(f"  [VLM {lat:.1f}s 解析失败] {str(raw)[:60]!r}")
                else:
                    print(f"  [VLM {lat:.1f}s] {str(raw)[:50]!r} -> {text}")
                    self.decisions.append({"el": el, "lat": lat, "cmd": text})
            except Exception as e:
                print("[actor error]", e)
                self._log(f"[VLM 异常] {type(e).__name__}: {e}")
                text = ""

        ops = parse_qwen_program(text, self.brief)
        self._log(f"[step] 解析出的 ops: {ops}")
        if not ops and self.log:
            ops = self._last_good()
            self._log(f"[step] ops 为空，回退到上次有效动作: {ops}")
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
            self._log(f"[send] 无 ops -> skip")
            return Action("skip", {})
        comp = ProgramCommandCompiler(self.width, self.height, self.table, self.pointer, self.cropper.box)
        action = comp.compile(ops, self.use_sequence)
        self.pointer = (comp.px, comp.py)
        self.last_tool = action.tool
        cmd = "; ".join(str(o)[:40] for o in ops)
        self.log.append({"t": el, "cmd": cmd, "change": None, "ops": ops})
        self.log = deque(list(self.log)[-8:], maxlen=8)
        print(f"  [动作] t={el:.1f}s -> {action.tool} | {cmd[:50]}")
        self._log(f"[send] 最终 Action: {action.tool} {action.params}")
        return action

    def _last_good(self):
        for e in reversed(list(self.log)):
            if e["ops"] and e["change"] is not None and e["change"] >= STATIC_DISTANCE:
                self._log(f"[last_good] 找到上次有效动作: {e['cmd']} (change={e['change']:.4f})")
                return e["ops"]
        self._log("[last_good] 没找到有效动作")
        return None
