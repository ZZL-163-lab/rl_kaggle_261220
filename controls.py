"""控制层：菜单逃脱(MenuEscapeManager) + 开始候选 + 卡死自救。"""
from dataclasses import dataclass

from .config import MENU_MATCH_THRESH, MIN_INK
from .protocol import sanitize_action
from .vision import Scene, find_screen_buttons


def build_start_candidates(brief):
    """生成"逃脱标题/菜单画面"的有序候选动作列表 (tool, params, label)。"""
    cands, seen = [], set()

    def add(tool, params, label):
        if label not in seen:
            seen.add(label)
            cands.append((tool, params, label))

    for k in brief.explicit_start_keys:
        add("press_key", {"key": k}, f"tap {k}")
    if brief.mouse or not brief.explicit_start_keys:
        for y in (500, 620, 420, 720, 320):
            add("click", {"x": 500, "y": y, "button": "left"}, f"click 500,{y}")
        for x in (320, 680):
            for y in (500, 650):
                add("click", {"x": x, "y": y, "button": "left"}, f"click {x},{y}")
    for k in (*brief.start_keys, "Space", "Enter", "Escape"):
        add("press_key", {"key": k}, f"tap {k}")
    return cands


@dataclass
class LearnedEscape:
    """记住的一个"菜单 -> 游戏"逃脱动作。"""
    scene: Scene
    tool: str
    params: dict
    label: str
    fails: int = 0


class MenuEscapeManager:
    """菜单/GameOver 逃脱：开场静态画面依次试开始候选，成功后记住（下次直接重放）。"""

    def __init__(self, brief, *, opening_window_s=3.0, start_patience_s=8.0,
                 escape_every_steps=2, escape_change_thresh=0.08, max_escapes=6,
                 max_attempts=20):
        self.brief = brief
        self.opening_window_s = opening_window_s
        self.start_patience_s = start_patience_s
        self.escape_every_steps = escape_every_steps
        self.escape_change_thresh = escape_change_thresh
        self.max_escapes = max_escapes
        self.max_attempts = max_attempts
        self.attempts = 0              # 已经尝试的逃脱次数（防永远抢跑）
        self.opening_scene = None
        self.opening_retired = False
        self.live_motion_accum_s = 0.0
        self.on_menu = False
        self.menu_since = 0.0
        self.menu_step_count = 0
        self.cand_idx = 0
        self.candidates = build_start_candidates(brief)
        self.escapes = []
        self.pending = None
        self.last_replay_t = -10.0
        self._matched_learned = None
        self._latest_jpeg = None

    def observe(self, now_s, scene, jpeg_bytes, static_s, is_moving_now):
        """更新"现在在不在菜单"的判定。"""
        if self.pending is not None:
            p = self.pending
            diff = scene.frame_diff(p["scene"])
            if p["passed_t"] is None:
                if diff >= self.escape_change_thresh:
                    p["passed_t"] = now_s
                elif now_s - p["sent_t"] > 2.8:
                    if p.get("learned_ref") is not None:
                        p["learned_ref"].fails += 1
                    self.pending = None
            else:
                if not is_moving_now and (now_s - p["passed_t"]) > 2.8:
                    self.pending = None
                elif is_moving_now and (now_s - p["passed_t"]) >= 1.0:
                    self._record_escape(p["scene"], p["tool"], p["params"], p["label"])
                    self.pending = None
        if not self.opening_retired and self.opening_scene is None and now_s <= self.opening_window_s:
            if len(scene.ink()) >= MIN_INK * len(scene.buckets):
                self.opening_scene = scene
        matches_opening = (not self.opening_retired and self.opening_scene is not None
                           and scene.ink_match(self.opening_scene) >= MENU_MATCH_THRESH)
        if matches_opening and is_moving_now:
            self.live_motion_accum_s += 0.2
            if self.live_motion_accum_s >= 1.5:
                self.opening_retired = True
                matches_opening = False
        elif not matches_opening:
            self.live_motion_accum_s = 0.0
        matched_learned = None
        if static_s >= 0.4:
            for esc in self.escapes:
                if esc.fails < 2 and scene.ink_match(esc.scene) >= MENU_MATCH_THRESH:
                    matched_learned = esc
                    break
        is_menu = matches_opening or (matched_learned is not None)
        if is_menu and not self.on_menu:
            self.menu_since = now_s
            self.menu_step_count = 0
            self.cand_idx = 0
        self.on_menu = is_menu
        self._matched_learned = matched_learned
        self._latest_jpeg = jpeg_bytes

    def _record_escape(self, scene, tool, params, label):
        for esc in self.escapes:
            if esc.scene.ink_match(scene) >= MENU_MATCH_THRESH:
                esc.tool, esc.params, esc.label, esc.fails = tool, dict(params), label, 0
                return
        self.escapes.append(LearnedEscape(scene=scene, tool=tool, params=dict(params), label=label))
        if len(self.escapes) > self.max_escapes:
            self.escapes.pop(0)

    def maybe_step_action(self, now_s, scene, width, height):
        """在菜单上时返回逃脱动作，否则 None。试满 max_attempts 次就放弃（交给 VLM）。"""
        from gga.protocol import Action
        if not self.on_menu:
            return None
        # 修复：试够了就放弃菜单逃脱，避免永远抢跑堵死 VLM
        if self.attempts >= self.max_attempts:
            self.on_menu = False
            return None
        if self._matched_learned is not None and (now_s - self.last_replay_t) >= 1.2:
            esc = self._matched_learned
            self.last_replay_t = now_s
            self.attempts += 1
            action = sanitize_action(esc.tool, esc.params, width, height, coords_are_normalized=True)
            self.pending = {"scene": scene, "tool": esc.tool, "params": dict(esc.params),
                            "label": esc.label, "sent_t": now_s, "passed_t": None, "learned_ref": esc}
            return action, f"memory:{esc.label}"
        self.menu_step_count += 1
        if (self.menu_step_count - 1) % self.escape_every_steps != 0:
            return Action("skip", {}), "menu_wait"
        dynamic = []
        if self.brief.explicit_start_keys:
            k0 = self.brief.explicit_start_keys[0]
            dynamic.append(("press_key", {"key": k0}, f"tap {k0}"))
        if self.brief.mouse or not self.brief.explicit_start_keys:
            try:
                for bx, by in find_screen_buttons(self._latest_jpeg, limit=4):
                    dynamic.append(("click", {"x": bx, "y": by, "button": "left"}, f"btn {bx},{by}"))
            except Exception:
                pass
        all_cands = dynamic + [c for c in self.candidates if c not in dynamic]
        tool, params, label = all_cands[self.cand_idx % len(all_cands)]
        self.cand_idx += 1
        self.attempts += 1
        action = sanitize_action(tool, params, width, height, coords_are_normalized=True)
        self.pending = {"scene": scene, "tool": tool, "params": dict(params), "label": label,
                        "sent_t": now_s, "passed_t": None, "learned_ref": None}
        return action, f"start:{label}"


def safe_unstick_probes(brief):
    """画面卡死时依次试的动作（不含危险的 r/Escape，除非说明书点名）。"""
    probes = ["click 500 500", "tap Enter", "tap Space", "click 500 620",
              "click 500 760", "click 500 380", "hold ArrowRight 600; tap ArrowUp", "click 500 880"]
    if brief.wasd and not brief.arrows:
        probes.insert(5, "hold d 600; tap w")
    if "r" in brief.explicit_letters:
        probes.insert(4, "tap r")
    if "Escape" in brief.named_keys:
        probes.append("tap Escape")
    return probes
