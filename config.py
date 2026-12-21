"""所有常量与超参数集中在这里。改阈值/换模型/调参都改这个文件。"""
import re

# ---------- 画面 / 检测阈值 ----------
PERCEPTION_GRID = (96, 60)      # Scene 感知网格
INK_SHARE = 0.10
MIN_INK = 0.01
STATIC_DISTANCE = 0.004        # 画面变化小于此 = 判定"没动"
MENU_MATCH_THRESH = 0.60       # 菜单匹配阈值

# ---------- 动作 / 宏 ----------
QWEN_TRAIL_HOLD_MS = 1600      # 最后一个 hold 无 ms 时的默认时长
QWEN_MAX_PROGRAM_MS = 5000     # sequence 宏最长时长
QWEN_IMG_SIDE = 1024           # 喂模型前截图边长
QWEN_BIG_CHANGE = 0.22         # 画面剧变阈值
QWEN_UNSTICK_AFTER = 12        # 连续 N 步画面没动 -> 卡死自救（放宽，兼容慢节奏/回合制）
QWEN_COMMIT_MAX_S = 1.5        # 宏最多占用时长
MENU_MAX_ATTEMPTS = 20         # 菜单逃脱最多试 N 次，超了就放弃、交给 VLM

# ---------- 裁剪 ----------
QWEN_CROP_TOL = 20
QWEN_CROP_MIN_CUT = 0.15
QWEN_CROP_MIN_SIDE = 0.20
QWEN_CROP_MARGIN = 0.03
QWEN_UPSCALE_TO = 448

# ---------- Coach ----------
QWEN_COACH_STALE_S = 12.0
QWEN_COACH_THINK_STALE_S = 16.0
QWEN_SCENE_CHANGE_COACH_STALE_S = 8.0
COACH_THINK_TOKENS = 1500
COACH_ACT_MAX_AGE_S = 12.0
QWEN_ANTILOOP_TEMP = 0.35

# ---------- 模型 ----------
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"   # 换模型只改这里
USE_4BIT = True                              # True=用 bitsandbytes 4-bit 量化（T4 单卡能放 7B，约6GB）
EPISODE_MINUTES = 1                          # 每局时长（分钟）

# ---------- 键名 ----------
ARROWS = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
WASD = ("w", "s", "a", "d")

KEY_ALIASES = {
    "space": "Space", "spacebar": "Space", "enter": "Enter", "return": "Enter",
    "esc": "Escape", "escape": "Escape", "tab": "Tab", "shift": "Shift",
    "ctrl": "Control", "control": "Control", "backspace": "Backspace",
    "up": "ArrowUp", "arrowup": "ArrowUp", "down": "ArrowDown", "arrowdown": "ArrowDown",
    "left": "ArrowLeft", "arrowleft": "ArrowLeft", "right": "ArrowRight", "arrowright": "ArrowRight",
}
FORBIDDEN_KEYS = frozenset({"F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10",
                            "F11", "F12", "Meta", "Alt", "AltLeft", "AltRight", "AltGraph"})

# 命令语言里的"鼠标按键"同义词
LMB_WORDS = frozenset({"mouse", "lmb", "mouseleft", "leftmouse", "leftclick", "mouse1", "leftbutton", "lclick"})
RMB_WORDS = frozenset({"rmb", "mouseright", "rightmouse", "rightclick", "mouse2", "rightbutton"})
VERBS = frozenset({"click", "lclick", "rclick", "rightclick", "dblclick", "doubleclick", "clicks",
                   "move", "hover", "aim", "drag", "swipe", "scroll", "wheel", "tap", "press",
                   "key", "hold", "keys", "wait", "sleep", "idle", "type", "skip", "noop"})
NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
