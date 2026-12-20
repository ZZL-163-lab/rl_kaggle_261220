"""后台教练：线程池里跑慢思考（多帧+分数→策略备注），与主 actor 并行。"""
import threading
from concurrent.futures import ThreadPoolExecutor

from .config import COACH_THINK_TOKENS


class EpochBackgroundCoach:
    """线程安全的、按 epoch 隔离的后台规划器。"""

    def __init__(self, client, *, coach_think=False, coach_think_tokens=COACH_THINK_TOKENS):
        self.client = client
        self.coach_think = bool(coach_think)
        self.coach_think_tokens = max(0, int(coach_think_tokens))
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="coach")
        self._lock = threading.Lock()
        self._active_epoch = 0
        self.current = None

    def available(self, epoch):
        with self._lock:
            return self.current is None or self.current.done() or self._active_epoch != epoch

    def start(self, epoch, asked_el, request):
        def _run():
            system, images, prompt, prefill, max_new, mode = request[:6]
            out = self.client.generate(system, images, prompt, prefill, max_new, mode)
            return epoch, asked_el, str(out or "")

        with self._lock:
            self._active_epoch = epoch
            self.current = self.pool.submit(_run)
            return self.current

    def close(self):
        self.pool.shutdown(wait=False)
