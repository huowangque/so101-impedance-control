"""一次持续前推的本地提示与确认。只观察读数，不修改控制器或发送串口指令。"""

from collections import deque
from threading import Event

from upright_control import BASE, HZ

# 与 run12 同一标记点。以下距离仅控制屏幕提示，不改变平衡点或驱动。
ANCHOR = BASE / "series_read01.json"
WHOLE_ANCHOR = BASE / "run32" / "inspect_after.json"
TARGET_MM = 20.0
HOLD_S = 3.0
OBSERVE_S = 4.0
APPROACH_S = 8.0


class WholeArmCue:
    """整臂试推持续到操作者按 END。事件只控制退出，控制律不读取它。"""

    def __init__(self):
        self.end = Event()
        self.stage = "balance"
        self.t_start = self.t_end = None
        self.remaining = None
        self.baseline = deque(maxlen=HZ // 5)

    def observe_rest(self, x):
        self.baseline.append(x)

    def update(self, x, stamp):
        if self.t_start is None:
            self.t_start = stamp
            self.origin = sum(self.baseline) / len(self.baseline)
            self.stage = "explore"
        return 1000.0 * (x - self.origin)

    def finished(self, stamp):
        if self.t_start is None or not self.end.is_set():
            return False
        self.t_end = stamp
        return True

    def audit(self):
        return {"push_start_ns": self.t_start, "end_ns": self.t_end, "prompt_s": None}


class HoldCue:
    def __init__(self):
        self.clear = Event()
        self.baseline = deque(maxlen=HZ // 5)
        self.stage = "balance"
        self.t_start = self.t_hold = self.t_release = self.t_clear = None
        self.peak = 0.0
        self.reason = None
        self.remaining = 0.0

    def observe_rest(self, x):
        self.baseline.append(x)

    def update(self, x, stamp):
        """时间来自反馈包中点。计时结束只提示松手，必须现场确认才结束交互。"""
        if self.t_start is None:
            if len(self.baseline) != self.baseline.maxlen:
                raise RuntimeError("缺少手推前的静止参考")
            self.origin = sum(self.baseline) / len(self.baseline)
            self.stage = "approach"
            self.t_start = stamp
        mm = 1000.0 * (x - self.origin)
        self.peak = max(self.peak, mm)
        if self.stage in ("approach", "hold"):
            reason = None
            if mm >= 23.0:
                reason = "distance_cue"
            elif mm < -4.0:
                reason = "reverse"
            elif self.peak >= 7.0 and self.peak - mm >= 4.0:
                reason = "early_return"
            elif self.stage == "approach":
                self.remaining = APPROACH_S - (stamp - self.t_start) * 1e-9
                if self.remaining <= 0:
                    reason = "approach_expired"
                elif mm >= 16.0:
                    self.t_hold = stamp
                    self.stage = "hold"
                    self.remaining = HOLD_S
            else:
                self.remaining = HOLD_S - (stamp - self.t_hold) * 1e-9
                if self.remaining <= 0:
                    reason = "hold_elapsed"
            if reason:
                self.clear.clear()
                self.reason = reason
                self.t_release = stamp
                self.stage = "let_go"
                self.remaining = 0.0
        elif self.stage == "let_go" and self.clear.is_set():
            self.stage = "observe"
            self.t_clear = stamp
            self.remaining = OBSERVE_S
        elif self.stage == "observe":
            self.remaining = max(0.0, OBSERVE_S - (stamp - self.t_clear) * 1e-9)
        return mm

    def finished(self, stamp):
        return self.t_clear is not None and stamp - self.t_clear >= int(OBSERVE_S * 1e9)

    def audit(self):
        return {
            "target_mm": TARGET_MM,
            "planned_hold_s": HOLD_S,
            "push_start_ns": self.t_start,
            "hold_start_ns": self.t_hold,
            "let_go_ns": self.t_release,
            "clear_ack_read_ns": self.t_clear,
            "let_go_reason": self.reason,
            "peak_forward_mm": self.peak,
        }
