"""低位五轴一起做固定前馈和电流 PI 配对。正负号均为驱动方向。"""

import csv
from collections import defaultdict
from math import sqrt

import pwm_arm as pa
from current_feedback import CurrentFeedback
from joint_control import CurrentPI
from pulse_current import KI, KP, SLEW

WIDTH = 8  # 250 Hz, 32 ms
ELBOW = pa.JOINTS[2]


def fit():
    """从各轴单独驱动的记录估计 I = b (|PWM| / 30)^2，仅用于初值。"""
    values = defaultdict(list)
    for name in ("pulse01", "pulse02", "pulse03"):
        with (pa.ROOT / name / "samples.csv").open() as f:
            for r in csv.DictReader(f):
                j = pa.JOINTS[int(r["axis"]) - 1]
                if j == ELBOW and name == "pulse01":  # 当时没有垫块
                    continue
                u = int(r["phase"])
                if u and 1 <= int(r["age"]) <= 6 and not r["error"] and int(r[j + "_load"]) == u:
                    values[j, u > 0].append(((u / 30) ** 2, float(r[j + "_ma"])))
    return {key: sum(x * y for x, y in s) / sum(x * x for x, _ in s) for key, s in values.items()}


def sequence():
    yield ("rest", 0.0, 0)
    for block in range(2):
        for i, target in enumerate((2.0, -2.0, 3.25, -3.25)):
            order = ("fixed", "pi") if (block + i) % 2 == 0 else ("pi", "fixed")
            for mode in order:
                yield mode, target, WIDTH
        yield ("rest", 0.0, 0)


class Regulator:
    def __init__(self, target_ma, coefficient, limit):
        self.sign = 1 if target_ma > 0 else -1
        self.target = target_ma
        self.limit = limit
        self.bias = min(limit - 2, max(22, round(30 * sqrt(abs(target_ma) / coefficient))))
        self.feedback = CurrentFeedback("load", 5, max_gap_ms=8)
        self.loop = CurrentPI(KP, KI)
        self.time = None

    def update(self, j, mode, age, row, prev):
        row[j + "_target_ma"] = self.target
        row[j + "_pwm_ff"] = self.sign * self.bias
        if age < 2:
            return self.sign * self.bias
        # 只用已完成的反馈，上一拍的读数对应再前一拍的输出。
        t = (prev["read_ns"] + prev["end_ns"]) // 2
        load = prev[j + "_load"]
        if not 0 < load * self.sign <= self.limit:
            raise RuntimeError(f"{j} 驱动方向或幅值不符")
        dt = 0.0 if self.time is None else (t - self.time) * 1e-9
        if dt > 0.008:
            raise RuntimeError("反馈间隔大于 8 ms")
        self.time = t
        estimate = self.feedback.update(t, prev[j + "_ma"], load)
        row[j + "_mean_ma"] = estimate.mean_ma
        if mode == "fixed" or age < 3:
            return self.sign * self.bias
        previous = abs(prev[j + "_command"])
        u, _ = self.loop.step(
            self.sign * (self.target - estimate.mean_ma) / 1000,
            dt,
            max(20, previous - SLEW) / 1000,
            min(self.limit, previous + SLEW) / 1000,
            bias=self.bias / 1000,
        )
        row[j + "_integral"] = self.loop.integral
        return self.sign * round(1000 * u)


class Study:
    title = "5-axis current PI vs fixed PWM"
    description = "Supported, 3.04 s. 32 ms pulses, 4% max. No position hold. Hands off."

    def __init__(self):
        self.coeff = fit()
        self.events = list(sequence())
        self.duration = pa.CYCLE * len(self.events) / pa.HZ

    def groups(self):
        yield tuple(pa.JOINTS), self.events

    def output(self, axes, spec, age, row, prev):
        mode, target, width = spec
        if age >= width:
            return [0] * len(axes)
        if not age:
            self.reg = {}
            for j in axes:
                # 肘轴反向脉冲后曾持续下沉，本轮只给它正向驱动。
                ref = abs(target) if j == ELBOW else target
                self.reg[j] = Regulator(ref, self.coeff[j, ref > 0], 35 if j == ELBOW else 40)
        return [self.reg[j].update(j, mode, age, row, prev) for j in axes]


if __name__ == "__main__":
    pa.cli(Study())
