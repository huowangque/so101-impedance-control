"""本机肩轴在 2%–4% 短脉冲范围内做电流跟踪与固定占空比配对。无需假设力矩常数。"""

import argparse
from dataclasses import dataclass
from pathlib import Path

from current_feedback import CurrentFeedback
from joint_control import CurrentPI
from pwm_response import WARMUP, PERIOD, WIDTH, run

# 根据实测占空比和延后 1 帧的电流幅值插值得到，单位为千分之一占空比。
BIAS = {2.:24, 3.5:31}
MODEL_SIGN = -1
KP, KI = 2., 100.   # duty/A, duty/(A s)
SLEW = 5           # 每次最多修正 0.5 个百分点


@dataclass(frozen=True)
class Trial:
    pair: int
    target_ma: float
    closed: bool

    @property
    def nominal(self):
        if self.target_ma == 0:
            return 0
        sign = 1 if self.target_ma > 0 else -1
        return MODEL_SIGN * sign * BIAS[abs(self.target_ma)]


def plan():
    """同一方向和目标的两次从相同占空比起步。每一目标的先后次序交替。"""
    cases = []
    for block in range(4):
        cases.append(Trial(-1,0.,False))
        for j, target in enumerate((2.,-3.5,3.5,-2.)):
            pi_first = (block+j) % 2 == 1
            cases.extend(Trial(block*4+j, target, closed) for closed in (pi_first,not pi_first))
    return cases


class Study:
    fields = ("pair", "control", "target_ma", "nominal", "measured_ma", "error_ma",
              "feedback_index", "mean_age_ms", "integral", "limited")

    def __init__(self, width=WIDTH):
        if width not in (WIDTH, 2*WIDTH):
            raise ValueError("仅支持 32 或 64 ms 的短脉冲")
        self.width = width
        self.trials = plan()
        self.commands = tuple(tr.nominal for tr in self.trials)

    def update(self, row, prev):
        if row["cycle"] < 0:
            return 0
        trial = self.trials[row["cycle"]]
        row.update(pair=trial.pair, control="pi" if trial.closed else "fixed",
                   target_ma=trial.target_ma, nominal=trial.nominal)
        if not row["command"]:
            return 0
        age = (row["index"]-WARMUP) % PERIOD
        return self.regulate(row, prev, age)

    def regulate(self, row, prev, age, *, kp=KP):
        """同向连续段只在起始时清空窗口和积分，允许段内改变目标。"""
        if age == 0:
            self.sense = CurrentFeedback("load",5,max_gap_ms=8)
            self.pi = CurrentPI(kp,KI)
            self.last_ns = None
        # 回读驱动通常比主机指令晚 1 拍，电流再晚 1 拍。前 3 拍仅用前馈。
        if age < 3:
            return row["nominal"]
        polarity = 1 if row["nominal"] > 0 else -1
        load = prev["load_raw"]
        if load*polarity <= 0 or abs(load)>40:
            raise RuntimeError("受控脉冲期间驱动反馈的方向或大小不符")
        t = (prev["current_start_ns"]+prev["current_end_ns"])//2
        signal = self.sense.update(t, prev["current_ma"], load)
        dt = 0. if self.last_ns is None else (t-self.last_ns)*1e-9
        self.last_ns = t
        if dt > .008:
            raise RuntimeError("电流反馈间隔超过 8 ms")
        measured = MODEL_SIGN*signal.mean_ma
        error_ma = row["target_ma"]-measured
        row.update(measured_ma=measured,error_ma=error_ma,feedback_index=prev["index"],
                   mean_age_ms=signal.age_ms)
        if row["control"] == "fixed":
            return row["nominal"]
        last = abs(prev["command"])
        duty, limited = self.pi.step(
            MODEL_SIGN*polarity*error_ma/1000.,dt,
            max(20,last-SLEW)/1000.,min(40,last+SLEW)/1000.,bias=abs(row["nominal"])/1000.)
        row.update(integral=self.pi.integral,limited=int(limited))
        return polarity*round(duty*1000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("check","collect"))
    parser.add_argument("--pose",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--pulse-ms", type=int, choices=(32,64), default=32)
    args = parser.parse_args()
    if args.mode=="collect" and not args.out:
        parser.error("采集需要新的 --out 目录")
    run(args.mode,args.pose,args.out,Study(args.pulse_ms//2))
