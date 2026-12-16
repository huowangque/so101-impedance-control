"""SO-101 弯臂定点。起降位置环，悬空五轴 PWM 电流环，结束前按实测角接回。"""

import argparse
import csv
import gc
import json
import time
from dataclasses import asdict
from itertools import count
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
from types import SimpleNamespace

import numpy as np

import arm
import fixed_point as fp
import free_return as fr
import pwm_arm as pa
import shoulder_session as sh
from arm import JOINTS
from current_feedback import PWM_REVERSE_BIT, decode_current_ma
from forearm_law import make_law
from sustained_push import ANCHOR as HOLD_ANCHOR
from sustained_push import HOLD_S, OBSERVE_S, HoldCue, WholeArmCue
from upright_control import (
    DEG,
    FEEDBACK_TRIP_MA,
    HZ,
    JOINT_GAINS,
    LIMITS,
    NAMES,
    PROFILES,
    SPEED_GUARD_DPS,
    STS_PWM_FULL_SCALE,
    ContinuousGains,
    DitherGains,
    ForearmGains,
    JointSpeed,
    LowerDampingGains,
    ReliefGains,
    Run34Gains,
    Run37Gains,
    SofterGains,
    WholeArmGains,
    YieldGains,
    parameters,
    target_angles,
)
from upright_route import PUSH_SECONDS, PoseCheck, plan, start_anchor

IDS = [1, 2, 3, 4, 5]
PERIOD = 1_000_000_000 // HZ
BALANCE = 2
REMOVE = 2
CAPTURE = 2
GUARD_DEG = 0.8
COLUMNS = (
    "pass_id",
    "frame",
    "phase",
    "elapsed_s",
    "read_ns",
    "end_ns",
    "write_ns",
    "written_ns",
    "late_us",
    "before_wait_ns",
    "wake_ns",
    "peak_deg",
    "speed_axis",
    "speed_deg_s",
    "peak_ma",
    "max_temp_c",
    "min_voltage_v",
    "error",
    "x_m",
    "x0_m",
    "vx_m_s",
    "force_n",
    "js_m",
    "je_m",
    "dither_nm",
    "slow_correction_nm",
    "recoil_detected",
    "return_active",
    "return_elapsed_s",
    "yield_fraction",
    "effective_k",
    "effective_b",
    "soften_fraction",
    "damping_reduction",
    "let_go",
    "hold_stage",
    "forward_mm",
    "tip_error_mm",
    "tip_trim",
    *(f"{kind}_{axis}_{unit}" for axis in "xyz" for kind, unit in (("tip", "m"), ("target", "m"))),
    *(
        j + "_" + k
        for j in JOINTS
        for k in (
            "word",
            "count",
            "load",
            "current_raw",
            "current_ma",
            "temperature",
            "voltage",
            "status",
            *NAMES,
        )
    ),
)


class ContinuousLog:
    """单独写入连续试推记录。控制线程不格式化 CSV，也不等待磁盘。"""

    def __init__(self, writer):
        self.writer = writer
        self.pending = SimpleQueue()
        self.error = None
        self.thread = Thread(target=self.consume, name="so101-csv", daemon=True)
        self.thread.start()

    def consume(self):
        try:
            while (row := self.pending.get()) is not None:
                self.writer.writerow(row)
        except (OSError, csv.Error, TypeError, ValueError) as exc:
            self.error = exc

    def append(self, row):
        if self.error is not None:
            raise RuntimeError("试推日志写入失败") from self.error
        self.pending.put(row)

    def finish(self):
        self.pending.put(None)
        self.thread.join()
        if self.error is not None:
            raise RuntimeError("试推日志写入失败") from self.error


class HardwareStop(RuntimeError):
    """电气故障不触发自动再使能。"""


def send(robot, commands, *, trial=None, whole_arm=False):
    valid = (
        len(commands) == 5 and all(type(u) is int and abs(u) <= STS_PWM_FULL_SCALE for u in commands)
        if whole_arm
        else fr.valid_commands(commands, torque_current=trial is fr.WIDE or trial is fr.TEN_CM)
    )
    if not valid:
        raise ValueError("五轴 PWM 指令超限")
    words = [abs(u) | (PWM_REVERSE_BIT if u < 0 else 0) for u in commands]
    robot.link.sync_write_register(IDS, "goal_time", words, retries=0)


def read(robot, *, pwm, row=None):
    start = time.monotonic_ns()
    frames = robot.read_sts_feedback()
    end = time.monotonic_ns()
    angle = []
    loads = []
    currents = []
    fault = None
    for j in JOINTS:
        f = frames[j]
        c = robot.calibration[j]
        u = f.load
        ma = decode_current_ma(f.current_raw)
        count = (f.position - c.homing_offset) % 4096 if pwm else f.position
        if row is not None:
            for k, v in zip(
                (
                    "word",
                    "count",
                    "load",
                    "current_raw",
                    "current_ma",
                    "temperature",
                    "voltage",
                    "status",
                ),
                (f.position, count, u, f.current_raw, ma, f.temperature_c, f.voltage_v, f.status),
                strict=True,
            ):
                row[j + "_" + k] = v
        if not 0 <= f.position < 4096 or not c.range_min < count < c.range_max:
            fault = fault or f"{j} 位置读数超出行程 {count}"
        if abs(ma) >= FEEDBACK_TRIP_MA:
            fault = fault or f"{j} 实测电流 {ma:g} mA，停发阈值 {FEEDBACK_TRIP_MA:g} mA"
        if f.status or f.voltage_v < 10:
            fault = fault or f"{j} 状态 {f.status}, {f.voltage_v:.1f} V, {ma} mA"
        angle.append(count)
        loads.append(u)
        currents.append(ma)
    if row is not None:
        row.update(
            read_ns=start,
            end_ns=end,
            peak_ma=max(map(abs, currents)),
            max_temp_c=max(f.temperature_c for f in frames.values()),
            min_voltage_v=min(f.voltage_v for f in frames.values()),
        )
    if fault:
        raise HardwareStop(fault)
    if end - start > 8_000_000:
        raise RuntimeError("五轴总线回读超过 8 ms")
    return np.array(angle, dtype=int), loads, currents, (start + end) // 2


def raw5(robot, key):
    return [int(x) for x in fp.ac.ordered(sh.raw(robot, key))]


def check_disabled(robot):
    if any(raw5(robot, "torque_enable")) or raw5(robot, "lock") != [1] * 5:
        raise HardwareStop("使能或掉电保存锁不符")


def set_mode(robot, mode):
    check_disabled(robot)
    if any(raw5(robot, "goal_time")):
        raise HardwareStop("切模式前 PWM 目标尚未清零")
    robot.link.sync_write_register(IDS, "operating_mode", [mode] * 5, retries=0)
    if raw5(robot, "operating_mode") != [mode] * 5:
        raise HardwareStop(f"未能切换至模式 {mode}")


class Session:
    """先做一次无人接触的转换和接回，再按选择开放有限时间的轻推窗口。"""

    position_held = True

    def __init__(self, stream, audit, push=False, *, tuning=JOINT_GAINS, cue=None, trial=None):
        automatic = trial is not None
        if automatic and (push or cue is not None or trial.tuning != tuning):
            raise ValueError("自动回位不接受手推或其他配置")
        self.trial = trial
        self.outbound = self.trial.outbound() if automatic else []
        self.whole_arm = isinstance(tuning, WholeArmGains) and isinstance(cue, WholeArmCue)
        self.limits = (
            (STS_PWM_FULL_SCALE,) * 5 if self.whole_arm else trial.tuning.pwm if automatic else LIMITS
        )
        self.writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        self.writer.writeheader()
        self.audit = audit
        self.tuning = tuning
        self.target = target_angles(tuning)
        self.cue = cue
        self.anchor = HOLD_ANCHOR if isinstance(cue, HoldCue) else start_anchor(tuning)
        self.geometry = PoseCheck()
        self.profile = next(key for key, kind in PROFILES.items() if type(tuning) is kind)
        if automatic:
            self.anchor = self.trial.anchor
            self.profile = "free_return"
            self.audit["return_blend_m"] = list(fr.BLEND)
            self.audit["automatic_trial"] = asdict(self.trial)
        self.once = isinstance(tuning, DitherGains)
        self.audit.update(profile=self.profile, gains=asdict(tuning), manual_offset_stop_deg=None)
        self.audit["feedback_trip_ma"] = FEEDBACK_TRIP_MA
        self.push = push
        self.cal = parameters()
        self.pwm_on = False

    def check_device_protection(self, robot):
        # STS 地址 19 的 BIT2 是舵机自己的过热卸载。只读，不设置温度阈值。
        masks = raw5(robot, "unloading_condition")
        self.audit.update(temperature_source="servo_status", unloading_condition=masks)
        if any(not mask & 0x04 for mask in masks):
            raise HardwareStop("舵机内置卸载配置已改变，保持断使能")

    def enter(self, robot, record, center):
        # 此时五轴静止、仍由位置环承重。
        record["pre"] = pa.require(robot, active=JOINTS)
        counts, _, _, _ = read(robot, pwm=False)
        if np.max(abs(counts - center)) * DEG > 0.35:
            raise RuntimeError("切换前姿态发生变化")
        record["position_before"] = counts.tolist()
        self.position_held = False
        record["disable_ns"] = time.monotonic_ns()
        robot.disable_torque(JOINTS)
        set_mode(robot, pa.PWM_MODE)
        # 仅在全部进入 PWM 且确认无残留驱动后才使能。
        record["pwm_off"] = pa.require(robot, pwm_axes=JOINTS)
        for _ in range(2):
            off, load, _, _ = read(robot, pwm=True)
            if np.max(abs(off - counts)) > 3 or any(load):
                raise RuntimeError("关节坐标切换或断使能漂移不符")
        record["pwm_before"] = off.tolist()
        if time.monotonic_ns() - record["disable_ns"] > 35_000_000:
            raise RuntimeError("切换等待过长")
        self.pwm_on = True
        robot.enable_torque(JOINTS)
        record["enable_ns"] = time.monotonic_ns()

    def recapture(self, robot, record, last, *, hold):
        # 先撤 PWM、确认断使能再切换，禁止在原始编码器坐标下写位置。
        record["leave_ns"] = time.monotonic_ns()
        try:
            if self.pwm_on:
                send(robot, [0] * 5)
        finally:
            robot.disable_torque(JOINTS, num_retry=3)
            self.pwm_on = False
        modes = raw5(robot, "operating_mode")
        if any(modes):
            if not all(m in (pa.PWM_MODE, pa.POSITION_MODE) for m in modes):
                raise HardwareStop("退出时模式异常")
            set_mode(robot, pa.POSITION_MODE)
        record["off"] = pa.require(robot)
        if not hold:
            return None
        current, _, _, _ = read(robot, pwm=False)
        if np.max(abs(current - last)) * DEG > 0.8:
            raise RuntimeError("接回时位置改变过快，保持关闭")
        # 目标是模式恢复后刚刚读取的当前位置，不重发进入时的旧目标。
        record["hold_position"] = current.tolist()
        robot.link.sync_write_register(IDS, "goal_position", current.tolist(), retries=0)
        record["hold_ns"] = time.monotonic_ns()
        if raw5(robot, "goal_position") != current.tolist():
            raise HardwareStop("原位保持目标回读不符")
        enabled = raw5(robot, "torque_enable")
        if not any(enabled):
            check, _, _, _ = read(robot, pwm=False)
            if np.max(abs(check - current)) > 2:
                raise RuntimeError("接回原位前已经移动")
            robot.enable_torque(JOINTS)
        record["held"] = pa.require(robot, active=JOINTS)
        self.position_held = True
        return current

    def control(self, robot, op, route, origin, center, law, record, pass_id, trial, t0):
        total = (CAPTURE if not trial else BALANCE + PUSH_SECONDS + REMOVE) * HZ
        if self.outbound:
            total = self.trial.seconds * HZ
            start_angles = law.old.copy()
        cue = self.cue if trial else None
        speeds = JointSpeed() if self.whole_arm else None
        deadline = time.monotonic_ns()
        last_cmd = [0] * 5
        prior_cmd = last_cmd
        prev_stamp = None
        initial = []
        last_counts = center
        let_go = False
        for n in range(total) if cue is None else count():
            if cue is not None and prev_stamp is not None and cue.finished(prev_stamp):
                break
            phase = (
                "restore"
                if self.outbound
                else "check"
                if not trial
                else "balance"
                if n < BALANCE * HZ
                else "push"
                if cue is not None or n < (BALANCE + PUSH_SECONDS) * HZ
                else "remove"
            )
            row = {"pass_id": pass_id, "frame": n, "phase": phase}
            self.frame_count += 1
            if not self.whole_arm:
                self.rows.append(row)
            try:
                row["before_wait_ns"] = time.monotonic_ns()
                wait = deadline - row["before_wait_ns"]
                if wait > 0:
                    time.sleep(wait / 1e9)
                row["wake_ns"] = time.monotonic_ns()
                op.poll()
                start = time.monotonic_ns()
                row["late_us"] = (start - deadline) // 1000
                if start - deadline > 8_000_000:
                    raise RuntimeError(f"定点调度超期 {row['late_us'] / 1000:.2f} ms")
                deadline = max(deadline + PERIOD, start + PERIOD // 2)
                elapsed = (start - t0) / 1e9
                row["elapsed_s"] = elapsed
                counts, loads, ma, stamp = read(robot, pwm=True, row=row)
                if prev_stamp is not None and stamp - prev_stamp > 8_000_000:
                    raise RuntimeError("采样间隔超过 8 ms")
                prev_stamp = stamp
                if max(abs(counts - last_counts)) * DEG > 0.8:
                    raise RuntimeError("单帧位置变化过大")
                # 单帧跳读不能成为退出时对照的最后可信位置。
                self.last = counts
                last_counts = counts
                for j, u, prev, older, limit in zip(
                    JOINTS, loads, last_cmd, prior_cmd, self.limits, strict=True
                ):
                    if abs(u) > limit or u not in (prev, older):
                        raise RuntimeError(f"{j} 驱动读回 {u} 与 {prev}/{older} 不匹配")
                offsets = abs(counts - center) * DEG
                deviation = float(max(offsets))
                row["peak_deg"] = deviation
                if phase in ("check", "balance"):
                    initial.append(counts)
                    if deviation >= GUARD_DEG:
                        raise RuntimeError("无接触漂移达到 0.8°")
                    if (
                        n == BALANCE * HZ - 1
                        and np.max(np.ptp(initial[-HZ // 2 :], axis=0)) * DEG > 0.35
                    ):
                        raise RuntimeError("无接触姿态仍在漂移")
                angle = route.angles((counts - origin) * route.signs)
                self.geometry.inspect(angle)
                if self.outbound:
                    fr.corridor(angle, law.reference, start_angles)
                cmd, measures = law.step(angle, loads, ma, stamp)
                row.update(law.task)
                for j in JOINTS:
                    row.update({j + "_" + s: v for s, v in zip(NAMES, measures[j], strict=True)})
                velocity = np.rad2deg(law.velocity)
                if speeds is not None:
                    fit = speeds.update(angle, stamp)
                    if phase == "push":
                        velocity = speeds.guard(velocity, fit, loads)
                fastest = int(np.argmax(abs(velocity)))
                row.update(speed_axis=JOINTS[fastest], speed_deg_s=float(velocity[fastest]))
                # 连续手推阶段，速度用于阻尼和记录。起降、空载接管与无人实验保留原保护。
                if (
                    not (self.whole_arm and phase == "push")
                    and abs(velocity[fastest]) > SPEED_GUARD_DPS
                ):
                    raise RuntimeError(
                        f"{JOINTS[fastest]} 实测速度 {velocity[fastest]:+.2f}°/s，超过 {SPEED_GUARD_DPS:g}°/s"
                    )
                if n % 125 == 100 and raw5(robot, "torque_enable") != [1] * 5:
                    raise HardwareStop("定点使能状态变化")
                op.poll()
                row["write_ns"] = time.monotonic_ns()
                if row["write_ns"] - start > 8_000_000:
                    raise RuntimeError("反馈计算超时")
                if n == 0 and row["write_ns"] - record["disable_ns"] > 40_000_000:
                    raise RuntimeError("PWM 接管间隙超过 40 ms")
                send(robot, cmd, trial=self.trial, whole_arm=self.whole_arm)
                row["written_ns"] = time.monotonic_ns()
                prior_cmd, last_cmd = last_cmd, cmd
                if n == 0:
                    record["first_pwm_ns"] = row["written_ns"]
                stage_changed = False
                if cue is not None:
                    if phase == "balance":
                        cue.observe_rest(row["x_m"])
                    else:
                        previous = cue.stage
                        row["forward_mm"] = cue.update(row["x_m"], stamp)
                        stage_changed = previous != cue.stage
                        let_go = cue.stage in ("let_go", "observe", "withdraw")
                        if cue.stage == "observe":
                            row["phase"] = phase = "remove"
                        if stage_changed:
                            print(
                                "SUSTAINED", cue.stage, round(row["forward_mm"], 1), "mm", flush=True
                            )
                    row["hold_stage"] = cue.stage
                elif self.outbound:
                    row["forward_mm"] = 1000.0 * (row["x_m"] - row["x0_m"])
                elif self.once:
                    # 只改变提示，控制律始终以同一固定点计算。提示一次后不再亮绿灯。
                    if phase == "push" and not let_go and deviation >= 1.25:
                        let_go = True
                        record["let_go_frame"] = n
                        print("LET GO  /  Remove pad", flush=True)
                else:
                    let_go = (
                        bool(np.any(offsets >= (1.25, 3.5, 1.25, 1.25, 1.25)))
                        if law.point
                        else deviation >= 1.25
                    )
                row["let_go"] = int(let_go)
                if n % 10 == 0 or stage_changed:
                    left = (
                        ((BALANCE + PUSH_SECONDS) * HZ - n) / HZ
                        if phase == "push"
                        else (total - n) / HZ
                    )
                    if cue is not None:
                        left = (BALANCE * HZ - n) / HZ if phase == "balance" else cue.remaining
                    op.progress(
                        {
                            "phase": phase,
                            "elapsed_s": elapsed,
                            "remaining": left,
                            "peak_ma": row["peak_ma"],
                            "max_temp_c": row["max_temp_c"],
                            "movement_deg": deviation,
                            "joint_deg": angle - law.reference
                            if isinstance(cue, WholeArmCue)
                            else None,
                            "pad_mm": 1000 * (row["x_m"] - row["x0_m"]) if law.point else None,
                            "let_go": let_go,
                            "once": self.once,
                            "hold_stage": row.get("hold_stage"),
                            "forward_mm": row.get("forward_mm"),
                            "tip_error_mm": row.get("tip_error_mm"),
                            "tip_delta_mm": [
                                1000 * (row["tip_" + a + "_m"] - row["target_" + a + "_m"])
                                for a in "xyz"
                            ]
                            if "tip_error_mm" in row
                            else None,
                            "current_mode": True,
                        }
                    )
                if cue is None and n in (0, BALANCE * HZ, (BALANCE + PUSH_SECONDS) * HZ):
                    print("PWM", pass_id, phase, flush=True)
            except BaseException as e:
                row["error"] = str(e)
                raise
            finally:
                if self.whole_arm:
                    self.continuous_log.append(row)
        if initial:
            record["drift_deg"] = float(max(abs(np.array(initial) - center).max(axis=0)) * DEG)

    def run(self, robot, route, origin, eq, op, t0):
        self.rows = []
        self.frame_count = 0
        equilibrium = self.rest_eq if self.outbound else eq
        reference = origin + equilibrium * route.signs
        takeover = origin + eq * route.signs
        target = takeover.copy()
        self.audit["reference_position"] = reference.tolist()
        self.audit["reference_deg"] = route.angles(equilibrium).tolist()
        self.audit["passes"] = []
        old_gc = gc.isenabled()
        if self.whole_arm:
            self.continuous_log = ContinuousLog(self.writer)
        try:
            for number, trial in enumerate([False, True] if self.push else [False], 1):
                op.poll()
                if self.outbound:
                    ref, start = route.angles(equilibrium), route.angles(eq)
                    # 两端的静止和目标跟踪已由位置环分别核对。保留实测差值，不按名义偏移截断。
                    self.audit["offset_deg"] = (start - ref).tolist()
                    self.audit["takeover_deg"] = start.tolist()
                    law = fr.FreeReturn(
                        ref,
                        start,
                        calibration=self.cal,
                        torque_current=self.trial.torque_current,
                        slow_friction=self.trial.slow_friction,
                    )
                else:
                    law = make_law(route.angles(eq), calibration=self.cal, tuning=self.tuning)
                record = {"pass_id": number, "push_enabled": trial}
                if isinstance(self.tuning, Run37Gains):
                    record["gripperframe_target_m"] = law.target.tolist()
                self.audit["passes"].append(record)
                self.last = takeover.copy()
                hold = True
                gc.disable()
                try:
                    self.enter(robot, record, takeover)
                    self.control(robot, op, route, origin, takeover, law, record, number, trial, t0)
                except HardwareStop:
                    hold = False
                    raise
                finally:
                    if not self.position_held:
                        target = self.recapture(robot, record, self.last, hold=hold)
                    if old_gc:
                        gc.enable()
                print("已在实测角接回位置保持", target.tolist(), flush=True)
                if not trial and self.push:
                    # 第一轮只验证接回。第二轮使用同一参考，禁止自动挪动平衡点。
                    checks = []
                    for _ in range(15):
                        time.sleep(0.04)
                        op.poll()
                        now, _, _, _ = read(robot, pwm=False)
                        checks.append(now)
                        if np.max(abs(now - reference)) * DEG > 0.35:
                            raise RuntimeError("接回位置偏移，取消试推")
                    if np.max(np.ptp(checks, axis=0)) * DEG > 0.25:
                        raise RuntimeError("接回后位置未静止")
            current = (target - origin) * route.signs
            self.audit["checked_center_steps"] = self.geometry.center_path(route, current)
            return current
        finally:
            if old_gc:
                gc.enable()
            if self.cue is not None:
                self.audit["sustained"] = self.cue.audit()
            if self.whole_arm:
                self.continuous_log.finish()
            else:
                self.writer.writerows(self.rows)


class Panel(fp.Panel):
    def __init__(self, seconds, cue=None):
        super().__init__(seconds)
        self.cue = cue
        self.shown_stage = None
        self.root.title("SO-101  /  Current feedback")
        self.root.geometry("740x490+60+65")
        self.info.configure(wraplength=690, height=5)
        self.title.configure(font=("Sans", 20, "bold"))

    def progress(self, row):
        if isinstance(self.cue, WholeArmCue):
            if row.get("hold_stage") == "explore":
                self.show_whole(row)
                return
            if row["phase"] == "clear" and self.shown_stage == "explore":
                self.shown_stage = "clear"
                self.down.config(text="LOWER", command=self.confirm, state="disabled")
        if row["phase"] in ("offset", "restore"):
            returning = row["phase"] == "restore"
            self.bar["value"] = min(row["elapsed_s"], self.duration)
            self.title.config(
                text=("Auto return" if returning else "Moving forward") + "  /  HANDS OFF",
                fg="#80cbff",
            )
            detail = (
                f"Forward offset  {row['forward_mm']:+.1f} mm"
                if returning
                else "Moving to the release pose."
            )
            self.info.config(
                text=f"{detail}\n{row['remaining']:.1f} s remaining. Do not push. Stay clear."
            )
            return
        if not row.get("current_mode"):
            super().progress(row)
            return
        if row.get("hold_stage") in ("approach", "hold", "let_go", "observe"):
            self.show_hold(row)
            return
        phase = row["phase"]
        offset = row["movement_deg"]
        title = "HANDS OFF   /   First hold + switch check"
        desc = "Verifying gravity compensation. Do not touch the arm."
        color = "#80cbff"
        if phase == "balance":
            title = "HANDS OFF   /   Checking balance"
            desc = "Wait for green PUSH."
        elif phase == "push":
            title = f"PUSH   /   {row['remaining']:.1f} s"
            color = "#68efbf"
            desc = "Use a soft pad on the forearm shell. Nudge gently, then let go."
            if row["pad_mm"] is not None:
                desc = f"Forearm  {row['pad_mm']:+.1f} mm.  Gently nudge with a pad, then let go."
            if row["once"]:
                title = "PUSH ONCE   /   Gently, then let go"
                desc = f"Forearm  {row['pad_mm']:+.1f} mm.  One brief nudge with a soft pad."
            if row["let_go"]:
                title = "LET GO   /   Watch the return"
                color = "#ffca63"
                desc = "Remove the pad. Stay clear."
        elif phase == "remove":
            title = "HANDS OFF   /   Remove pad"
            color = "#ffca63"
            desc = "Returning to position hold. Wait for LOWER."
        self.bar["value"] = min(self.duration, row["elapsed_s"])
        self.title.config(text=title, fg=color)
        self.info.config(
            text=desc
            + f"\nMax offset  {offset:.2f} deg   |   {row['peak_ma']:.1f} mA   |   {row['max_temp_c']} C"
        )

    def show_whole(self, row):
        if self.shown_stage != "explore":
            self.shown_stage = "explore"
            self.down.config(text="END", command=self.end_test, state="normal")
            label = (
                "PUSH   /   Soft push + return"
                if row.get("tip_error_mm") is not None
                else "PUSH   /   Five joints"
            )
            self.title.config(text=label, fg="#68efbf")
            self.bar["value"] = 0
        if self.cue.end.is_set():
            return
        if row.get("tip_error_mm") is not None:
            dx, dy, dz = row["tip_delta_mm"]
            self.info.config(
                text=(
                    f"Gripper error   {row['tip_error_mm']:.1f} mm   /   Trip {FEEDBACK_TRIP_MA:g} mA\n"
                    f"X {dx:+.1f}    Y {dy:+.1f}    Z {dz:+.1f} mm\n"
                    "Soft pad on forearm only. Remove pad before END."
                )
            )
            return
        values = "    ".join(
            f"{name} {x:+.1f}"
            for name, x in zip(
                ("Base", "Shoulder", "Elbow", "Wrist", "Roll"), row["joint_deg"], strict=True
            )
        )
        self.info.config(
            text="Soft pad only. Let go to feel the return. Repeat as needed.\n"
            "Remove pad and let the arm settle before END.\n\n" + values + "  deg"
        )

    def end_test(self):
        self.down.config(state="disabled")
        self.title.config(text="Ending   /   Stay clear", fg="#ffca63")
        self.cue.end.set()

    def show_hold(self, row):
        stage = row["hold_stage"]
        mm = row["forward_mm"]
        left = row["remaining"]
        color = "#68efbf"
        if stage == "approach":
            title = "PUSH SLOWLY   /   Soft pad only"
            desc = "Gently push the forearm forward toward 20 mm. Do not force."
        elif stage == "hold":
            title = f"HOLD HERE   /   {left:.1f} s"
            desc = "Do not push farther. Let go early if needed."
        elif stage == "let_go":
            title = "LET GO   /   Remove pad"
            color = "#ffc666"
            desc = "Move hands and pad away. Then click HANDS CLEAR."
            if self.shown_stage != stage:
                self.down.config(text="HANDS CLEAR", command=self.cue.clear.set, state="normal")
        else:
            title = f"HANDS OFF   /   Watch return   {left:.1f} s"
            color = "#80cbff"
            desc = "Stay clear. Wait for LOWER."
            if self.shown_stage != stage:
                self.down.config(state="disabled", text="LOWER", command=self.confirm)
        self.shown_stage = stage
        self.title.config(text=title, fg=color)
        self.bar["value"] = min(row["elapsed_s"], self.duration)
        self.info.config(text=f"Forearm   {mm:+.1f} mm\n{desc}")


def auto_plan(report, trial=fr.SHORT):
    steps = trial.outbound()
    result = plan(report, trial.tuning, anchor=trial.anchor, outbound=steps)
    result.update(
        push_s=0,
        offset_s=len(steps) / fp.HZ,
        offset_deg=float(steps[-1][1] * DEG),
        current_return_s=trial.seconds,
    )
    return result


def collect(path, out, push, *, tuning=JOINT_GAINS, sustained=False, trial=None):
    automatic = trial is not None
    if automatic and (push or sustained or trial.tuning != tuning):
        raise ValueError("自动回位不接受手推或其他配置")
    if sustained and (not push or not isinstance(tuning, LowerDampingGains)):
        raise ValueError("持续按住试验只使用 run12 的五轴控制")
    whole = isinstance(tuning, WholeArmGains)
    if whole and (
        not push
        or sustained
        or automatic
        or tuning not in (WholeArmGains(), Run34Gains(), Run37Gains())
    ):
        raise ValueError("整臂试推使用独立的五轴配置")
    cue = WholeArmCue() if whole else HoldCue() if sustained else None
    anchor = HOLD_ANCHOR if sustained else None
    proposed = sh.read_json(path)
    planned = auto_plan(proposed, trial) if automatic else plan(proposed, tuning, anchor=anchor)
    out.mkdir(parents=True, exist_ok=False)
    ui = Panel(
        planned["up_s"]
        + planned["down_s"]
        + (planned["offset_s"] + trial.seconds if automatic else CAPTURE)
        + (BALANCE + 1 if whole else BALANCE + PUSH_SECONDS + REMOVE + 1 if push else 0),
        cue=cue,
    )
    message = "No commands sent."
    audit = {}
    try:
        ui.begin(
            False,
            title="run37   /   Soft push + return"
            if isinstance(tuning, Run37Gains)
            else "run34   /   Five-axis impedance"
            if isinstance(tuning, Run34Gains)
            else "5-axis impedance  /  Soft pad"
            if whole
            else "Auto return  /  NO PUSH"
            if automatic
            else "Forearm / Slow push + hold"
            if sustained
            else "Forearm / Lower damping"
            if isinstance(tuning, LowerDampingGains)
            else "Forearm / Softer reach"
            if isinstance(tuning, SofterGains)
            else "Forearm / Continuous spring"
            if isinstance(tuning, ContinuousGains)
            else "Forearm / Forward yield"
            if isinstance(tuning, YieldGains)
            else "Forearm / Outward relief"
            if isinstance(tuning, ReliefGains)
            else "Forearm + shoulder dither"
            if isinstance(tuning, DitherGains)
            else "Forearm spring + damping"
            if isinstance(tuning, ForearmGains)
            else "5-axis gravity + impedance",
            description=(
                "Empty arm. Stay clear. Wait for PUSH. Soft pad on forearm only. Keep power cut ready."
                if isinstance(tuning, Run37Gains)
                else "Continuous impedance. Wait for PUSH. Soft pad only. Remove pad before END. Power cut ready."
                if whole
                else f"Auto return ~{trial.nominal_mm} mm, 9 s. Shoulder / elbow PWM up to 9.1% / 6%. No pushing. Power cut ready."
                if automatic and trial.torque_current
                else f"Empty arm, base secure, power cut ready. Raise, move forward ~{trial.nominal_mm} mm, return under current control for {trial.seconds} s. No pushing."
                if automatic
                else "Empty arm, base secure, power cut ready. Wait for green. Hold near 20 mm for 3 s, then let go."
                if sustained
                else f"{HZ / (2 * tuning.half_steps):.1f} Hz shoulder dither. Wait for PUSH ONCE. Soft pad only."
                if push and isinstance(tuning, DitherGains)
                else "Bent pose. Wait for green PUSH. Soft pad only."
                if push
                else "Automatic balance test only. Hands off."
            ),
            stop_text="STOP / HOLD IF AVAILABLE",
        )
        report = sh.snapshot(sh.PORT, out / "before.json")
        arm.check_delta(proposed["servo_deg"], report["servo_deg"], 0.25, "启动前起点改变")
        if any(np.ptp([f["present_position"]["raw"] for f in report["arm_frames"]], axis=0) > 2):
            raise ValueError("启动前未静止")
        details = auto_plan(report, trial) if automatic else plan(report, tuning, anchor=anchor)
        if sustained:
            details.update(push_s=None, hold_s=HOLD_S, observe_s=OBSERVE_S, operator_confirmation=True)
        if whole:
            details.update(push_s=None, end_button=True)
        pa.dump(out / "plan.json", dict(**details, manual_push=push))

        def acquire(op):
            nonlocal message
            robot = sh.PositionFollower(
                SimpleNamespace(port=sh.PORT, serial_profile=fp.ac.REFERENCE, max_tracking_deg=3.0)
            )
            robot.connect(timeout_s=0.008)
            try:
                message = "If release is uncertain, cut servo power."
                pa.require(robot)
                with (
                    (out / "travel.csv").open("x", newline="") as travel,
                    (out / "current.csv").open("x", newline="") as control,
                ):
                    session = Session(control, audit, push, tuning=tuning, cue=cue, trial=trial)
                    fp.execute(robot, report, op, ui.lower, travel, station=session)
                audit["completed"] = True
            except BaseException as exc:
                audit["error"] = str(exc)
                print("Stopped:", exc, flush=True)
                raise
            finally:
                try:
                    audit["after"] = pa.require(robot)
                finally:
                    robot.disconnect()
                    pa.dump(out / "audit.json", audit)
                final = sh.snapshot(sh.PORT, out / "after.json")
                if any(m["operating_mode"] for m in final["motors"].values()):
                    raise RuntimeError("退出时模式异常")
                message = "All six axes off. PWM zero and position mode verified."
                print(message, flush=True)

        fp.es.supervised(ui, acquire)
        if automatic:
            from upright_report import summarize

            result = summarize(out)["return_only"]
            message += f"\nCurrent control  {result['initial_mm']:.1f} to {result['final_mm']:.1f} mm."
            print("PWM return only", result, flush=True)
    except BaseException as exc:
        print(exc, flush=True)
        ui.finish(message + "\nSession interrupted.")
        raise
    ui.finish(message)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("check", "collect"))
    ap.add_argument("--pose", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    interaction = ap.add_mutually_exclusive_group()
    interaction.add_argument(
        "--whole-arm", action="store_true", help="连续五轴关节阻抗，移开后点 END 结束试推"
    )
    interaction.add_argument(
        "--auto-return",
        nargs="?",
        const="65",
        choices=tuple(fr.TRIALS),
        help="无人接触，按前臂预期偏移毫米数选择回程",
    )
    interaction.add_argument(
        "--push", action="store_true", help="通过无接触接管和接回检查后开放软垫轻推窗口"
    )
    interaction.add_argument(
        "--sustained", action="store_true", help="run12 前臂约 20 mm 保持 3 秒，操作员确认已移开"
    )
    group = ap.add_mutually_exclusive_group()
    for flag, profile, description in (
        ("--forearm", "forearm", "前臂水平弹簧阻尼"),
        ("--dither", "balanced", "前臂阻抗叠加肩轴近中心约 10 Hz 交替微动"),
        ("--relief", "relief", "约 8.9 Hz 微动，向外减小回拉，确认回弹后短时补偿"),
        ("--forward", "continuous", "前臂向前让位，反向恢复，定点不变"),
        ("--softer", "softer", "保留起步和回弹，减小前臂后段向外让位的回拉"),
        ("--lower-damping", "lower_damping", "继续推出时降低阻尼，回弹段不变"),
    ):
        group.add_argument(flag, action="store_const", const=profile, dest="profile", help=description)
    args = ap.parse_args()
    if args.whole_arm:
        if args.profile:
            ap.error("整臂试推不可混用其他配置")
        args.profile = "whole_arm_37"
    if args.auto_return and args.profile:
        ap.error("自动回位使用独立的固定配置")
    if args.sustained:
        if args.profile not in (None, "lower_damping"):
            ap.error("持续按住试验只支持 --lower-damping")
        args.profile = "lower_damping"
    trial = fr.TRIALS.get(args.auto_return)
    tuning = trial.tuning if args.auto_return else PROFILES[args.profile or "joint"]()
    if args.mode == "collect":
        if not args.out:
            ap.error("指定空输出目录")
        collect(
            args.pose,
            args.out,
            args.push or args.sustained or args.whole_arm,
            tuning=tuning,
            sustained=args.sustained,
            trial=trial,
        )
    else:
        report = sh.read_json(args.pose)
        details = (
            auto_plan(report, trial)
            if args.auto_return
            else plan(report, tuning, anchor=HOLD_ANCHOR if args.sustained else None)
        )
        if args.sustained:
            details.update(push_s=None, hold_s=HOLD_S, observe_s=OBSERVE_S, operator_confirmation=True)
        if args.whole_arm:
            details.update(push_s=None, end_button=True)
        print(json.dumps(details, indent=2))
