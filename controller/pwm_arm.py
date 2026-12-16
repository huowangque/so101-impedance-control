"""本机五轴 STS 总线的低位 PWM 接入。锁保持 1，夹爪不写，所有输出显式清零复原。"""

import argparse
import csv
import json
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import arm
import arm_compliance as ac
import pwm_response as pwm
import shoulder_session as sh
from arm import JOINTS
from current_feedback import decode_current_ma
from first_connect import DEG_PER_COUNT as DEG
from serial_position import PositionFollower
from servo_io import POSITION_MODE, PWM_MODE

ROOT = sh.ROOT / "runs/current_arm"
HZ = 250
PERIOD_NS = 1_000_000_000 // HZ
CYCLE = 40
PULSES = (0, 25, -25, -30, 30, 40, -40, 0, -40, 40, 30, -30, -25, 25, 0)
TRAVEL = 0.9
LOG_FIELDS = (
    "i",
    "phase",
    "step",
    "axis",
    "age",
    "write_ns",
    "written_ns",
    "read_ns",
    "end_ns",
    "late_us",
    "max_temp",
    "min_v",
    "error",
)
CHANNELS = (
    "command",
    "word",
    "position",
    "raw",
    "ma",
    "load",
    "temp",
    "v",
    "status",
    "target_ma",
    "mean_ma",
    "pwm_ff",
    "integral",
)
HEADER = LOG_FIELDS + tuple(j + "_" + k for j in JOINTS for k in CHANNELS)


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def low(report):
    servo, q, _ = ac.check_report(report)
    if not (-100 < q[1] < -79 and 70 < q[2] < 92):
        raise ValueError("起点需折叠在低位")
    if any(r["lock"] != 1 for r in report["motors"].values() if "lock" in r):
        raise ValueError("锁状态异常")
    return servo, ac.geometry(report, q)


def registers(robot):
    return {
        k: list(sh.raw(robot, k).values())
        for k in ("operating_mode", "torque_enable", "lock", "goal_time", "status")
    }


def require(robot, pwm_axes=(), active=()):
    values = registers(robot)
    expected = {
        "operating_mode": [PWM_MODE if j in pwm_axes else POSITION_MODE for j in JOINTS],
        "torque_enable": [int(j in active) for j in JOINTS],
        "lock": [1] * 5,
        "goal_time": [0] * 5,
        "status": [0] * 5,
    }
    if values != expected:
        raise RuntimeError(f"寄存器与预期不符 {values}")
    return values


def ids(axes):
    return [JOINTS.index(j) + 1 for j in axes]


def send(robot, axes, commands, *, wrist_return=False):
    if len(axes) != len(commands):
        raise ValueError("轴数和输出数量不符")
    # 仅腕俯仰正向回位支路能申请额外幅度，其他轴和旧实验仍走原编码器。
    words = [
        c if wrist_return and j == sh.WRIST and type(c) is int and 40 < c <= 52 else pwm.encode(c)
        for j, c in zip(axes, commands, strict=True)
    ]
    robot.link.sync_write_register(ids(axes), "goal_time", words, retries=0)


def feedback(robot, axes, base, row):
    row["read_ns"] = time.monotonic_ns()
    frames = robot.read_sts_feedback()
    row["end_ns"] = time.monotonic_ns()
    row["max_temp"] = max(f.temperature_c for f in frames.values())
    row["min_v"] = min(f.voltage_v for f in frames.values())
    pos = {}
    for j, f in frames.items():
        word = f.position
        if j in axes:
            if not 0 <= word < 4096:
                raise RuntimeError(f"{j} 非单圈原码 {word}")
            pos[j] = (word - robot.calibration[j].homing_offset) % 4096
        else:
            pos[j] = word
        ma = decode_current_ma(f.current_raw)
        row.update(
            {
                j + "_" + k: x
                for k, x in zip(
                    CHANNELS[1:9],
                    (word, pos[j], f.current_raw, ma, f.load, f.temperature_c, f.voltage_v, f.status),
                    strict=True,
                )
            }
        )
    for j, f in frames.items():
        if f.status or row["max_temp"] >= 55 or row["min_v"] < 10:
            raise RuntimeError(f"{j} 状态 {f.status}，最高 {row['max_temp']}°C，最低 {row['min_v']} V")
        if abs(row[j + "_ma"]) >= 100 or abs(f.load) > 60:
            raise RuntimeError(f"{j} 电流或驱动回读越限")
        if abs(pos[j] - base[j]) * DEG >= TRAVEL:
            raise RuntimeError(f"{j} 相对低位变化 {(pos[j] - base[j]) * DEG:.3f}°")
    return pos


@contextmanager
def temporary_pwm(robot, axes, base, op, audit):
    """只动选定轴。写模式前和使能前分别核验，读回旧坐标验证每轴 PWM 原码。"""
    if not axes or len(set(axes)) != len(axes) or not set(axes) <= set(JOINTS):
        raise ValueError("无效的臂关节组")
    require(robot)
    pre = {}
    before = feedback(robot, (), base, pre)
    op.poll()
    armed = False
    entry = {"axes": list(axes), "before": before, "off_frames": []}
    audit.append(entry)
    try:
        robot.link.sync_write_register(ids(axes), "operating_mode", [PWM_MODE] * len(axes), retries=0)
        require(robot, axes)
        for _ in range(10):
            row = {}
            restored = feedback(robot, axes, base, row)
            entry["off_frames"].append(row)
            for j in axes:
                if abs(restored[j] - before[j]) > 2 or row[j + "_load"]:
                    raise RuntimeError(f"{j} 零偏或驱动不符，未使能")
        op.poll()
        armed = True
        robot.enable_torque(axes)
        require(robot, axes, axes)
        yield
    finally:
        try:
            if armed:
                send(robot, axes, [0] * len(axes))
        finally:
            robot.disable_torque(axes, num_retry=3)
            end = registers(robot)
            if any(end["torque_enable"]) or any(end["goal_time"]) or end["lock"] != [1] * 5:
                raise RuntimeError(f"清零和断使能待检查 {end}")
            changed = [j for j in axes if end["operating_mode"][JOINTS.index(j)] == PWM_MODE]
            if changed:
                robot.link.sync_write_register(
                    ids(changed), "operating_mode", [POSITION_MODE] * len(changed), retries=0
                )
            entry["restored"] = require(robot)
            print(axes, "已复读确认 PWM 0、使能 0、模式 0、锁 1", flush=True)


class Probe:
    title = "PWM / one axis at a time"

    def __init__(self, axes=JOINTS):
        self.axes = tuple(axes)
        if not self.axes or len(set(axes)) != len(self.axes):
            raise ValueError("请指定不重复的关节")
        self.duration = len(PULSES) * CYCLE * len(axes) / HZ
        self.description = f"IDs {ids(self.axes)} separately. 4% max, 24 ms pulses. Stay clear."

    def groups(self):
        for j in self.axes:
            yield (j,), [(str(u), u, 6) for u in PULSES]

    def output(self, axes, spec, age, row, prev):
        _, u, width = spec
        return [u if age < width else 0]


def stream(robot, axes, base, op, writer, study, events, clock0):
    cycle = getattr(study, "cycle", CYCLE)
    check_drive = getattr(study, "check_drive", None)
    deadline = time.monotonic_ns()
    old = None
    last = [0] * len(axes)
    since = None
    for k, spec in enumerate(events):
        phase, _, width = spec
        for age in range(cycle):
            row = {
                "i": k * cycle + age,
                "phase": phase,
                "step": k,
                "age": age,
                "axis": ",".join(map(str, ids(axes))),
            }
            try:
                values = study.output(axes, spec, age, row, old)
                if age >= width and any(values):
                    raise RuntimeError("窗口外输出")
                for j, u in zip(axes, values, strict=True):
                    row[j + "_command"] = u
                left = deadline - time.monotonic_ns()
                if left > 0:
                    time.sleep(left * 1e-9)
                op.poll()
                now = time.monotonic_ns()
                row["late_us"] = (now - deadline) // 1000
                if now - deadline > 8_000_000 or (
                    since is not None and now - since > width * PERIOD_NS + 8_000_000
                ):
                    raise RuntimeError("控制周期或脉冲超时")
                deadline = max(now + PERIOD_NS // 2, deadline + PERIOD_NS)
                if values != last or age in (0, width):
                    row["write_ns"] = time.monotonic_ns()
                    send(robot, axes, values, wrist_return=row.get("wrist_return", False))
                    row["written_ns"] = time.monotonic_ns()
                    if since is None and any(values):
                        since = row["write_ns"]
                    if not any(values):
                        since = None
                feedback(robot, axes, base, row)
                if time.monotonic_ns() - now > 8_000_000:
                    raise RuntimeError("总线回读超期")
                for j, val, previous in zip(axes, values, last, strict=True):
                    read = row[j + "_load"]
                    if age >= width + 3 and read:
                        raise RuntimeError(f"{j} 清零后驱动未归零")
                    if check_drive:
                        check_drive(j, previous, val, read)
                    elif 3 <= age < width and (val * read <= 0 if val else read != 0):
                        raise RuntimeError(f"{j} 驱动符号不符")
                if (age + 3) % CYCLE == 0:
                    op.progress_pwm((now - clock0) * 1e-9, row)
                old, last = row, values
            except BaseException as exc:
                row["error"] = str(exc)
                raise
            finally:
                writer.writerow(row)


def record(robot, report, op, log, study, audit):
    servo, _ = low(report)
    sh.check_start(robot, SimpleNamespace(servo=servo))
    base = sh.raw(robot, "present_position")
    audit["base"] = base
    audit["groups"] = []
    if hasattr(study, "prepare"):
        study.prepare(report)
    writer = csv.DictWriter(log, fieldnames=HEADER + getattr(study, "fields", ()))
    writer.writeheader()
    start = time.monotonic_ns()
    for axes, events in study.groups():
        with temporary_pwm(robot, axes, base, op, audit["groups"]):
            stream(robot, axes, base, op, writer, study, events, start)
        log.flush()
    audit["final"] = require(robot)


class Panel(sh.Panel):
    def progress_pwm(self, elapsed, row):
        self.title.config(text="PWM test    /    ID " + row["axis"])
        self.info.config(
            text=f"{elapsed:.1f} s     {row['max_temp']} C     {row['min_v']:.1f} V\nHands off. Automatic zero + release."
        )
        self.bar["value"] = elapsed


def collect(report, out, study):
    servo, _ = low(report)
    out.mkdir(parents=True, exist_ok=False)
    ui = Panel(study.duration)
    ui.root.title("SO-101  /  PWM bus")
    tmp = out / "samples.csv.partial"
    message = "No commands sent."
    try:
        ui.begin(False, title=study.title, description=study.description, stop_text="STOP AND ZERO")
        before = sh.snapshot(sh.PORT, out / "before.json")
        now, _ = low(before)
        arm.check_delta(servo, now, 0.25, "低位起点改变")
        if (
            abs(before["motors"]["6"]["present_position"] - report["motors"]["6"]["present_position"])
            > 10
        ):
            raise ValueError("夹爪开度改变")

        def work(op):
            nonlocal message
            robot = PositionFollower(
                SimpleNamespace(port=sh.PORT, serial_profile=ac.REFERENCE, max_tracking_deg=1.0)
            )
            robot.connect(timeout_s=0.008)
            audit = {}
            try:
                with tmp.open("x", newline="") as log:
                    message = "If release is uncertain, cut servo power."
                    record(robot, before, op, log, study, audit)
            finally:
                try:
                    audit["final"] = require(robot)
                finally:
                    robot.disconnect()
                    dump(out / "audit.json", audit)
                    final = sh.snapshot(sh.PORT, out / "after.json")
                if any(v["operating_mode"] for v in final["motors"].values()):
                    raise RuntimeError("模式复原不完整")
                message = "All six axes off. PWM zero and position mode verified."
                print(message, flush=True)

        pwm.supervised(ui, work)
        tmp.rename(out / "samples.csv")
    except BaseException as exc:
        print(exc, flush=True)
        ui.finish(message + "\nSession interrupted.")
        raise
    ui.finish(message)


def cli(study):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "collect"))
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    if isinstance(study, Probe):
        parser.add_argument("--ids", nargs="+", type=int, choices=range(1, 6))
    args = parser.parse_args()
    if getattr(args, "ids", None):
        study = Probe([JOINTS[i - 1] for i in args.ids])
    report = sh.read_json(args.pose)
    print("低位检查", low(report), "采样秒数", study.duration, flush=True)
    if args.mode == "collect":
        if not args.out:
            parser.error("需要新的 --out 目录")
        collect(report, args.out, study)


if __name__ == "__main__":
    cli(Probe())
