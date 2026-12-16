"""本机 SO-101 ID 2 的短时开环 PWM 响应测量。保留锁，结束时清零、释放并复原模式。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import csv
from dataclasses import replace
import json
from pathlib import Path
import time
from types import SimpleNamespace

import arm
from current_feedback import PWM_REVERSE_BIT
from first_connect import DEFINITION, DEG_PER_COUNT
from identify_joint import check_path
from servo_io import POSITION_MODE, PWM_MODE
from shoulder_session import (EXTRA, JOINTS, PORT, PROFILE, SHOULDER, PositionFollower, Panel,
                              check_start, encoder_pose, raw, read_feedback, read_json, snapshot)

# 0 是原位对照。相邻脉冲之间驱动指令归零，绝不以手扶住的姿态起步。
COMMANDS = (0, 20, -20, -20, 20, 0, -30, 30, 30, -30, 0,
            40, -40, -40, 40, 0, 40, -40, -40, 40, 0)
HZ = 500
WARMUP, PERIOD, WIDTH, END = 250, 125, 16, 125
COUNT = WARMUP + len(COMMANDS)*PERIOD + END
TRAVEL_DEG = 1.
COLUMNS = ("index", "cycle", "edge", "command", "write_start_ns", "write_end_ns",
           "current_start_ns", "current_end_ns", "position_word", "position", "current_raw", "current_ma",
           "voltage_v", "status", "lateness_us", "on_us", *(j+"_meas_deg" for j in JOINTS), *EXTRA, "error")


def encode(counts):
    if type(counts) is not int or abs(counts) > 40:
        raise ValueError("本次占空比上限为 4%")
    return abs(counts) | (PWM_REVERSE_BIT if counts < 0 else 0)


def pulse(index, commands=COMMANDS, width=WIDTH):
    cycle, offset = divmod(index-WARMUP, PERIOD)
    if not 0 <= cycle < len(commands):
        return -1, "", 0
    edge = "on" if offset == 0 else "off" if offset == width else ""
    return cycle, edge, commands[cycle] if offset < width else 0


def schedule(study):
    """产生每拍目标和所属区间。空窗保留复查模式、驱动以及刷新面板的时间。"""
    if study is not None and hasattr(study, "windows"):
        yield from [(-1, "", 0, 0, -1)] * WARMUP
        for cycle, (nominal, width) in enumerate(study.windows):
            gap = study.gaps[cycle] if hasattr(study, "gaps") else PERIOD
            if gap < 1:
                raise ValueError("两个驱动段间必须有清零拍")
            for age in range(width + gap):
                edge = "on" if age == 0 else "off" if age == width else ""
                yield cycle, edge, nominal if age < width else 0, width, age-width
        yield from [(-1, "", 0, 0, -1)] * END
        return
    commands = COMMANDS if study is None else study.commands
    width = WIDTH if study is None else study.width
    for i in range(WARMUP + len(commands)*PERIOD + END):
        yield (*pulse(i, commands, width), width, i % PERIOD)


def read(robot, register):
    return robot.read(register, SHOULDER, normalize=False)


def verify(robot, mode, enabled):
    expect = {"operating_mode": mode, "torque_enable": int(enabled), "goal_time": 0,
              "lock": 1, "status": 0}
    actual = {k: read(robot,k) for k in expect}
    if actual != expect:
        raise RuntimeError(f"肩轴回读不符 {actual}，预期 {expect}")
    return actual


def write_mode(robot, mode):
    # 地址 33 在 EEPROM 区。只在 55 已锁且驱动关闭时试写运行值，绝不解锁。
    if read(robot, "lock") != 1 or read(robot, "torque_enable") != 0:
        raise RuntimeError("保持锁定和断使能后才能切换模式")
    robot.link.sync_write_register([2], "operating_mode", [mode], retries=0)


def write_duty(robot, counts):
    robot.link.sync_write_register([2], "goal_time", [encode(counts)], retries=0)


def restore(robot, armed):
    # 即使清零遇到通信错误，也尝试独立关闭 ID 2。确认关闭后才复原模式。
    try:
        if armed:
            write_duty(robot, 0)
    finally:
        robot.disable_torque([SHOULDER], num_retry=3)
        if read(robot, "operating_mode") == PWM_MODE:
            if read(robot, "goal_time") != 0:
                raise RuntimeError("已关驱动，PWM 寄存器仍非零，请检查供电和通信")
            write_mode(robot, POSITION_MODE)
        verify(robot, POSITION_MODE, False)


def position_count(raw_count, offset):
    """本机 ID 2 在 PWM 模式回传单圈原码。把固件在位置模式中使用的偏移补回来。"""
    if not 0 <= raw_count < DEFINITION.resolution:
        raise ValueError(f"肩轴不是单圈原码 {raw_count}")
    return (raw_count-offset) % DEFINITION.resolution


def observe(robot, row, start, mapping, mode=PWM_MODE):
    frames = read_feedback(robot, row)
    f = frames[SHOULDER]
    count = f.position
    if mode == PWM_MODE:
        count = position_count(f.position, robot.calibration[SHOULDER].homing_offset)
        frames[SHOULDER] = replace(f, position=count)
    row.update(position_word=f.position, position=count, voltage_v=f.voltage_v, status=f.status)
    actual = robot.feedback_angles(frames)
    arm.add_values(row, "meas_deg", arm.to_model(actual, mapping))
    arm.check_delta(actual, start, TRAVEL_DEG, "低位偏移")
    if abs(row["current_ma"]) >= 100. or abs(f.load) > 60:
        raise RuntimeError(f"肩轴瞬时反馈超过本轮上限 {f}")


def stream(robot, start, mapping, panel, writer, study=None):
    stationary_limit = getattr(study, "stationary_limit_deg", None)
    start_angle = arm.to_model(start, mapping)[SHOULDER]
    origin = deadline = time.monotonic_ns()
    on_ns = None
    interval = 1_000_000_000 // HZ
    previous = None
    for i,(cycle, edge, nominal, width, idle_tick) in enumerate(schedule(study)):
        row = dict(index=i, cycle=cycle, edge=edge, command=nominal)
        try:
            counts = nominal if study is None else study.update(row, previous)
            if (not nominal and counts) or (nominal and counts*nominal <= 0):
                raise RuntimeError("窗口外输出或脉冲方向改变")
            row["command"] = counts
            left = deadline - time.monotonic_ns()
            if left > 0:
                time.sleep(left*1e-9)
            panel.poll()
            now = time.monotonic_ns()
            row["lateness_us"] = (now-deadline)//1000
            row["on_us"] = (now-on_ns)//1000 if on_ns is not None else 0
            if now-deadline > 8_000_000 or (on_ns and now-on_ns > width*interval+8_000_000):
                raise RuntimeError(f"反馈周期或脉冲超时，迟到 {row['lateness_us']} us，已驱动 {row['on_us']} us")
            deadline = max(deadline+interval, now+interval//2)
            if edge or (previous is not None and counts != previous["command"]):
                row["write_start_ns"] = time.monotonic_ns()
                if edge:
                    on_ns = row["write_start_ns"] if counts else None
                write_duty(robot, counts)
                row["write_end_ns"] = time.monotonic_ns()
            observe(robot, row, start, mapping)
            if stationary_limit is not None:
                drift = abs(row[SHOULDER+"_meas_deg"]-start_angle)
                if drift >= stationary_limit:
                    raise RuntimeError(f"静止试验偏移 {drift:.3f}°，提前结束")
            if time.monotonic_ns()-now > 8_000_000:
                raise RuntimeError("反馈读取超期")
            # 只传递最新的状态，Tk 重绘由主线程处理。模式核对只在零输出期执行。
            if i % 50 == 25:
                panel.progress_pwm((now-origin)*1e-9, row)
            if not counts and idle_tick == 75:
                verify(robot, PWM_MODE, True)
            if not counts and idle_tick == 100 and abs(row["load_raw"]) > 0:
                raise RuntimeError("零指令期仍有驱动输出")
            previous = row
        except BaseException as error:
            row["error"] = repr(error)
            raise
        finally:
            writer.writerow(row)


def record(robot, start, mapping, panel, log, study=None):
    writer = csv.DictWriter(log, fieldnames=COLUMNS if study is None else COLUMNS + study.fields)
    writer.writeheader()
    if robot.motors[SHOULDER].id != 2:
        raise ValueError("仅适用本机 ID 2 肩俯仰")
    check_start(robot, SimpleNamespace(servo=start))
    verify(robot, POSITION_MODE, False)
    before = {}
    observe(robot, before, start, mapping, POSITION_MODE)
    panel.poll()
    armed = False
    try:
        write_mode(robot, PWM_MODE)
        verify(robot, PWM_MODE, False)
        # 使用保存的偏移预测，禁止用当场两次读数之差重设零点。
        for _ in range(10):
            off = {}
            observe(robot, off, start, mapping)
            if abs(off["position"]-before["position"]) > 2 or off["load_raw"] != 0:
                raise RuntimeError(f"断使能换模式位置或驱动不符 {off}")
        print("换模式前计数、PWM 原码、修正计数", before["position"],
              off["position_word"], off["position"], flush=True)
        panel.poll()
        armed = True
        robot.enable_torque([SHOULDER])
        verify(robot, PWM_MODE, True)
        if raw(robot, "torque_enable") != {j:int(j == SHOULDER) for j in JOINTS}:
            raise RuntimeError("使能回读异常")
        stream(robot, start, mapping, panel, writer, study)
    finally:
        restore(robot, armed)
        print("ID 2 已复读确认占空比 0、使能 0、模式 0、锁 1", flush=True)


class PulsePanel(Panel):
    def progress_pwm(self, elapsed, row):
        self.bar["value"] = elapsed
        self.title.config(text="PWM response  /  shoulder only")
        self.info.config(text=f"{elapsed:.1f} / {self.duration:.1f} s   |   Shoulder {row['shoulder_lift_meas_deg']:+.2f} deg\n"
                         "Stay clear. Automatic zero and release at the end.")


class Operator:
    """串口线程每拍检查停止标志，不直接调用 Tk。"""
    def __init__(self):
        self.stop = Event()
        self.latest = None

    def poll(self):
        if self.stop.is_set():
            raise InterruptedError("现场停止")

    def progress_pwm(self, elapsed, row):
        self.latest = (elapsed, row)


def supervised(panel, task):
    """仅串口线程访问设备。停止时等待清零与释放流程完成。"""
    operator = Operator()
    shown = None
    panel.poll()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="shoulder") as pool:
        job = pool.submit(task, operator)
        try:
            while not job.done():
                panel.poll()
                status = operator.latest
                if status is not None and status is not shown:
                    panel.progress_pwm(*status)
                    shown = status
                time.sleep(.003)
        finally:
            operator.stop.set()
        return job.result()


def validate(start, mapping):
    poses = [dict(start, shoulder_lift=start[SHOULDER]+i*DEG_PER_COUNT)
             for i in range(-12, 13)]
    check_path([SimpleNamespace(model=arm.to_model(q, mapping)) for q in poses], 22.3)


def run(mode, pose_path, out, study=None):
    ref_path = PROFILE/"reference.json"
    ref = read_json(ref_path)
    mapping = arm.load_mapping(PROFILE/"mapping.json")
    low = read_json(pose_path)
    start = dict(zip(JOINTS, encoder_pose(low, ref)))
    validate(start, mapping)
    duration = sum(1 for _ in schedule(study))/HZ
    ms = 1000*max(row[3] for row in schedule(study))/HZ
    print(f"ID 2 轨迹检查通过，{duration} 秒，最大 4%，最长目标 {ms:.0f} ms")
    if mode == "check":
        return
    out.mkdir(parents=True, exist_ok=False)
    partial = out/"samples.csv.partial"
    panel = PulsePanel(duration)
    message = "No commands sent."
    try:
        title = "Shoulder PWM test" if study is None else "Shoulder current PI test"
        if ms > 64:
            title = "Shoulder tracking test"
        title = getattr(study, "title", title)
        limit = getattr(study, "stationary_limit_deg", TRAVEL_DEG)
        panel.begin(False, title=title, stop_text="STOP AND ZERO",
                    description=f"ID 2 only. Max 4% PWM, {ms:.0f} ms per run. Stop at {limit:g} deg. Auto-release.")
        before = snapshot(PORT, out/"before.json")
        actual = dict(zip(JOINTS, encoder_pose(before, ref)))
        arm.check_delta(actual, start, .25, "起点改变")
        if abs(before["motors"]["6"]["present_position"]-low["motors"]["6"]["present_position"]) > 10:
            raise ValueError("夹爪位置改变")
        validate(actual, mapping)

        def acquire(operator):
            nonlocal message
            robot = PositionFollower(SimpleNamespace(port=PORT, serial_profile=ref_path, max_tracking_deg=TRAVEL_DEG))
            robot.connect(timeout_s=.008)
            try:
                with partial.open("x", newline="") as log:
                    message = "If state is uncertain, cut servo power. See log."
                    record(robot, actual, mapping, operator, log, study)
            finally:
                try:
                    state = verify(robot, POSITION_MODE, False)
                    (out/"restored.json").write_text(json.dumps(state, indent=2)+"\n")
                finally:
                    robot.disconnect()
                    snapshot(PORT, out/"after.json")
                    message = "All six axes off. Position mode confirmed."
                    print(message, flush=True)
        supervised(panel, acquire)
        partial.rename(out/"samples.csv")
    except BaseException as error:
        print(error, flush=True)
        panel.finish(message+"\nSession interrupted.")
        raise
    panel.finish(message)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check","collect"))
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "collect" and not args.out:
        parser.error("采集需要新的 --out 目录")
    run(args.mode, args.pose, args.out)
