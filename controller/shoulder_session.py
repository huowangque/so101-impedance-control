"""从本机低位出发的肩俯仰自重与摩擦辨识。只对前五轴使用位置模式。"""

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import arm
import identify_joint as ij
from arm import JOINTS, Sample
from calibrate_mapping import encoder_pose, read_json
from first_connect import DEG_PER_COUNT, read_arm, relative_deg
import fit_shoulder_session
from serial_position import PositionFollower
from servo_io import decode_current_ma


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "runs/map02/lens"
PARK = ROOT / "runs/shoulder01/park_low.json"
PORT = os.environ.get("SO101_PORT", "")
PAN, SHOULDER, ELBOW, WRIST, ROLL = JOINTS
HZ = 25
PROBE_END = 85.


def plan(command, mapping, parked, *, sweeps_only=False, speeds=(2, 4, 6, 8)):
    """先把肘展开，测量段固定肘和腕。回到低位时在完全折叠前停住。"""
    args = SimpleNamespace(joint=SHOULDER, hz=HZ, command=command, gripper_deg=22.3)
    center = dict(parked, shoulder_lift=-60., elbow_flex=25.)
    main = ij.make_plan(args, mapping, start_pose=center, offsets=(-24, -16, -8, 0, 8, 16, 24),
                        turnaround=28, sweeps_only=sweeps_only, speeds=speeds)
    samples = []
    pose = parked.copy()

    def append(phase):
        meta = dict(main[0].meta, phase=phase)
        samples.append(Sample(meta, pose.copy(), arm.to_servo(pose, mapping)))

    def move(joint, target, phase, speed=8):
        for angle in ij.move_angles(pose[joint], target, HZ, speed):
            pose[joint] = angle
            append(phase)

    for _ in range(HZ):
        append("approach")
    move(ELBOW, PROBE_END, "approach", 1)
    for _ in range(15):
        append("approach")
    move(ELBOW, center[ELBOW], "approach", 5)
    move(SHOULDER, center[SHOULDER], "approach")
    samples.extend(main[:-1])
    move(SHOULDER, parked[SHOULDER], "return")
    move(ELBOW, 82., "return")
    move(ELBOW, 87., "return", 3)
    for _ in range(HZ):
        append("return")
    append("done")
    for i, sample in enumerate(samples):
        sample.meta["t_s"] = i / HZ
    return args, samples


def prepare(command, *, elbow_probe=False, sweeps_only=False, park=PARK, speeds=(2, 4, 6, 8)):
    mapping = arm.load_mapping(PROFILE / "mapping.json")
    report = read_json(park)
    servo = dict(zip(JOINTS, encoder_pose(report, read_json(PROFILE / "reference.json"))))
    parked = arm.to_model(servo, mapping)
    if not -94 <= parked[SHOULDER] <= -86 or not 89 <= parked[ELBOW] <= 91.3:
        raise ValueError("低位试抬需要两段臂接近水平")
    arm.check_delta(servo, read_json(PARK)["servo_deg"], 5., "低位与本机方案偏差过大")
    args, samples = plan(command, mapping, parked, sweeps_only=sweeps_only, speeds=speeds)
    args.serial_profile = PROFILE / "reference.json"
    args.port, args.max_tracking_deg = PORT, 3.
    if elbow_probe:
        args.max_tracking_deg = {j: 5. if j == ELBOW else 3. for j in JOINTS}
    robot = PositionFollower(args)
    arm.check_servo_ranges(robot, samples)
    ij.check_path(samples, args.gripper_deg)
    for left, right in zip(samples, samples[1:]):
        arm.check_delta(left.servo, right.servo, 8 / HZ, "位置变化速度")
    print(f"轨迹检查通过，共 {len(samples)} 拍，{samples[-1].meta['t_s']:.1f} 秒", flush=True)
    return args, samples, mapping, robot


def snapshot(port, path):
    if subprocess.run(["fuser", "-s", port]).returncode != 1:
        raise RuntimeError("串口已被占用或无法检查")
    state = read_arm(port, interval_s=.02)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n")
    if state["issues"] or any(m["torque_enable"] for m in state["motors"].values()):
        raise ValueError(f"舵机报警、模式不符或仍有使能，请查看 {path}")
    return read_json(path)


def raw(robot, name):
    return robot.sync_read(name, JOINTS, normalize=False)


def check_start(robot, first, *, device_alarms=False):
    if not robot.is_calibrated or any(raw(robot, "operating_mode").values()):
        raise ValueError("设备参数或运行模式不符")
    if any(raw(robot, "torque_enable").values()) or any(raw(robot, "status").values()):
        raise ValueError("已经使能或存在报警")
    check_power(robot, {}, device_alarms=device_alarms)
    arm.check_delta(arm.read_position(robot), first.servo, 0.25, "低位起点有变化")


def prime(robot, first, *, settle_s=0., device_alarms=False):
    """STS 的目标写入本身可能使能。先核实静止，再原样写入并检查全部回读。"""
    now = raw(robot, "present_position")
    actual = {j: relative_deg(now[j], c.range_min, c.range_max) for j, c in robot.calibration.items()}
    arm.check_delta(actual, first.servo, .25, "准备保持时起点变化")
    arm.check_delta(arm.read_position(robot), actual, .18, "准备保持时编码器变化")
    ids = [robot.motors[j].id for j in JOINTS]
    robot.link.sync_write_register(ids, "goal_position", [now[j] for j in JOINTS], retries=0)
    if settle_s:
        time.sleep(settle_s)
    goal, enabled = raw(robot, "goal_position"), raw(robot, "torque_enable")
    print("原位目标", list(goal.values()), "写目标后的使能", list(enabled.values()), flush=True)
    if goal != now:
        raise RuntimeError(f"目标回读异常 {goal}，预期 {now}")
    # 写目标会触发 STS 自动使能。保持原位，等待各轴刷新，不为个别轴补发目标。
    initial = set(enabled.values())
    time.sleep(.010)
    second = raw(robot, "torque_enable")
    time.sleep(.005)
    enabled = raw(robot, "torque_enable")
    print("原位两次复核", list(second.values()), list(enabled.values()), flush=True)
    if second != enabled or raw(robot, "goal_position") != now or any(raw(robot, "status").values()):
        raise RuntimeError("原位使能未稳定、目标变化或有报警")
    check_power(robot, {}, device_alarms=device_alarms)
    states = set(enabled.values())
    if states == {0} and initial == {0}:
        arm.check_delta(arm.read_position(robot), actual, .18, "使能前编码器有移动")
        robot.enable_torque(JOINTS)
    elif states != {1}:
        raise RuntimeError(f"原位使能不一致 {enabled}")
    arm.check_delta(arm.read_position(robot), first.servo, 1., "使能后起点变化")


EXTRA = ("load_raw", "load_word", "elbow_load_raw", "elbow_ma", "peak_ma", "max_temp_c", "min_voltage_v", "waiting",
         *(j + "_temp_c" for j in JOINTS))


def check_power(robot, row, *, device_alarms=False):
    ids = [robot.motors[j].id for j in JOINTS]
    readings = robot.link.sync_read_block_with_error(ids, ["present_voltage", "present_temperature"])
    voltages = []
    for joint, ((voltage, temperature), status) in zip(JOINTS, readings, strict=True):
        if status:
            raise RuntimeError(f"{joint} 温压应答异常 {status}")
        row[joint + "_temp_c"] = temperature
        voltages.append(voltage / 10)
    row["max_temp_c"] = max(row[j + "_temp_c"] for j in JOINTS)
    row["min_voltage_v"] = min(voltages)
    if row["min_voltage_v"] < 10:
        raise RuntimeError(f"欠压，最低 {row['min_voltage_v']:.1f} V")
    if not device_alarms and row["max_temp_c"] >= 55:
        joint = max(JOINTS, key=lambda j: row[j+"_temp_c"])
        raise TemperatureLimit(f"{joint} 温度读数达到 {row['max_temp_c']}°C")


class TemperatureLimit(RuntimeError):
    """仅温度达到停止线，其余应答信息均正常。"""


def read_feedback(robot, row, *, device_alarms=False):
    """五轴同一轮请求。弯臂阻抗按舵机状态字处理故障，温度只记原始值。"""
    row["current_start_ns"] = time.monotonic_ns()
    frames = robot.read_sts_feedback()
    row["current_end_ns"] = time.monotonic_ns()
    peak = max(abs(decode_current_ma(f.current_raw)) for f in frames.values())
    selected = frames[row.get("joint", SHOULDER)]
    row.update(current_raw=selected.current_raw, current_ma=decode_current_ma(selected.current_raw),
               load_raw=selected.load, load_word=selected.load_word, peak_ma=peak,
               elbow_ma=decode_current_ma(frames[ELBOW].current_raw), elbow_load_raw=frames[ELBOW].load,
               max_temp_c=max(f.temperature_c for f in frames.values()),
               min_voltage_v=min(f.voltage_v for f in frames.values()))
    for joint, frame in frames.items():
        row[joint + "_temp_c"] = frame.temperature_c
    if row.get("joint") in (PAN, ELBOW, WRIST, ROLL):
        # 保存同一应答的方向、反馈与目标，包括触发停止的那一拍。
        row.update(position_count=selected.position, goal_count=selected.goal,
                   shoulder_ma=decode_current_ma(frames[SHOULDER].current_raw))
    if row.get("joint") == ROLL:
        pitch = frames[WRIST]
        row.update(flex_current_raw=pitch.current_raw, flex_load_raw=pitch.load,
                   flex_load_word=pitch.load_word, flex_position_count=pitch.position,
                   flex_goal_count=pitch.goal)
    if peak > 1100:
        raise RuntimeError(f"电流峰值 {peak:.0f} mA，停止下发")
    if any(f.status for f in frames.values()):
        raise RuntimeError(f"舵机报警 {frames}")
    if row["min_voltage_v"] < 10:
        raise RuntimeError(f"欠压，最低 {row['min_voltage_v']:.1f} V")
    if not device_alarms and row["max_temp_c"] >= 55:
        joint = max(JOINTS, key=lambda j: row[j+"_temp_c"])
        raise TemperatureLimit(f"{joint} 温度读数达到 {row['max_temp_c']}°C，最低电压 {row['min_voltage_v']:.1f} V")
    return frames


def feedback(robot, row, check_status, confirm=None, *, active=JOINTS):
    try:
        read_feedback(robot, row)
    except TemperatureLimit:
        if confirm is None or not confirm.isolated(robot, row):
            raise
    else:
        if confirm is not None:
            confirm.observe(row)
    if row.get("joint") == ELBOW and row["elbow_flex_ref_deg"] <= 0:
        # 抬高段曾遇到线缆牵扯。用同帧目标与位置差，在 5° 外层限制之前停发。
        lag = abs(row["goal_count"]-row["position_count"])*DEG_PER_COUNT
        if lag >= 3.25 and abs(row["elbow_ma"]) >= 78.:
            raise RuntimeError(f"肘轴高位跟随变慢，差 {lag:.2f}°，电流 {row['elbow_ma']:.1f} mA")
    if check_status:
        expected = {j:int(j in active) for j in JOINTS}
        if raw(robot, "torque_enable") != expected:
            raise RuntimeError("舵机使能变化")


def temperature_trace(robot, row, offsets=(0, 2, 5, 10, 20, 40)):
    """暂停下发并单读触发轴。只收集实际收包时间与温度，无写入。"""
    joint = max(JOINTS, key=lambda j: row[j+"_temp_c"])
    origin = row["current_end_ns"]
    trace = dict(joint=joint, initial_c=row[joint+"_temp_c"], responses=[])
    for offset_ms in offsets:
        wait = offset_ms * .001 - (time.monotonic_ns() - origin) * 1e-9
        if wait > 0:
            time.sleep(wait)
        try:
            temp = robot.read("present_temperature", joint, normalize=False)
        except (OSError, RuntimeError, ValueError) as err:
            trace["error"] = str(err)
            break
        trace["responses"].append(dict(ms=(time.monotonic_ns()-origin)*1e-6, c=temp))
    print("停发后单读", json.dumps(trace, ensure_ascii=False), flush=True)
    return trace


def record(robot, samples, mapping, log, panel, *, confirm=None, probe_end=PROBE_END):
    """停发与释放分开。只有现场托稳确认后，才会撤去位置保持。"""
    fields = ij.FIELDS + EXTRA + ("stop_temperature_trace",)
    if confirm is not None:
        fields += ("temperature_review",)
    if samples[0].meta["joint"] in (ELBOW, WRIST, ROLL):
        fields += ("position_count", "goal_count", "shoulder_ma")
    if samples[0].meta["joint"] == ROLL:
        fields += ("flex_current_raw","flex_load_raw","flex_load_word","flex_position_count","flex_goal_count")
    writer = csv.DictWriter(log, fieldnames=fields)
    writer.writeheader()
    check_start(robot, samples[0])
    panel.poll()
    reason = "回到低位，采集完成"
    try:
        prime(robot, samples[0])
        origin = time.monotonic_ns()
        previous = None
        step = tick = waiting = 0
        measured = samples[0].servo
        limit = robot.max_tracking_deg
        elbow_limit = limit[ELBOW] if isinstance(limit, dict) else limit
        while step < len(samples):
            sample = samples[step]
            # 肘展开时先等上一个目标跟上，禁止靠累计位置差起步。
            if (step and sample.meta["phase"] == "approach"
                    and sample.servo[ELBOW] != samples[step-1].servo[ELBOW]
                    and abs(sample.servo[ELBOW] - measured[ELBOW]) > elbow_limit - .25):
                sample = samples[step-1]
                waiting += 1
            else:
                waiting = 0
            row = dict(sample.meta, t0_ns=origin, t_s=tick / HZ, waiting=waiting)
            arm.add_values(row, "ref_deg", sample.model)
            try:
                panel.poll()
                if waiting > 1.6 * HZ or tick - step > 15 * HZ:
                    raise RuntimeError("肘轴在当前目标持续落后，结束展开")
                if (step and not waiting and sample.meta["phase"] == "approach"
                        and sample.model[ELBOW] < probe_end <= samples[step-1].model[ELBOW]):
                    actual_elbow = arm.to_model(measured, mapping)[ELBOW]
                    delta = samples[0].model[ELBOW] - actual_elbow
                    if delta < 1. or actual_elbow < probe_end - 1.:
                        raise RuntimeError(f"低位起步实测展开 {delta:.2f}°，未通过")
                    print(f"低位试验通过，实测展开 {delta:.2f}°", flush=True)
                arm.wait_for_sample(origin, row["t_s"], 1 / HZ, 10)
                panel.poll()
                now = time.monotonic_ns()
                if previous is not None:
                    elapsed = (now - previous) * 1e-9
                    if elapsed > .06:
                        raise RuntimeError("位置指令间隔超过 60 ms")
                    arm.check_delta(sample.servo, samples[step-1].servo, elapsed * 12, "下发速度")
                sent, measured = arm.send_and_measure(robot, sample.servo, mapping, row)
                previous = row["write_start_ns"]
                arm.check_delta(sent, measured, robot.max_tracking_deg, "跟踪偏差")
                feedback(robot, row, tick % 10 == 0, confirm)
                if tick % 5 == 0:
                    panel.progress(row)
                tick += 1
                if not waiting:
                    step += 1
            except BaseException as error:
                row["error"] = f"{type(error).__name__}: {error}"
                if row.get("max_temp_c", 0) >= 55 and not row.get("temperature_review"):
                    row["stop_temperature_trace"] = json.dumps(temperature_trace(robot, row))
                raise
            finally:
                writer.writerow(row)
                log.flush()
    except BaseException as error:
        reason = f"停止下发 · {error}"
        raise
    finally:
        print(reason, flush=True)
        panel.wait_for_support(reason)
        robot.disable_torque(JOINTS, num_retry=3)
        print("已回读确认前五轴释放", flush=True)


class Panel:
    """本机操作者启动、停止与托稳释放。串口和窗口共用主线程。"""

    def __init__(self, duration):
        import tkinter as tk
        from tkinter import ttk
        self.root = tk.Tk()
        self.root.title("SO-101  /  Shoulder calibration")
        self.root.attributes("-topmost", True)
        self.root.geometry("630x365+90+95")
        self.root.configure(bg="#101f30")
        self.action = tk.StringVar()
        self.title = tk.Label(self.root, font=("Sans", 20, "bold"), bg="#101f30", fg="#65eadb")
        self.title.pack(pady=(25, 10))
        self.info = tk.Label(self.root, font=("Sans", 13), wraplength=580, height=4,
                             bg="#101f30", fg="#f5f8f9")
        self.info.pack()
        self.bar = ttk.Progressbar(self.root, length=510, maximum=duration)
        self.bar.pack(pady=15)
        self.button = tk.Button(self.root, width=30, font=("Sans", 15, "bold"), takefocus=0)
        self.button.pack(pady=7)
        tk.Label(self.root, text="SPACE stops new commands. In an emergency, cut servo power.",
                 font=("Sans", 11), bg="#101f30", fg="#cad9e5").pack(pady=10)
        self.duration = duration

    def begin(self, hold_only, *, description=None, stop_text="STOP AND HOLD", title=None):
        title = title or ("Hold only" if hold_only else "Shoulder calibration")
        self.title.config(text="Ready  /  " + title)
        self.info.config(text=(description or ("Hold the starting position only." if hold_only else
                              f"Open elbow, sweep shoulder, return low. {self.duration:.0f} s."))
                         + "\nClear the area and check cable slack. Hands off.\nClose to cancel before starting.")
        self.button.config(text="START", bg="#65eadb",
                           command=lambda: self.action.set("start"))
        self.root.protocol("WM_DELETE_WINDOW", lambda: self.action.set("cancel"))
        print("等待本机点击开始，当前未使能", flush=True)
        self.root.wait_variable(self.action)
        if self.action.get() != "start":
            raise InterruptedError("已取消，未写入")
        self.button.config(text=stop_text, bg="#fc8a78", command=self.stop)
        self.root.protocol("WM_DELETE_WINDOW", self.stop)
        self.root.bind("<space>", self.stop)
        self.root.bind("<Escape>", self.stop)
        self.info.config(text="Stay clear of the arm.")
        for step in range(30, 0, -1):
            self.title.config(text=f"Starting in {(step+9)//10} s")
            self.poll()
            time.sleep(.1)

    def stop(self, event=None):
        self.action.set("stop")
        return "break"

    def poll(self):
        self.root.update()
        if self.action.get() == "stop":
            raise InterruptedError("现场停止")

    def progress(self, row):
        label = {"approach": "Hold / approach", "hold": "Static measurement", "move": "Positioning",
                 "settle": "Settling", "sweep": "Friction sweep", "return": "Returning low", "done": "Done"}
        t = row["t_s"]
        self.bar["value"] = t
        self.title.config(text=label[row["phase"]])
        if "model_mean_ma" in row:
            current = row["model_mean_ma"]
            display = "I est: unknown" if current is None else f"I est {current:+.1f} mA"
        else:
            display = f"I raw {row['current_ma']:.1f} mA"
        detail = (f"{t:.1f} / {self.duration:.0f} s    Shoulder {row['shoulder_lift_meas_deg']:+.1f} deg"
                  f"    Elbow {row['elbow_flex_meas_deg']:+.1f} deg\n{display}")
        if row.get("joint") == WRIST:
            detail = (f"{t:.1f} / {self.duration:.0f} s    Elbow {row['elbow_flex_meas_deg']:+.1f} deg"
                      f"    Wrist {row['wrist_flex_meas_deg']:+.1f} deg\n{display}")
        if row.get("joint") == ROLL:
            detail = (f"{t:.1f} / {self.duration:.0f} s    Pitch {row['wrist_flex_meas_deg']:+.1f} deg"
                      f"    Roll {row['wrist_roll_meas_deg']:+.1f} deg\n{display}")
        if row.get("joint") == PAN:
            detail = f"{t:.1f} / {self.duration:.0f} s    Base {row['shoulder_pan_meas_deg']:+.1f} deg\n{display}"
            self.info.config(text=detail+"\nStay clear. STOP releases ID 1.")
            if round(t * HZ) % (5 * HZ) == 0:
                print(row["phase"],detail,flush=True)
            return
        self.info.config(text=detail + "\nStay clear. STOP keeps the last target.")
        if round(t * HZ) % (5 * HZ) == 0:
            print(row["phase"], detail, flush=True)

    def wait_for_support(self, reason):
        self.root.protocol("WM_DELETE_WINDOW", self.root.bell)
        self.root.unbind("<space>")
        self.root.unbind("<Escape>")
        self.title.config(text="Stopped  /  Support arm before release")
        state = "Stopped early." if reason.startswith("停止") else "Finished."
        self.info.config(text=state + " Wait until still. Support the forearm from below.\n"
                              "Keep fingers away from joints.\nClick RELEASE while supporting, then lower gently.")
        self.button.config(text="RELEASE", bg="#ffcd76", command=lambda: self.action.set("release"))
        print("等待本机托稳释放", flush=True)
        while self.action.get() != "release":
            self.root.wait_variable(self.action)

    def finish(self, message):
        self.title.config(text="Session ended")
        self.info.config(text=message)
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)
        self.button.config(text="CLOSE", bg="#65eadb", command=self.root.destroy)
        self.root.after(8000, self.root.destroy)
        self.root.mainloop()


def collect(args, samples, mapping, robot, output, hold_only):
    panel = Panel(samples[-1].meta["t_s"])
    partial = output / "samples.csv.partial"
    message = "No commands sent."
    try:
        panel.begin(hold_only)
        before = snapshot(args.port, output / "before.json")
        actual = dict(zip(JOINTS, encoder_pose(before, read_json(args.serial_profile))))
        arm.check_delta(actual, samples[0].servo, .25, "与低位基准不符")
        if abs(before["motors"]["6"]["present_position"] - read_json(PARK)["motors"]["6"]["present_position"]) > 10:
            raise ValueError("夹爪开度与规划不符")
        robot.connect()
        try:
            with partial.open("x", newline="") as log:
                message = "Check servo power and torque state."
                record(robot, samples, mapping, log, panel)
        finally:
            robot.disconnect()
            snapshot(args.port, output / "after.json")
            message = "All six axes confirmed off. Lower gently."
        partial.rename(output / ("hold.csv" if hold_only else "samples.csv"))
    except BaseException as error:
        print(error, flush=True)
        panel.finish(f"{message}\nSession interrupted. See log.")
        raise
    panel.finish(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "demo", "hold", "collect"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--elbow-probe", action="store_true", help="仅肘轴允许 5° 跟踪偏差，低位试抬后继续")
    parser.add_argument("--sweeps-only", action="store_true", help="已有持位数据，仅采集往返扫角")
    parser.add_argument("--speeds", type=int, nargs="+", choices=(2, 4, 6, 8), help="只补采指定的往返速度")
    parser.add_argument("--park", type=Path, default=PARK, help="低位的 first_connect.py 只读报告")
    options = parser.parse_args()
    if options.speeds and not options.sweeps_only:
        parser.error("--speeds 需配合 --sweeps-only")
    args, samples, mapping, robot = prepare(options.command, elbow_probe=options.elbow_probe,
                                            sweeps_only=options.sweeps_only, park=options.park,
                                            speeds=options.speeds or (2, 4, 6, 8))
    if options.command == "check":
        return
    if not options.out:
        parser.error("请指定新的 --out 目录")
    options.out.mkdir(parents=True, exist_ok=False)
    if options.command == "demo":
        with (options.out / "samples.csv").open("x", newline="") as log:
            ij.demo(samples, mapping, args, log)
    elif options.command == "hold":
        samples = samples[:HZ]
        samples[-1].meta["phase"] = "done"
        collect(args, samples, mapping, robot, options.out, True)
        return
    else:
        collect(args, samples, mapping, robot, options.out, False)
    if not options.sweeps_only:
        path = options.out / "samples.csv"
        if options.command == "demo":
            ij.analyze(path, options.out / "results.json")
        else:
            fit_shoulder_session.analyze(path, [path], options.out / "results.json")


if __name__ == "__main__":
    main()
