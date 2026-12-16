"""ID 3 空载位置模式标定。check 和 demo 离线运行，collect 必须在本机点 START。"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
from threading import Event
import time
from types import SimpleNamespace

import arm
import identify_joint as ij
import shoulder_session as sh
from shoulder_session import ELBOW, SHOULDER, HZ, JOINTS, PORT, PROFILE, PositionFollower

ROOT = Path(__file__).resolve().parent / "runs/elbow01"
PARK = ROOT / "first.json"
WRIST_UP = ROOT / "ready07.json"
LOW_WRIST_UP = ROOT / "ready08.json"
SHOULDER_DEG = -26.
CENTER = -53.
LOW_CENTER = 57.
OFFSETS = (-24, -16, -8, 0, 8, 16, 24)
SPEEDS = (2, 4, 6, 8)
GRIPPER = 22.3


def plan(command, mapping, parked, *, sweeps_only=False, speeds=SPEEDS, low=False):
    """折叠时先试抬，肘展开到 65° 后肩肘同步抬起，测量期间仅改变肘目标。"""
    args = SimpleNamespace(joint=ELBOW, hz=HZ, command=command, gripper_deg=GRIPPER,
                           port=PORT, serial_profile=PROFILE / "reference.json",
                           max_tracking_deg={j: 5. if j == ELBOW else 3. for j in JOINTS})
    center = dict(parked, elbow_flex=LOW_CENTER) if low else dict(parked, shoulder_lift=SHOULDER_DEG, elbow_flex=CENTER)
    main = ij.make_plan(args, mapping, start_pose=center, offsets=OFFSETS, turnaround=28,
                        sweeps_only=sweeps_only, speeds=speeds)
    pose = parked.copy()
    samples = []

    def stay(phase, count=1):
        for _ in range(count):
            meta = dict(main[0].meta, phase=phase)
            samples.append(arm.Sample(meta, pose.copy(), arm.to_servo(pose, mapping)))

    def move(phase, speed, **targets):
        start = pose.copy()
        distance = max(abs(q - start[j]) for j, q in targets.items())
        for step in ij.move_angles(0., distance, HZ, speed):
            for j, q in targets.items():
                pose[j] = start[j] + (q - start[j]) * (step / distance)
            stay(phase)

    stay("approach", HZ)
    move("approach", 1, elbow_flex=sh.PROBE_END)
    stay("approach", 15)
    if low:
        move("approach", 5, elbow_flex=LOW_CENTER)
    else:
        move("approach", 5, elbow_flex=65.)
        move("approach", 7, shoulder_lift=SHOULDER_DEG, elbow_flex=CENTER)
    samples.extend(main[:-1])
    if not low:
        move("return", 7, shoulder_lift=parked[SHOULDER], elbow_flex=65.)
    move("return", 5, elbow_flex=82.)
    move("return", 3, elbow_flex=87.)
    stay("return", HZ)
    stay("done")
    for i, sample in enumerate(samples):
        sample.meta["t_s"] = i / HZ
    return args, samples


def prepare(command, park=PARK, **options):
    mapping = arm.load_mapping(PROFILE / "mapping.json")
    report = sh.read_json(park)
    ref = sh.read_json(PROFILE / "reference.json")
    servo = dict(zip(JOINTS, sh.encoder_pose(report, ref)))
    parked = arm.to_model(servo, mapping)
    if not 89 <= parked[ELBOW] <= 91.3:
        raise ValueError("请从臂壳近水平的折叠低位开始")
    baseline = sh.read_json(PARK)
    if parked["wrist_flex"] < -47:
        origin = LOW_WRIST_UP if options.get("low") else WRIST_UP
        arm.check_delta(servo, sh.read_json(origin)["servo_deg"], 1., "与腕部上仰的已检查起点不符")
    else:
        if not -94 <= parked[SHOULDER] <= -85:
            raise ValueError("请从臂壳近水平的折叠低位开始")
        arm.check_delta(servo, baseline["servo_deg"], {j:5. if j == SHOULDER else 4. for j in JOINTS},
                        "低位与已核对的姿态不符")
    if abs(report["motors"]["6"]["present_position"] - baseline["motors"]["6"]["present_position"]) > 10:
        raise ValueError("夹爪开度变化")
    args, samples = plan(command, mapping, parked, **options)
    arm.check_servo_ranges(PositionFollower(args), samples)
    ij.check_path(samples, GRIPPER)
    for left, right in zip(samples, samples[1:]):
        arm.check_delta(left.servo, right.servo, 8 / HZ, "单轴速度")
    print(f"ID 3 轨迹与行程检查通过，共 {len(samples)} 拍，{samples[-1].meta['t_s']:.1f} 秒", flush=True)
    return args, samples, mapping


class TemperatureReview:
    """仅在明确启用时核对孤立跳读，复查期间不写目标，也不延长 40 ms 控制周期。"""

    def __init__(self, stable_frames=False, burst=False, *, active=JOINTS):
        self.recent = deque(maxlen=10 if stable_frames or burst else 5)
        self.stable_frames = stable_frames
        self.burst = burst
        self.last_event = None
        self.normal_since = 0
        self.expected_enabled = {j:int(j in active) for j in JOINTS}

    def observe(self, row):
        self.recent.append({j: row[j+"_temp_c"] for j in JOINTS})
        self.normal_since += 1

    def isolated(self, robot, row, *, early=False):
        hot = [j for j in JOINTS if row[j+"_temp_c"] >= (45 if early else 55)]
        t = row["current_end_ns"]
        if len(hot) != 1 or len(self.recent) != self.recent.maxlen:
            return False
        if self.burst and not self.normal_since:
            return False
        if not (self.burst or self.stable_frames) and self.last_event is not None and t - self.last_event < 5_000_000_000:
            return False
        j = hot[0]
        last = [item[j] for item in self.recent]
        base = median(last[-5:])
        if not (15 <= base < 45 and max(last)-min(last) <= 3):
            return False
        offsets = tuple(range(0,20,2)) if self.burst else (0, 2, 5, 10, 15, 18)
        probe = sh.temperature_trace(robot, row, offsets)
        probe.update(baseline_c=base, previous_c=last, confirmed_isolated=False)
        try:
            checks = probe["responses"]
            if len(checks) != len(offsets) or checks[-1]["ms"] > 20 or any(abs(r["c"]-base) > 3 or r["c"] >= 45 for r in checks):
                return False
            if self.burst and max(r["c"] for r in checks)-min(r["c"] for r in checks) > 3:
                return False
            # 另一次五轴复查，报警、电压、温度、使能均须正常。
            power = probe["power"] = {}
            sh.check_power(robot, power)
            status = probe["status"] = sh.raw(robot, "status")
            enabled = probe["enabled"] = sh.raw(robot, "torque_enable")
            elapsed = probe["elapsed_ms"] = (sh.time.monotonic_ns()-row["write_start_ns"])*1e-6
            if (abs(power[j+"_temp_c"]-base) > 3 or power["max_temp_c"] >= 45
                    or any(status.values()) or enabled != self.expected_enabled or elapsed >= 40):
                return False
            self.last_event = t
            self.normal_since = 0
            if self.burst:
                # 只用实测的完整五轴复查帧更新基线，原始跳读仍保留在 CSV。
                self.recent.append({axis:power[axis+"_temp_c"] for axis in JOINTS})
            else:
                self.recent.clear()
            probe["confirmed_isolated"] = True
            print(f"{j} 孤立跳读，复查通过，耗时 {elapsed:.2f} ms", flush=True)
            return True
        finally:
            row["temperature_review"] = json.dumps(probe,ensure_ascii=False)


class Operator:
    """串口线程在停止后仍保持最后目标，直到主线程收到操作者的 RELEASE。"""
    def __init__(self):
        self.stop = Event()
        self.release = Event()
        self.latest = None
        self.reason = None

    def poll(self):
        if self.stop.is_set():
            raise InterruptedError("现场停止")

    def progress(self, row):
        self.latest = row

    def wait_for_support(self, reason):
        self.reason = reason
        self.release.wait()


def supervised(panel, acquire):
    op = Operator()
    shown = None
    panel.poll()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="elbow") as pool:
        task = pool.submit(acquire, op)
        while not task.done():
            try:
                if op.reason is not None:
                    panel.wait_for_support(op.reason)
                    op.release.set()
                    break
                panel.poll()
                status = op.latest
                if status is not None and status is not shown:
                    panel.progress(status)
                    shown = status
            except (InterruptedError, KeyboardInterrupt):
                op.stop.set()
            time.sleep(.005)
        task.result()


def collect(args, samples, mapping, out, *, review=False, stable_frames=False, burst=False, low=False):
    partial = out / "samples.csv.partial"
    panel = sh.Panel(samples[-1].meta["t_s"])
    title = {sh.WRIST:"Wrist pitch calibration", sh.ROLL:"Wrist roll test", ELBOW:"Elbow calibration"}[args.joint]
    panel.root.title("SO-101  /  " + title)
    message = "No commands sent."

    def acquire(operator):
        nonlocal message
        robot = PositionFollower(args)
        robot.connect()
        try:
            with partial.open("x", newline="") as log:
                message = "Check servo power and torque state."
                sh.record(robot, samples, mapping, log, operator,
                          confirm=TemperatureReview(stable_frames, burst) if review else None,
                          probe_end=getattr(args, "probe_end", sh.PROBE_END))
        finally:
            robot.disconnect()
            sh.snapshot(args.port, out / "after.json")
            message = "All six axes confirmed off. Lower gently."
            print(message, flush=True)

    try:
        motion = "Low elbow sweep" if low else "Raise arm and sweep elbow"
        if args.joint == sh.WRIST:
            motion = "Wrist sweep, elbow fixed" if args.folded else "Open elbow, sweep wrist"
        elif args.joint == sh.ROLL:
            motion = args.motion
        policy = "10 temp rechecks" if burst else ("Check spikes" if review else "Stop on first high")
        panel.begin(False, title=title,
                    description=f"{motion}. ID 1-5. {panel.duration:.0f} s. {policy}.")
        before = sh.snapshot(args.port, out / "before.json")
        actual = dict(zip(JOINTS, sh.encoder_pose(before, sh.read_json(args.serial_profile))))
        arm.check_delta(actual, samples[0].servo, .25, "起点变化")
        if abs(before["motors"]["6"]["present_position"] - sh.read_json(getattr(args,"park",PARK))["motors"]["6"]["present_position"]) > 10:
            raise ValueError("夹爪开度不符")
        supervised(panel, acquire)
        partial.rename(out / "samples.csv")
    except BaseException as exc:
        print(exc, flush=True)
        panel.finish(f"{message}\nSession interrupted. See log.")
        raise
    panel.finish(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "demo", "collect"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--park", type=Path, default=PARK)
    parser.add_argument("--sweeps-only", action="store_true")
    parser.add_argument("--speeds", type=int, choices=SPEEDS, nargs="+")
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--low", action="store_true", help="肩保持低位，只改变肘目标")
    parser.add_argument("--review-temperature", action="store_true",
                        help="单帧达到 55°C 时先停发，只有同周期复核为孤立跳读才允许下一拍")
    parser.add_argument("--stable-frames",action="store_true",
                        help="复核前要求至少连续 10 个正常帧，替代两次跳读之间固定的 5 秒间隔")
    parser.add_argument("--burst",action="store_true",
                        help="每次跳读必须通过 10 次单读和全轴复查，连续两拍越线仍停发")
    opt = parser.parse_args()
    if opt.stable_frames and not opt.review_temperature:
        parser.error("--stable-frames 需配合 --review-temperature")
    if opt.burst and (not opt.review_temperature or opt.stable_frames):
        parser.error("--burst 仅配合 --review-temperature 单独使用")
    if opt.static_only and opt.sweeps_only or opt.speeds and not opt.sweeps_only:
        parser.error("--speeds 仅用于 --sweeps-only，不能与 --static-only 同用")
    speeds = () if opt.static_only else (opt.speeds or SPEEDS)
    args, samples, mapping = prepare(opt.command, opt.park, sweeps_only=opt.sweeps_only, speeds=speeds, low=opt.low)
    if opt.command == "check":
        return
    if not opt.out:
        parser.error("指定新目录 --out")
    opt.out.mkdir(parents=True, exist_ok=False)
    if opt.command == "demo":
        with (opt.out / "samples.csv").open("x", newline="") as log:
            ij.demo(samples, mapping, args, log)
    else:
        collect(args, samples, mapping, opt.out, review=opt.review_temperature,
                stable_frames=opt.stable_frames, burst=opt.burst, low=opt.low)


if __name__ == "__main__":
    main()
