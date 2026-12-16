"""SO-101 从臂首次接入。默认只列出串口，指定 --port 后只发送读指令。"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import rustypot
from serial.tools import list_ports

from arm import JOINTS, load_mapping, to_model
from servo_io import PHASE_WITHOUT_CURRENT, POSITION_MODE, decode_current_ma


EXPECTED = dict(enumerate((*JOINTS, "gripper"), 1))
MODEL_NUMBER, DEFINITION = rustypot.find_model("sts3215")
DEG_PER_COUNT = 360 / (DEFINITION.resolution - 1)
REGISTERS = (
    "firmware_major_version", "firmware_minor_version", "min_position_limit", "max_position_limit",
    "homing_offset", "angular_resolution", "phase", "operating_mode", "torque_enable",
    "present_position", "present_current", "present_voltage", "present_temperature", "status",
)


def ports():
    """只查系统设备清单，不打开端口。"""
    aliases = {p.resolve(): str(p) for p in Path("/dev/serial/by-id").glob("*")}
    found = []
    for p in sorted(list_ports.comports()):
        if p.vid is None and not p.device.startswith(("/dev/ttyUSB", "/dev/ttyACM")):
            continue
        found.append(dict(port=p.device, by_id=aliases.get(Path(p.device).resolve()),
                          description=p.description, hwid=p.hwid,
                          accessible=os.access(p.device, os.R_OK | os.W_OK)))
    return found


def relative_deg(count, low, high):
    """与 LeRobot 的 DEGREES 坐标一致，零点是寄存器行程中点。"""
    return (count - (low + high) / 2) * DEG_PER_COUNT


def inspect_motor(bus, motor_id):
    """先确认型号，再按 STS3215 表读取。保留部分结果和应答包状态字。"""
    data = dict(expected_joint=EXPECTED[motor_id], packet_status=0)
    for name in ("model_number", *REGISTERS):
        try:
            value, status = bus.read_register_with_error(motor_id, name, retries=1)
        except (RuntimeError, OSError) as error:
            data["error"] = f"{name} 读取失败，{error}"
            break
        data[name] = value
        data["packet_status"] |= status
        if name == "model_number" and value != MODEL_NUMBER:
            data["error"] = f"型号码 {value} 与 STS3215 的 {MODEL_NUMBER} 不一致"
            break
    else:
        data["current_ma"] = decode_current_ma(data["present_current"])
        data["current_feedback_configured"] = not bool(data["phase"] & PHASE_WITHOUT_CURRENT)
        data["voltage_v"] = data["present_voltage"] / 10
    return data


def sample_arm(bus, count, interval_s=0.0):
    """核查五轴同步读取，分开记录编码器与电流的主机时刻。"""
    ids = list(EXPECTED)[:len(JOINTS)]
    frames = []
    for _ in range(count):
        if frames and interval_s:
            time.sleep(interval_s)
        frame = {}
        for name in ("present_position", "present_current"):
            start = time.monotonic_ns()
            values = bus.sync_read_register_with_error(ids, name)
            end = time.monotonic_ns()
            frame[name] = dict(start_ns=start, end_ns=end, raw=[v for v, _ in values],
                               packet_status=[s for _, s in values])
        frames.append(frame)
    return frames


def read_arm(port, baudrate=1_000_000, *, interval_s=0.0):
    report = dict(port=port, baudrate=baudrate, timestamp=datetime.now().astimezone().isoformat(),
                  motors={}, issues=[])
    motors, issues = report["motors"], report["issues"]
    with rustypot.Bus(port, baudrate, 0.05, dict.fromkeys(EXPECTED, DEFINITION)) as bus:
        for motor_id, joint in EXPECTED.items():
            m = inspect_motor(bus, motor_id)
            motors[motor_id] = m
            if "error" in m:
                issues.append(f"ID {motor_id} {m['error']}")
                continue
            if m["status"] or m["packet_status"]:
                issues.append(f"ID {motor_id} 状态字 {m['status']:#04x}，应答状态 {m['packet_status']:#04x}")
            if joint in JOINTS:
                if m["operating_mode"] != POSITION_MODE:
                    issues.append(f"ID {motor_id} 当前模式 {m['operating_mode']}，位置采集要求模式 0")
                if not m["current_feedback_configured"]:
                    issues.append(f"ID {motor_id} 相位设置表明没有电流反馈")
                if not 0 <= m["min_position_limit"] < m["max_position_limit"] < DEFINITION.resolution:
                    issues.append(f"ID {motor_id} 关节行程需核对")
                elif m["angular_resolution"] != 1:
                    issues.append(f"ID {motor_id} 角度分辨率倍率为 {m['angular_resolution']}，需核对")
                elif m["operating_mode"] == POSITION_MODE:
                    m["servo_deg"] = relative_deg(m["present_position"], m["min_position_limit"],
                                                  m["max_position_limit"])
        if all("servo_deg" in motors[i] for i in range(1, len(JOINTS) + 1)):
            report["servo_deg"] = {j: motors[i]["servo_deg"] for i, j in enumerate(JOINTS, 1)}
        if all("error" not in m for m in list(motors.values())[:len(JOINTS)]):
            try:
                frames = sample_arm(bus, 10, interval_s)
            except (RuntimeError, OSError) as error:
                issues.append(f"五轴同步读取失败，{error}")
            else:
                report["arm_frames"] = frames
                if any(any(x["packet_status"]) for frame in frames for x in frame.values()):
                    issues.append("五轴同步读取时有非零应答状态")
    return report


def print_result(report):
    print("ID  预期关节         模式  使能  位置计数   电流/mA  电压/V   温度/°C  状态")
    for i, m in report["motors"].items():
        if "error" in m:
            continue
        print(f"{i:2}  {m['expected_joint']:15} {m['operating_mode']:3}  {m['torque_enable']:4} "
              f"{m['present_position']:8} {m['current_ma']:9.1f} {m['voltage_v']:7.1f} "
              f"{m['present_temperature']:8}    {m['status']:#04x}")
    for name in ("servo_deg", "model_deg"):
        if name in report:
            print(name, {j: round(q, 2) for j, q in report[name].items()})
    if frames := report.get("arm_frames"):
        ms = [(f["present_current"]["end_ns"] - f["present_position"]["start_ns"]) / 1e6 for f in frames]
        print(f"五轴角度与电流两次同步读取共 {len(ms)} 组，平均 {sum(ms)/len(ms):.2f} ms，最长 {max(ms):.2f} ms")
    for issue in report["issues"]:
        print(issue)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="明确指定从臂串口，省略时只列设备")
    parser.add_argument("--baudrate", type=int, default=1_000_000)
    parser.add_argument("--mapping", type=Path, help="已有的五轴模型映射，可省略")
    parser.add_argument("--out", type=Path, help="新的报告文件，默认保存到 runs/hardware")
    args = parser.parse_args()
    if not args.port:
        devices = ports()
        if not devices:
            print("当前未发现 USB 串口。")
        for p in devices:
            access = "可读写" if p["accessible"] else "当前用户无读写权限"
            print(f"{p['port']}  {access}  {p['description']}  {p['hwid']}")
            if p["by_id"]:
                print(f"  {p['by_id']}")
        return
    try:
        mapping = load_mapping(args.mapping) if args.mapping else None
        report = read_arm(args.port, args.baudrate)
        if mapping and "servo_deg" in report:
            report["model_deg"] = to_model(report["servo_deg"], mapping)
        print_result(report)
        out = args.out or Path(__file__).resolve().parents[1] / "sessions" / "hardware" / f"first-{time.time_ns()}.json"
        out.parent.mkdir(exist_ok=True, parents=True)
        with out.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
            file.write("\n")
        print(f"只读报告已保存到 {out}")
        if report["issues"]:
            parser.exit(2)
    except (RuntimeError, OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
