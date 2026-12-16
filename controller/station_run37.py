"""SO-101 run37 定型版。默认离线复算本轮真机记录，ready 打开本机 START 窗口。"""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

import sustained_push
import upright_control as uc
import upright_report as report
import upright_station as st

ROOT = Path(__file__).resolve().parents[1]
RUN = uc.BASE / "run37"
CONFIG = uc.Run37Gains()


def check_release():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"run37 文件校验失败 {name}")
    expected = st.sh.read_json(RUN / "audit.json")
    selected = st.sh.read_json(RUN / "selected.json")
    if (
        expected["profile"] != "whole_arm_37"
        or expected["feedback_trip_ma"] != uc.FEEDBACK_TRIP_MA
        or json.loads(json.dumps(asdict(CONFIG))) != expected["gains"]
        or any(selected[key] != expected[key] for key in ("profile", "gains", "feedback_trip_ma"))
    ):
        raise ValueError("控制参数或电流阈值与 run37 定型记录不一致")
    return expected


def plan_from(pose, *, expected_port):
    record = st.sh.read_json(pose)
    span = np.ptp([x["present_position"]["raw"] for x in record["arm_frames"]], axis=0)
    if len(record["arm_frames"]) < 10 or max(span) > 2:
        raise ValueError("低位没有停稳")
    if expected_port != record["port"]:
        raise ValueError("串口与本机设备不符")
    # 沿用实测版本的空载开度校准基准，不使用历史关节角规划本轮路线。
    prior = st.sh.read_json(uc.BASE / "run33" / "before.json")
    if abs(record["motors"]["6"]["present_position"] - prior["motors"]["6"]["present_position"]) > 10:
        raise ValueError("夹爪开度与 run33 不同，请核对空载状态")
    # 本次只读快照作为新路线起点，START 后另读一份比对。历史日志不作运动目标。
    sustained_push.WHOLE_ANCHOR = pose
    plan = st.plan(record, CONFIG)
    plan.update(push_s=None, end_button=True)
    return plan


def verify(audit):
    data = report.rows(RUN / "current.csv")
    counts = []
    for event in audit["passes"]:
        part = [r for r in data if int(r["pass_id"]) == event["pass_id"] and r["written_ns"]]
        counts.append(report.replay(part, audit["reference_deg"], CONFIG))
    selected = st.sh.read_json(RUN / "selected.json")
    if counts != selected["replayed_frames"] or not audit.get("completed") or len(data) != sum(counts):
        raise ValueError("回放帧数或完成记录不符")
    push = [r for r in data if r["phase"] == "push"]
    if len(push) != selected["frames"]:
        raise ValueError("试推帧数与定型记录不符")
    targets = np.array([[float(r[f"target_{axis}_m"]) for axis in "xyz"] for r in push])
    np.testing.assert_allclose(targets - selected["reference_xyz_m"], 0.0, atol=1e-10)
    rec = st.sh.read_json(RUN / "after.json")
    if len(rec["motors"]) != 6 or any(
        m["status"] or m["operating_mode"] or m["torque_enable"] for m in rec["motors"].values()
    ):
        raise ValueError("退出状态不符")
    if any(audit["after"]["goal_time"]):
        raise ValueError("归档 PWM 未清零")
    plan = plan_from(RUN / "before.json", expected_port="offline://so101")
    np.testing.assert_allclose(plan["top_deg"][1:4], CONFIG.target_deg, atol=uc.DEG / 2)
    archived = st.sh.read_json(RUN / "plan.json")
    np.testing.assert_allclose(plan["top_deg"], archived["top_deg"])
    np.testing.assert_allclose(plan["tip_mm"], archived["tip_mm"])
    print(f"run37 定型版离线核对通过。复现 {sum(counts)} 帧，含 {len(push)} 帧手推，"
          f"五轴反馈阈值 {uc.FEEDBACK_TRIP_MA:g} mA。未打开串口。")


def simulate(audit):
    """用 run37 的起始姿态和控制律演示前后推，外力只在 MuJoCo 内施加。"""
    from forearm_law import Run37
    from upright_sim import Model

    model = Model()
    results = []
    for force in (0.0, 1.0, -1.0):
        row, _ = model.run(
            ref=audit["reference_deg"], controller=Run37, gains=CONFIG,
            point="forearm", radial=True, force=force, push_at=2.0,
            ramp_s=0.25, hold_s=2.0, duration=7.0,
            feedback_ticks=1, initial_gap=0.022,
        )
        results.append(row)
        result = f"提前停止 {row['trip']}" if row["trip"] else f"末帧偏差 {row['residual_mm']:.2f} mm"
        print(f"MuJoCo {force:+.1f} N   夹爪最大偏差 {row['peak_mm']:.2f} mm   {result}")
    output = ROOT / "artifacts" / "simulation.json"
    output.parent.mkdir(exist_ok=True)
    st.pa.dump(output, {"simulation_only": True, "trials": results})
    print("仿真结果", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "simulate", "preview", "ready"), nargs="?", default="verify")
    args = parser.parse_args()
    audit = check_release()
    if args.mode == "verify":
        verify(audit)
        return
    if args.mode == "simulate":
        simulate(audit)
        return
    if args.mode == "preview":
        from upright_route import picture

        pose = RUN / "before.json"
        plan_from(pose, expected_port="offline://so101")
        image = ROOT / "artifacts" / "pose.png"
        image.parent.mkdir(exist_ok=True)
        picture(st.sh.read_json(pose), image, tuning=CONFIG, anchor=pose)
        print("离线姿态图", image)
        return
    if not st.sh.PORT:
        raise SystemExit("真机模式需要显式设置 SO101_PORT。请先核对标定，详见 docs/hardware.md。未打开串口。")
    device = Path(st.sh.PORT)
    if not device.is_char_device():
        raise SystemExit(f"串口设备不存在或类型不符：{device}。未打开串口。")
    if not os.access(device, os.R_OK | os.W_OK):
        raise SystemExit(f"当前用户没有 {device.resolve()} 的读写权限，未使能。")
    dest = ROOT / "sessions" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest.mkdir(exist_ok=False, parents=True)
    print("run37 五轴柔顺，松手后夹爪自动回位。先只读检查，按 START 后才会使能。")
    print(f"五轴实测电流停发阈值 {uc.FEEDBACK_TRIP_MA:g} mA")
    print("本次记录目录", dest, flush=True)
    pose = dest / "preflight.json"
    st.sh.snapshot(st.sh.PORT, pose)
    details = plan_from(pose, expected_port=st.sh.PORT)
    st.pa.dump(dest / "planned.json", details)
    print(f"抬升预计 {details['up_s']:.1f} 秒。空载，保持周围清空和线缆松弛，可立即断电。")
    try:
        st.collect(pose, dest / "records", True, tuning=CONFIG)
    finally:
        folder = dest / "records"
        if (folder / "after.json").exists() and (folder / "current.csv").exists():
            summary = report.summarize(folder)
            print("记录已保存，实际退出状态见本轮 metrics.json。", summary["off"], summary["pwm_zero"])
            for part in summary["passes"]:
                if part and "push" in part.get("phase_stats", {}):
                    print("夹爪回位复算", part["phase_stats"]["push"])


if __name__ == "__main__":
    main()
