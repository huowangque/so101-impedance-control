"""为 SO-101 生成低速直线往返的关节指令，再用 MuJoCo 检查工具点的跟踪误差。

从 main() 开始读。plan() 回答“为了沿直线运动，各关节应该转到哪里”，
simulate() 回答“模型执行这些指令后，工具点实际走到了哪里”。
运行示例：python planner.py --model model/scene.xml --out runs/baseline
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np


# 五列关节角始终按此顺序排列。第六个舵机控制夹爪开合，实验中保持原来的开度。
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
SITE = "gripperframe"
IK_TOL_M = 2e-7


def main():
    """依次生成关节指令、执行仿真、保存相同时刻的参考值和测量值。"""
    args = options()
    arm = Arm(args)
    times_s, phases, reference_xyz_m, command_rad, plan_metrics = plan(arm, args)
    sim_times_s, tip_xyz_m, measured_deg, error_mm, sim_metrics = simulate(
        arm, times_s, reference_xyz_m, command_rad, args
    )

    args.out.mkdir(parents=True)
    write_plan(args.out, times_s, phases, reference_xyz_m, np.rad2deg(command_rad))
    write_simulation(args.out, times_s, sim_times_s, phases, tip_xyz_m, error_mm, measured_deg)
    write_metadata(args, arm, plan_metrics, sim_metrics)
    print(f"{len(times_s)} samples, {times_s[-1]:.2f} s; simulated TCP tracking RMS "
          f"{sim_metrics['tcp_tracking_rms_mm']:.3f} mm, max {error_mm.max():.3f} mm")


def options():
    """读取命令行参数。命令行使用毫米和度，模型内部使用米和弧度。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="SO-101 场景 XML 路径")
    parser.add_argument("--out", type=Path, required=True, help="本次实验要创建的输出目录")
    parser.add_argument("--start-deg", nargs=5, type=float, default=[0, -30, 20, 15, 0],
                        help="五个关节的起始模型角度，按 plan.csv 的关节顺序输入")
    parser.add_argument("--tcp-offset-mm", nargs=3, type=float,
                        help="笔尖在夹爪参考系 gripperframe 中实测的 X Y Z 坐标（mm）")
    parser.add_argument("--direction", nargs=3, type=float, default=[-1, 0, 0],
                        help="去程方向向量，沿 MuJoCo 世界坐标轴表示")
    parser.add_argument("--distance-mm", type=float, default=20.0, help="单程长度（mm）")
    parser.add_argument("--speed-mm-s", type=float, default=10.0, help="工具点峰值速度上限（mm/s）")
    parser.add_argument("--hz", type=float, default=50.0, help="每秒发送的关节指令数")
    parser.add_argument("--cycles", type=int, default=3, help="完整往返次数")
    parser.add_argument("--dwell-s", type=float, default=0.0, help="每次到达端点后的停留时间（s）")
    parser.add_argument("--max-joint-speed-deg-s", type=float, default=30.0,
                        help="相邻指令之间允许的最大关节速度（度/s）")
    parser.add_argument("--max-sim-error-mm", type=float, default=3.0,
                        help="仿真工具点相对参考点允许的最大距离误差（mm）")
    args = parser.parse_args()

    positive_settings = [args.distance_mm, args.speed_mm_s, args.hz, args.max_joint_speed_deg_s,
                         args.max_sim_error_mm]
    numbers = positive_settings + [args.dwell_s, *args.direction, *args.start_deg, *(args.tcp_offset_mm or [])]
    if not np.all(np.isfinite(numbers)):
        parser.error("参数必须是有限数值")
    if min(positive_settings) <= 0 or args.cycles < 1 or args.dwell_s < 0:
        parser.error("行程、速度、频率、误差上限和周期数必须为正，停留时间须大于或等于零")
    if np.linalg.norm(args.direction) < 1e-10:
        parser.error("去程方向向量太小，无法确定方向")
    if args.out.exists():
        parser.error(f"输出目录已经存在：{args.out}")
    return args


class Arm:
    """保存模型中五个关节的索引及行程，负责从关节角算笔尖位置和从位置反求关节角。"""

    def __init__(self, args):
        model = mujoco.MjModel.from_xml_path(str(args.model.resolve()))
        self.model = model
        self.site_id = model.site(SITE).id
        self.tip_body_id = int(model.site_bodyid[self.site_id])
        self.tip_offset_m = np.array(args.tcp_offset_mm or [0., 0., 0.]) / 1000

        joint_ids = np.array([model.joint(name).id for name in JOINTS])
        self.actuator_ids = np.array([model.actuator(name).id for name in JOINTS])
        if not np.array_equal(model.actuator_trnid[self.actuator_ids, 0], joint_ids):
            raise ValueError("五个位置执行器需要分别驱动对应的关节")

        # 同一关节在位置数组、速度数组、执行器数组中的下标含义不同。
        self.angle_indices = model.jnt_qposadr[joint_ids]
        self.velocity_indices = model.jnt_dofadr[joint_ids]
        joint_limits = model.jnt_range[joint_ids]
        command_limits = model.actuator_ctrlrange[self.actuator_ids]
        self.lower_rad = np.maximum(joint_limits[:, 0], command_limits[:, 0])
        self.upper_rad = np.minimum(joint_limits[:, 1], command_limits[:, 1])
        self.start_rad = np.deg2rad(args.start_deg)
        if self.margin(self.start_rad) <= 0:
            raise ValueError("起始角度必须在关节行程与执行器指令的共同范围内")

    def margin(self, q):
        """返回所有输入关节角到最近限位的最小距离，单位 rad。越过限位时为负。"""
        return float(np.minimum(q - self.lower_rad, self.upper_rad - q).min())

    def data_at_start(self):
        """创建一次独立的模型状态，在指定起始姿态保持五轴和夹爪。"""
        data = mujoco.MjData(self.model)
        data.qpos[self.angle_indices] = self.start_rad
        data.ctrl[self.actuator_ids] = self.start_rad
        jaw_angle_index = self.model.joint("gripper").qposadr[0]
        jaw_actuator_id = self.model.actuator("gripper").id
        data.ctrl[jaw_actuator_id] = data.qpos[jaw_angle_index]
        mujoco.mj_forward(self.model, data)
        return data

    def tip(self, data):
        """把笔尖从夹爪局部系转换到世界系，返回 [x, y, z]（m）。

        笔尖偏移随夹爪一起转动，要先用夹爪的旋转矩阵转到世界系，再加上夹爪原点坐标。
        偏移取零时，算出的就是模型中 gripperframe 原点的位置。
        """
        origin_world_m = data.site_xpos[self.site_id]
        rotation_to_world = data.site_xmat[self.site_id].reshape(3, 3)
        return origin_world_m + rotation_to_world @ self.tip_offset_m

    def ik(self, data, target):
        """给定目标世界坐标（m），返回五个关节角（rad）和最终位置误差（m）。

        每次从 data 中已有的关节角开始迭代并更新 data，所以下一个目标可接着上一个解走。
        这里控制笔尖位置的三个分量，笔杆朝向可随关节运动变化。
        """
        full_jacobian = np.empty((3, self.model.nv))
        for _ in range(40):
            point_m = self.tip(data)
            error_m = target - point_m
            if np.linalg.norm(error_m) <= IK_TOL_M:
                angles_rad = data.qpos[self.angle_indices]
                if data.ncon or self.margin(angles_rad) <= 0:
                    raise ValueError("逆运动学解发生模型接触或达到关节限位")
                return angles_rad.copy(), np.linalg.norm(error_m)

            # 雅可比 J 有 3 行、5 列。J @ Δq 近似给出这五个关节小幅转动产生的笔尖位移。
            # 阻尼最小二乘解 Δq = Jᵀ (J Jᵀ + λ²I)⁻¹ e，λ²=1e-8，靠近奇异位形时仍可求解。
            mujoco.mj_jac(self.model, data, full_jacobian, None, point_m, self.tip_body_id)
            J = full_jacobian[:, self.velocity_indices]
            damped_matrix = J @ J.T + 1e-8 * np.eye(3)
            step_rad = J.T @ np.linalg.solve(damped_matrix, error_m)

            # 等比缩小单次更新，使转动最多的那个关节也不超过 0.06 rad。
            largest_step = np.max(np.abs(step_rad))
            step_rad *= min(1.0, 0.06 / max(1e-12, largest_step))
            proposed_rad = data.qpos[self.angle_indices] + step_rad
            data.qpos[self.angle_indices] = np.clip(proposed_rad, self.lower_rad, self.upper_rad)
            mujoco.mj_forward(self.model, data)
        raise ValueError(f"逆运动学未能到达目标点 {target.round(6)} m")


def plan(arm, args):
    """返回每个时刻的时间（s）、阶段、参考点（m）、目标关节角（rad），以及规划统计量。"""
    data = arm.data_at_start()
    start_xyz_m = arm.tip(data)
    direction = np.asarray(args.direction) / np.linalg.norm(args.direction)

    # u 是单程时间进度，s 是路程进度。五次时间律使出发、换向处的速度和加速度都为零。
    # ds/du 的峰值为 1.875，所以单程时长至少是 1.875 × 路程 / 速度上限。
    intervals = max(4, math.ceil(1.875 * args.distance_mm * args.hz / args.speed_mm_s))
    u = np.arange(intervals + 1) / intervals
    s = u**3 * (10 + u * (-15 + 6*u))
    # s[:, None] 为每个进度留一行，让该进度同时乘在 X、Y、Z 三个方向分量上。
    outbound_xyz_m = start_xyz_m + s[:, None] * (args.distance_mm / 1000) * direction

    outbound_angles = []
    ik_errors_m = []
    for target_xyz_m in outbound_xyz_m:
        angles_rad, error_m = arm.ik(data, target_xyz_m)
        outbound_angles.append(angles_rad)
        ik_errors_m.append(error_m)

    # 只求一次去程。返程倒序取同一组关节角，使两个方向的参考姿态在相同位置完全对应。
    indices = [0]
    phases = ["out"]
    dwell_ticks = math.ceil(args.dwell_s * args.hz)
    for _ in range(args.cycles):
        for phase, stroke in (("out", range(1, intervals + 1)),
                              ("back", range(intervals - 1, -1, -1))):
            indices.extend(stroke)
            phases.extend([phase] * intervals)
            indices.extend([stroke[-1]] * dwell_ticks)
            phases.extend(["dwell"] * dwell_ticks)

    command_rad = np.asarray(outbound_angles)[indices]
    angular_steps_rad = np.diff(command_rad, axis=0)
    peak_speed_deg_s = float(np.rad2deg(np.max(np.abs(angular_steps_rad))) * args.hz)
    if peak_speed_deg_s > args.max_joint_speed_deg_s:
        raise ValueError(f"关节速度 {peak_speed_deg_s:.3f} 度/s 超过设定上限")

    times_s = np.arange(len(indices)) / args.hz
    metrics = {
        "samples": len(indices),
        "half_stroke_s": intervals / args.hz,
        "dwell_per_endpoint_s": dwell_ticks / args.hz,
        "direction_world": direction.tolist(),
        "peak_ref_speed_mm_s": 1.875 * args.distance_mm * args.hz / intervals,
        "peak_sampled_joint_speed_deg_s": peak_speed_deg_s,
        "max_ik_error_mm": float(max(ik_errors_m) * 1000),
        "min_command_limit_margin_deg": float(np.rad2deg(arm.margin(command_rad))),
    }
    return times_s, phases, outbound_xyz_m[indices], command_rad, metrics


def simulate(arm, times, xyz, q, args):
    """把参考时刻 times（s）、参考位置 xyz（m）和关节指令 q（rad）交给位置伺服模型。

    返回实际采样时刻（s）、仿真笔尖位置（m）、仿真关节角（度）、逐点误差（mm）与统计量。
    两条指令之间保持上一条目标角，模型以较小的物理步长推进。
    """
    model = arm.model
    data = arm.data_at_start()
    physics_step_s = model.opt.timestep
    if 1 / args.hz < physics_step_s - 1e-12:
        raise ValueError("每个指令周期至少要包含一个物理步")
    step_indices = np.rint(times / physics_step_s).astype(int)
    tip_positions_m = []
    measured_angles_rad = []
    min_margin_rad = math.inf

    def check_state():
        margin_rad = arm.margin(data.qpos[arm.angle_indices])
        if not np.all(np.isfinite(data.qvel)) or not margin_rad > 0 or data.ncon:
            raise ValueError(f"仿真在 {data.time:.4f} s 发生速度异常、接触或触及限位")
        return margin_rad

    # 先在起点持位约 0.5 s，减小重力引起的初始过渡，再把实验时钟记为零。
    settling_steps = math.ceil(0.5 / physics_step_s)
    for _ in range(settling_steps):
        mujoco.mj_step(model, data)
        check_state()

    for i, target_angles_rad in enumerate(q):
        # 先从当前关节角刷新工具点的位置并测量，再发 i 时刻的目标，推进到下一采样时刻。
        mujoco.mj_forward(model, data)
        min_margin_rad = min(min_margin_rad, check_state())
        tip_positions_m.append(arm.tip(data))
        measured_angles_rad.append(data.qpos[arm.angle_indices].copy())
        data.ctrl[arm.actuator_ids] = target_angles_rad
        if i + 1 < len(q):
            steps_to_next_sample = step_indices[i + 1] - step_indices[i]
            for _ in range(steps_to_next_sample):
                mujoco.mj_step(model, data)
                min_margin_rad = min(min_margin_rad, check_state())

    tip_positions_m = np.array(tip_positions_m)
    errors_mm = np.linalg.norm(tip_positions_m - xyz, axis=1) * 1000
    if errors_mm.max() > args.max_sim_error_mm:
        raise ValueError(f"仿真最大误差 {errors_mm.max():.3f} mm 超过设定上限")

    actual_times_s = step_indices * physics_step_s
    metrics = {
        "tcp_tracking_rms_mm": float(np.sqrt(np.mean(errors_mm**2))),
        "tcp_tracking_max_mm": float(errors_mm.max()),
        "min_sim_joint_limit_margin_deg": float(np.rad2deg(min_margin_rad)),
        "settled_before_logging_s": settling_steps * physics_step_s,
        "physics_step_s": physics_step_s,
        "max_command_clock_rounding_s": float(np.max(np.abs(actual_times_s - times))),
    }
    return actual_times_s, tip_positions_m, np.rad2deg(measured_angles_rad), errors_mm, metrics


def write_csv(path, header, rows):
    """为每个采样点写一行。打开模式 x 允许创建新文件，防止覆盖以前的实验。"""
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_plan(directory, times_s, phases, reference_xyz_m, command_deg):
    """保存工具点的目标轨迹和产生这条轨迹的五轴关节角，供后续实验读取。"""
    header = ["t_s", "phase", "x_ref_m", "y_ref_m", "z_ref_m"]
    header.extend(name + "_deg" for name in JOINTS)
    rows = []
    for time_s, phase, xyz_m, angles_deg in zip(times_s, phases, reference_xyz_m, command_deg):
        rows.append([time_s, phase, *xyz_m, *angles_deg])
    write_csv(directory / "plan.csv", header, rows)


def write_simulation(directory, times_s, sim_times_s, phases, tip_xyz_m, errors_mm, measured_deg):
    """保存仿真实际到达的位置和角度，另外保留对应的计划时刻以便对齐两份 CSV。"""
    header = ["t_s", "sim_t_s", "phase", "x_sim_m", "y_sim_m", "z_sim_m", "tcp_error_mm"]
    header.extend("sim_" + name + "_deg" for name in JOINTS)
    rows = []
    for i, time_s in enumerate(times_s):
        rows.append([time_s, sim_times_s[i], phases[i], *tip_xyz_m[i], errors_mm[i], *measured_deg[i]])
    write_csv(directory / "sim.csv", header, rows)


def write_metadata(args, arm, plan_metrics, sim_metrics):
    """写入模型版本、工具点定义、实验参数和两组指标，以便复现实验。"""
    plan_digest = hashlib.sha256((args.out / "plan.csv").read_bytes()).hexdigest()
    metadata = {
        "model": str(args.model),
        "mujoco_version": mujoco.__version__,
        "plan_sha256": plan_digest,
        "coordinates": "MuJoCo world XYZ metres; five model hinge angles in degrees",
        "hardware_mapping": "Measure and validate encoder/model signs and offsets on the physical arm",
        "tool_frame": SITE,
        "tcp_offset_mm": (arm.tip_offset_m * 1000).tolist(),
        "tool_dynamics": "Point offset only; no pen mass, tip contact geometry or paper",
        "tcp_source": "supplied offset" if args.tcp_offset_mm is not None else "model site demo",
        "orientation": "unconstrained",
        "start_deg": args.start_deg,
        "distance_mm": args.distance_mm,
        "speed_mm_s": args.speed_mm_s,
        "cycles": args.cycles,
        "hz": args.hz,
        "max_joint_speed_deg_s": args.max_joint_speed_deg_s,
        "max_sim_error_mm": args.max_sim_error_mm,
        "plan": plan_metrics,
        "simulation": sim_metrics,
    }
    (args.out / "plan.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")


if __name__ == "__main__":
    main()
