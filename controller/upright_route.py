"""实际起点的起降路线、模型外廓和弯臂模拟预览。"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

import fixed_point as fp
import upright_control as uc
from gravity import forearm_point
from pwm_arm import dump

PUSH_SECONDS = 12


def start_anchor(tuning):
    if isinstance(tuning, uc.WholeArmGains):
        from sustained_push import WHOLE_ANCHOR

        return WHOLE_ANCHOR
    if isinstance(tuning, uc.LowerDampingGains):
        return uc.BASE / "rest11.json"
    if isinstance(tuning, uc.SofterGains):
        return uc.BASE / "run09" / "inspect_after.json"
    if isinstance(tuning, uc.ContinuousGains):
        return uc.BASE / "rest07.json"
    if isinstance(tuning, uc.YieldGains):
        return uc.BASE / "read07.json"
    if isinstance(tuning, uc.ReliefGains):
        return uc.BASE / "verified06.json"
    if isinstance(tuning, uc.DitherGains):
        return uc.BASE / "stable05.json"
    return uc.BASE / "ready03.json" if isinstance(tuning, uc.ForearmGains) else None


class PoseCheck:
    """按实际姿态核对模型行程与接触，回中时检查整段轨迹。"""

    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(uc.MODEL))
        self.d = mj.MjData(self.m)
        self.d.qpos[5] = np.deg2rad(fp.GRIPPER)

    def inspect(self, angles):
        self.d.qpos[:5] = np.deg2rad(angles)
        if np.any(self.d.qpos < self.m.jnt_range[:, 0]) or np.any(
            self.d.qpos > self.m.jnt_range[:, 1]
        ):
            raise RuntimeError("实测关节角超出模型行程")
        mj.mj_fwdPosition(self.m, self.d)
        if self.d.ncon:
            raise RuntimeError("模型检测到接触")

    def center_path(self, route, current):
        top = route.to_top[-1][1]
        n = 0
        self.inspect(route.angles(current))
        while np.any(current != top):
            current = current + np.clip(top - current, -1, 1)
            self.inspect(route.angles(current))
            n += 1
        return n


def plan(report, tuning=uc.JOINT_GAINS, *, anchor=None, outbound=()):
    anchor = anchor or start_anchor(tuning)
    route = fp.make_route(
        report, upright=uc.target_angles(tuning), station_anchor=anchor, automatic=bool(outbound)
    )
    # 位置模式向前送出，反向段仅用于检查外廓和无回位时的回中路径。
    # 电流环动力学单独计算，实机不下发反向段的位置序列。
    top = route.to_top[-1][1]
    sweep = [("offset", top + step) for step in outbound]
    excursion = sweep + sweep[::-1]
    result = fp.check(
        report, upright=uc.target_angles(tuning), station_anchor=anchor, excursion=excursion
    )
    m = mj.MjModel.from_xml_path(str(uc.MODEL))
    d = mj.MjData(m)
    d.qpos[:] = np.deg2rad([*route.origin, fp.GRIPPER])
    d.ctrl[:] = d.qpos
    peak = np.zeros(5)
    pos = np.inf * np.ones(3)
    far = -pos.copy()
    pts = {}
    for g in np.flatnonzero(m.geom_group == 2):
        mesh = m.geom_dataid[g]
        v = m.mesh_vertadr[mesh]
        points = m.mesh_vert[v : v + m.mesh_vertnum[mesh]]
        pts[g] = points[ConvexHull(points).vertices].astype(float)
    for phase, ticks in route.to_top + excursion + route.home:
        target = route.angles(ticks)
        d.ctrl[:5] = np.deg2rad(target)
        for _ in range(round(1 / fp.HZ / m.opt.timestep)):
            mj.mj_step(m, d)
            if d.ncon or d.warning.number.any() or not np.isfinite(d.qpos).all():
                raise ValueError(f"仿真起降异常 {phase}")
            peak = np.maximum(peak, np.abs(np.rad2deg(d.qpos[:5]) - target))
        cloud = np.vstack(
            [p @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, p in pts.items()]
        )
        pos = np.minimum(pos, cloud.min(axis=0))
        far = np.maximum(far, cloud.max(axis=0))
    if np.any(peak >= fp.TRAVEL) or result["max_tick_step"] > 3:
        raise ValueError("路线超过跟踪或速度上限")
    result.update(
        manual_offset_stop_deg=None,
        travel_tracking_deg=peak.tolist(),
        model_mesh_min_mm=(pos * 1000).tolist(),
        model_mesh_max_mm=(far * 1000).tolist(),
        push_s=PUSH_SECONDS,
        home_deg=route.angles(route.home[-1][1]).tolist(),
    )
    return result


def picture(report, output, tuning=uc.JOINT_GAINS, *, anchor=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TEAL = "#007970"

    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "sans-serif"]})
    route = fp.make_route(
        report, upright=uc.target_angles(tuning), station_anchor=anchor or start_anchor(tuning)
    )
    m = mj.MjModel.from_xml_path(str(uc.MODEL))
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 90, -4, 0.84
    cam.lookat[:] = [0.065, 0, 0.272]
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 5.45), facecolor="#f6f9fa")
    fig.subplots_adjust(left=0.022, right=0.978, top=0.82, bottom=0.14, wspace=0.048)
    fig.text(0.022, 0.93, "SO-101     /     弯臂定点与前臂受力位置", fontsize=17, weight="bold")
    fig.text(0.974, 0.93, "MuJoCo    ·    白标签侧视图", ha="right", color=TEAL, fontsize=11)
    poses = [
        (route.origin, "01   从低位抬起"),
        (route.angles(route.to_top[int(0.64 * len(route.to_top))][1]), "02   肘部展开"),
        (route.angles(route.to_top[-1][1]), "03   弯臂定点"),
    ]
    with mj.Renderer(m, height=478, width=410) as renderer:
        for a, (q, title) in zip(axes, poses, strict=True):
            d.qpos[:] = np.deg2rad([*q, fp.GRIPPER])
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera=cam)
            a.imshow(renderer.render())
            a.set_title(title, fontsize=11.5, loc="left")
            a.set_axis_off()
        c = renderer.scene.camera[0]
        p = forearm_point(d.xanchor)
        v = p - 0.5 * (renderer.scene.camera[0].pos + renderer.scene.camera[1].pos)
        focal = 239 / np.tan(0.5 * np.deg2rad(m.vis.global_.fovy))
        x = 205 + focal * (v @ np.cross(c.forward, c.up)) / (v @ c.forward)
        y = 239 - focal * (v @ c.up) / (v @ c.forward)
        axes[2].annotate(
            "前臂外壳",
            (x, y),
            xytext=(x - 82, y),
            ha="right",
            va="center",
            color="white",
            arrowprops={"arrowstyle": "-|>", "color": "#55e4d7", "lw": 2.5},
        )
    fig.text(
        0.023,
        0.064,
        "仅在绿色 PUSH 时用软垫水平轻推前臂外壳，随后移开。避开关节、线缆和夹爪。",
        fontsize=11,
    )
    fig.savefig(output, dpi=133)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pose", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = fp.sh.read_json(args.pose)
    result = plan(report)
    print(result)
    dump(args.out / "route.json", result)
    picture(report, args.out / "route.png")
