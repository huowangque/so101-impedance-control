"""SO-101 五轴立姿定点回弹。check 离线验证，collect 经本机 START、LOWER、RELEASE。"""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from threading import Event
import time
from types import SimpleNamespace

import mujoco
import numpy as np

import arm
import arm_compliance as ac
import elbow_session as es
import shoulder_session as sh
from arm_compliance import DEG, JOINTS, MODEL, GRIPPER
from identify_joint import move_angles

BASE = sh.ROOT / "runs/fixed_point"
HZ = 25
PUSH_HZ = 50
PUSH_SECONDS = 20
LIMIT = 3.0
TRAVEL = np.array([3.,3.,5.,3.,3.])
TOP = [-16., -69., 0.]
BENT = [-42., -12., 30.]
# 五轴的相对刚度及近零回弹补偿。模型立姿的重力很小，不使用折叠位肘轴偏置。
K = 0.4
FRICTION = np.array([5.,5.,7.,5.,4.])


class FixedPoint:
    """所有输入输出均为模型正向编码器格。平衡点与局部持位偏置整个试验不再改变。"""

    def __init__(self, eq, last):
        self.eq=np.array(eq,dtype=float)
        self.last=np.array(last,dtype=int)
        self.trim=np.clip(self.last-self.eq,-2,2)
        self.v=np.zeros(5)
        self.prev=self.eq.copy()

    def step(self,q,dt):
        self.v += (1-np.exp(-dt/.09))*((q-self.prev)/dt-self.v)
        self.prev=q.copy()
        delta=q-self.eq
        restore=K*delta+FRICTION*np.tanh(delta/10.)+.035*self.v
        effort=np.clip(self.trim-restore,-18,18)
        goal=np.rint(np.clip(q+effort,self.eq-18,self.eq+18)).astype(int)
        self.last+=np.clip(goal-self.last,-1,1)
        return self.last.copy()


class YieldingPoint(FixedPoint):
    """弱弹簧始终指向原平衡点。向外推时减小回拉，停止增加偏移后渐进恢复。"""

    def __init__(self,eq,last):
        super().__init__(eq,last)
        self.trim=np.zeros(5)
        self.idle=np.zeros(5)
        self.peak=np.zeros(5)

    def step(self,q,dt):
        delta=q-self.eq
        self.v+=(1-np.exp(-dt/.09))*((q-self.prev)/dt-self.v)
        self.prev=q.copy()
        distance=abs(delta)
        # 两格滞回，避免静止时一格跳动反复触发。无负刚度或额外试探。
        new=(distance>=self.peak+2) | (distance<=1)
        self.idle=np.where(new,0.,self.idle+dt)
        self.peak=np.where(new,distance,np.minimum(self.peak,distance+1))
        blend=np.clip((self.idle-.36)/.55,0.,1.)
        light=.08*delta+.006*self.v
        back=.80*delta+FRICTION*np.tanh(delta/5.)+.035*self.v
        effort=np.clip((1-blend)*light+blend*back,-18,18)
        x=np.clip(delta-effort,np.minimum(0,delta)-2,np.maximum(0,delta)+2)
        goal=self.eq+np.clip(np.rint(x),-18,18).astype(int)+self.trim
        self.last+=np.clip(goal.astype(int)-self.last,-1,1)
        return self.last.copy()


class BentPoint(YieldingPoint):
    """在弯臂位保留静态承重分量，试推时不更新平衡点。"""

    def __init__(self,eq,last):
        super().__init__(eq,last)
        # 取抬起后静差与该姿态估计的重力补偿中较小的同向量。
        # 肘的 12 格来自约 -0.29 N·m 和前面低位双向持位约 40 格/(N·m)。
        self.trim=np.clip(self.last-self.eq, [0,-3,-12,-4,0],0)


@dataclass
class Route:
    servo: dict
    origin: np.ndarray
    signs: np.ndarray
    to_top: list
    home: list

    def angles(self,counts):
        return self.origin+DEG*counts

    def servo_target(self,counts):
        return np.array(list(self.servo.values()))+self.signs*counts*DEG


def ramp(a,b,speed):
    distance=float(max(abs(b-a)))
    # 短段也要容得下梯形曲线的两段加减速，否则末端会越过目标再倒退。
    for x in move_angles(0.,distance,HZ,min(speed,2*distance)):
        yield a+(b-a)*(x/distance)


def make_route(report,policy=FixedPoint,*,upright=None,station_anchor=None,automatic=False):
    # 从核对过的展开低位起步时，预留完整的 5.5° 试抬段，另查起点附近的模型接触。
    lower_start=station_anchor in (sh.ROOT/"runs/upright_current/read07.json",
                                  sh.ROOT/"runs/upright_current/series_read01.json")
    from sustained_push import WHOLE_ANCHOR
    # 手推时按该轮实测的低位重算试抬，保持与锚点的 0.25° 核对。
    whole = station_anchor == WHOLE_ANCHOR
    servo,origin,signs=ac.check_report(report,elbow_min=57. if whole else 63. if automatic else 68. if lower_start else 70. if station_anchor else 75.,
                                      shoulder_min=-96. if whole else -94.)
    lower_start=lower_start or (whole and origin[2]<70.)
    lower_start=lower_start or (automatic and origin[2]<70.)
    if lower_start or whole:
        ac.geometry(report,origin)
    # 只接受本轮空载起点附近，避免复用不相符的路线。
    base=sh.read_json(station_anchor or (BASE/"initial.json" if upright is None else sh.ROOT/"runs/upright_current/start01.json"))
    # 前臂方案从独立复算的低位起步，只接受对应起点附近的读数。
    tolerance={j:3. for j in JOINTS}
    tolerance["elbow_flex"]=4.5 if upright is None else 15.
    if station_anchor is not None:
        tolerance=0.25
    arm.check_delta(servo,base["servo_deg"],tolerance,"起点不在已检查低位附近")
    if abs(report["motors"]["6"]["present_position"]-base["motors"]["6"]["present_position"])>10:
        raise ValueError("夹爪开度已改变")
    low=origin.copy()
    low[2]=origin[2]-6. if lower_start else 65.
    trial=origin.copy()
    trial[2]=max(low[2]+.5,origin[2]-5.5)
    top=origin.copy()
    top[1:4]=upright if upright is not None else BENT if policy is BentPoint else TOP
    def ticks(x):
        return np.rint((x-origin)/DEG).astype(int)
    up=[("prime",ticks(origin))]*HZ
    up += [("probe",ticks(p)) for p in ramp(origin,trial,1.)]
    up += [("probe_hold",ticks(trial))]*15
    up += [("unfold",ticks(p)) for p in ramp(trial,low,5.)]
    up += [("raise",ticks(p)) for p in ramp(low,top,6.5)]
    up += [("settle",ticks(top))]*50
    down=[("lower",ticks(p)) for p in ramp(top,low,6.5)]
    rest=origin.copy()
    if upright is not None:
        # 给垫块留出间隙，最后几度由操作者托稳释放。
        rest[2]-=3.
    down += [("fold",ticks(p)) for p in ramp(low,rest,4.)]
    down += [("home",ticks(rest))]*HZ
    return Route(servo,origin,signs,up,down)


def check(report,policy=FixedPoint,*,upright=None,station_limits=LIMIT,station_anchor=None,excursion=()):
    route=make_route(report,policy,upright=upright,station_anchor=station_anchor,automatic=bool(excursion))
    m=mujoco.MjModel.from_xml_path(str(MODEL))
    d=mujoco.MjData(m)
    limits=np.array([[report["motors"][str(i)][x+"_position_limit"] for x in ("min","max")] for i in range(1,6)])
    mid=limits.mean(axis=1)
    xyz=[]
    top=route.to_top[-1][1]
    samples=route.to_top+list(excursion)+route.home
    def inspect(ticks):
        q=np.deg2rad(np.r_[route.angles(ticks),GRIPPER])
        raw=np.rint(route.servo_target(ticks)/DEG+mid)
        if np.any(raw<limits[:,0]) or np.any(raw>limits[:,1]):
            raise ValueError("超出舵机行程")
        if np.any(q<m.jnt_range[:,0]) or np.any(q>m.jnt_range[:,1]):
            raise ValueError("超出模型行程")
        d.qpos[:]=q
        mujoco.mj_forward(m,d)
        if d.ncon:
            raise ValueError(f"模型接触 {route.angles(ticks)}")
        xyz.append(d.site("gripperframe").xpos.copy())
    for _,ticks in samples:
        inspect(ticks)
    from itertools import product
    for delta in product((-1.,0.,1.),repeat=5):
        inspect(top+np.array(delta)*(TRAVEL+station_limits)/DEG)
    inspect(top)
    return dict(start_deg=route.origin.tolist(),top_deg=route.angles(top).tolist(),
                tip_mm=(xyz[-1]*1000).round(2).tolist(),gravity_nm=d.qfrc_bias[:5].round(5).tolist(),
                tip_min_mm=(np.min(xyz,axis=0)*1000).round(1).tolist(),
                tip_max_mm=(np.max(xyz,axis=0)*1000).round(1).tolist(),
                positions=len(xyz),up_s=len(route.to_top)/HZ,down_s=len(route.home)/HZ,
                push_s=PUSH_SECONDS,max_tick_step=int(np.max(np.abs(np.diff([r[1] for r in samples],axis=0)))))


def simulate(report,policy=FixedPoint):
    """MuJoCo 验证真实路径和施力后的闭环。另以角度初值扰动覆盖多格偏转。"""
    route=make_route(report,policy)
    m=mujoco.MjModel.from_xml_path(str(MODEL))
    d=mujoco.MjData(m)
    d.qpos[:]=np.deg2rad(np.r_[route.origin,GRIPPER])
    d.ctrl[:]=d.qpos
    mujoco.mj_forward(m,d)
    steps=round(1/HZ/m.opt.timestep)
    def position():
        return (np.rad2deg(d.qpos[:5])-route.origin)/DEG
    def advance(goal,n):
        d.ctrl[:5]=np.deg2rad(route.angles(goal))
        for _ in range(n):
            mujoco.mj_step(m,d)
            if d.ncon or not np.isfinite(d.qpos).all():
                raise ValueError("仿真接触或发散")
    def travel(sequence):
        peak=np.zeros(5)
        for _,goal in sequence:
            peak=np.maximum(peak,abs(position()-goal)*DEG)
            advance(goal,steps)
        if np.any(peak>=TRAVEL):
            raise ValueError("仿真跟踪超限")
        return peak
    peak_up=travel(route.to_top)
    ref=np.rint(position())
    goal=route.to_top[-1][1]
    law=policy(ref,goal)
    probes=[]
    for axis,sign in [(1,1),(1,-1),(2,1),(2,-1),(3,1),(3,-1)]:
        d.qpos[axis]+=np.deg2rad(sign*1.5)
        delta=[]
        for _ in range(100):
            q=np.rint(position())
            goal=law.step(q,1/PUSH_HZ)
            if max(abs(q-ref))*DEG>=LIMIT or max(abs(goal-q))*DEG>=LIMIT:
                raise ValueError("仿真偏移或跟踪差达限")
            advance(goal,steps//2)
            delta.append((position()-ref)*DEG)
        probes.append(float(max(abs(np.mean(delta[-10:],axis=0)))))
    d.qfrc_applied[:]=0.
    # 施加的已知力只存在于离线模型，控制器无权访问载荷与时刻。
    force=[]
    site=m.site("gripperframe").id
    for i in range(200):
        d.qfrc_applied[:]=0.
        if 20<=i<70 or 100<=i<150:
            mujoco.mj_applyFT(m,d,np.array([1.0 if i<70 else -1.,0.,0.]),np.zeros(3),
                                d.site_xpos[site],m.site_bodyid[site],d.qfrc_applied)
        q=np.rint(position())
        goal=law.step(q,1/PUSH_HZ)
        advance(goal,steps//2)
        force.append((position()-ref)*DEG)
    peak_down=travel(route.home)
    return dict(travel_peak_deg=np.maximum(peak_up,peak_down).round(4).tolist(),
                pushed_1p5deg_final_max_deg=probes,xml_one_n_peak_deg=float(np.abs(force).max()),
                xml_final_deg=np.mean(force[-10:],axis=0).round(5).tolist())

FIELDS=("index","phase","elapsed_s","remaining","current_start_ns","current_end_ns","write_start_ns",
        "write_ns","written_ns","current_raw","current_ma","peak_ma","load_raw","load_word",
        "elbow_load_raw","elbow_ma","min_voltage_v","max_temp_c","temperature_review","movement_deg","error",
        *(j+"_"+s for j in JOINTS for s in ("temp_c","position","angle","goal","ma","drive","ref","speed")))


def execute(robot,report,op,lower,log,policy=FixedPoint,*,station=None):
    route=make_route(report,policy,upright=station.target if station is not None else None,
                     station_anchor=station.anchor if station is not None else None,
                     automatic=bool(station is not None and station.outbound))
    writer=csv.DictWriter(log,fieldnames=FIELDS)
    writer.writeheader()
    start=SimpleNamespace(servo=route.servo)
    # 五轴电流环实验只记录温度，故障由舵机状态字给出。独立位置实验沿用原规则。
    sh.check_start(robot,start,device_alarms=station is not None)
    if station is not None:
        station.check_device_protection(robot)
    op.poll()
    primed=False
    reason="完成"
    try:
        if station is None:
            sh.prime(robot,start)
        else:
            sh.prime(robot,start,settle_s=.010,device_alarms=True)
        primed=True
        origin=ac.ordered(sh.raw(robot,"goal_position"))
        expected=np.array([report["motors"][str(i)]["present_position"] for i in range(1,6)])
        if max(abs(origin-expected))>2:
            raise RuntimeError("原位写入后位置变化")
        top=route.to_top[-1][1]
        t0=time.monotonic_ns()
        last_stamp=t0
        last=np.zeros(5,dtype=int)
        review=es.TemperatureReview(True,True) if station is None else None
        eq=None
        law=None
        index=0
        prior=None
        def tick(phase,target,remaining,hz=HZ):
            nonlocal index,last,last_stamp,prior
            stamp=last_stamp+round(1e9/hz)
            now=time.monotonic_ns()
            if stamp>now:
                time.sleep((stamp-now)*1e-9)
            op.poll()
            now=time.monotonic_ns()
            row=dict(index=index,phase=phase,elapsed_s=(now-t0)*1e-9,write_start_ns=now,remaining=remaining)
            try:
                if now-stamp>8_000_000:
                    raise RuntimeError("调度超期")
                last_stamp=stamp
                if station is not None:
                    frames=sh.read_feedback(robot,row,device_alarms=True)
                else:
                    try:
                        frames=sh.read_feedback(robot,row)
                    except sh.TemperatureLimit:
                        if hz!=HZ or not review.isolated(robot,row):
                            raise
                        frames=sh.read_feedback(robot,row)
                    else:
                        if hz==HZ:
                            review.observe(row)
                if index%10==0 and not all(v==1 for v in sh.raw(robot,"torque_enable").values()):
                    raise RuntimeError("使能状态改变")
                mid=(row["current_start_ns"]+row["current_end_ns"])//2
                dt=(mid-prior)*1e-9 if prior is not None else 1/hz
                prior=mid
                q=(np.array([frames[j].position for j in JOINTS])-origin)*route.signs
                active=phase in ("balance","push","remove","clear")
                if active:
                    if not .010<=dt<=.030:
                        raise RuntimeError("定点采样间隔超期")
                    target=law.step(q,dt) if phase!="clear" else last
                for i,j in enumerate(JOINTS):
                    r=frames[j]
                    row[j+"_position"]=r.position
                    row[j+"_angle"]=route.origin[i]+q[i]*DEG
                    row[j+"_goal"]=int(target[i])
                    row[j+"_ma"]=sh.decode_current_ma(r.current_raw)
                    row[j+"_drive"]=r.load
                    if active:
                        row[j+"_ref"]=float(eq[i])
                        row[j+"_speed"]=law.v[i]*DEG
                prior_diff=abs(q-last)*DEG
                diff=abs(q-target)*DEG
                limit=LIMIT if active else TRAVEL
                if np.any(np.maximum(diff,prior_diff)>=limit):
                    raise RuntimeError(f"跟踪偏差达到限制 {np.maximum(diff,prior_diff).round(2)}")
                if active:
                    row["movement_deg"]=float(max(abs(q-eq))*DEG)
                    if row["movement_deg"]>=LIMIT or row["peak_ma"]>=110:
                        raise RuntimeError("定点位移或电流达到限制")
                    if phase=="balance" and row["movement_deg"]>=.8:
                        raise RuntimeError("空载平衡漂移，未进入手推")
                else:
                    if diff[2]>=3.25 and row["elbow_ma"]>=78 and route.angles(target)[2]<=0:
                        raise RuntimeError("立臂段肘轴跟踪差和电流同时升高")
                    if row["peak_ma"]>=180:
                        raise RuntimeError("移动电流峰值达到本轮限制")
                if max(abs(last-target))> (1 if active else 3):
                    raise RuntimeError("目标步长异常")
                if time.monotonic_ns()-now>round(0.8e9/hz):
                    raise RuntimeError("读取超期")
                op.poll()
                if phase!="clear":
                    dest=(origin+target*route.signs).tolist()
                    for j,value in zip(JOINTS,dest,strict=True):
                        c=robot.calibration[j]
                        if not c.range_min<=value<=c.range_max:
                            raise RuntimeError(f"{j} 超出行程")
                    row["write_ns"]=time.monotonic_ns()
                    robot.link.sync_write_register([1,2,3,4,5],"goal_position",dest,retries=0)
                    row["written_ns"]=time.monotonic_ns()
                    last=target.copy()
                if index%3==0:
                    op.progress(row)
                index+=1
                return q
            except BaseException as exc:
                row["error"]=str(exc)
                raise
            finally:
                writer.writerow(row)
                if index%25==0:log.flush()

        settle=[]
        for n,(phase,target) in enumerate(route.to_top):
            q=tick(phase,target,(len(route.to_top)-n)/HZ)
            if phase=="probe_hold" and route.to_top[n+1][0]!="probe_hold":
                if -q[2]*DEG<1. or abs(q[2]-target[2])*DEG>4.5:
                    raise RuntimeError("试抬没有跟上")
                print("低位起步通过",q.tolist(),flush=True)
            if phase=="settle":
                settle.append(q)
        hold=np.array(settle[-15:])
        if np.max(np.ptp(hold,axis=0))*DEG>.5:
            raise RuntimeError("立姿未稳定")
        eq=np.rint(np.median(hold,axis=0)).astype(int)
        if max(abs(last-eq))*DEG>=2.5:
            raise RuntimeError("立姿静差过大，未进入手推")
        if station is None:
            law=policy(eq,last)
            print("定点实测角",route.angles(eq).round(2),"静差与保留偏置",last-eq,law.trim,flush=True)
            for phase,seconds in (("balance",2),("push",PUSH_SECONDS),("remove",3)):
                for n in range(seconds*PUSH_HZ):
                    tick(phase,None,seconds-n/PUSH_HZ,PUSH_HZ)
                    if n==0: print(phase,flush=True)
        else:
            if station.outbound:
                station.rest_eq=eq.copy()
                stopped=[]
                for n,delta in enumerate(station.outbound):
                    stopped.append(tick("offset",top+delta,(len(station.outbound)-n)/HZ))
                hold=np.array(stopped[-15:])
                if np.max(np.ptp(hold,axis=0))*DEG>.35:
                    raise RuntimeError("送出后未停稳")
                eq=np.rint(np.median(hold,axis=0)).astype(int)
                if max(abs(last-eq))*DEG>=2.5:
                    raise RuntimeError("送出后静差过大")
            log.flush()
            print("到达弯臂位",route.angles(eq).round(2),flush=True)
            last=station.run(robot,route,origin,eq,op,t0)
            eq=last.copy()
            law=SimpleNamespace(v=np.zeros(5))
            prior=None
            last_stamp=time.monotonic_ns()
        print("等待移开手及物品后点 LOWER",flush=True)
        clear_samples=[]
        while not lower.is_set() or len(clear_samples)<15:
            clear_samples.append(tick("clear",None,0.,PUSH_HZ))
        if max(np.ptp(clear_samples[-15:],axis=0))*DEG>.5:
            raise RuntimeError("下降前仍在移动，停止")
        print("已确认下降",flush=True)
        review=es.TemperatureReview(True,True) if station is None else None
        while np.any(last!=top):
            tick("center",last+np.clip(top-last,-1,1),len(route.home)/HZ)
        for n,(phase,target) in enumerate(route.home):
            tick(phase,target,(len(route.home)-n)/HZ)
    except BaseException as exc:
        reason=f"停止下发 · {exc}"
        raise
    finally:
        try:
            if primed and (station is None or station.position_held):
                print(reason,flush=True)
                log.flush()
                op.wait_for_support(reason)
        finally:
            robot.disable_torque(JOINTS,num_retry=3)
            print("已确认五轴释放",flush=True)


class Panel(sh.Panel):
    def __init__(self,duration):
        super().__init__(duration)
        import tkinter as tk
        self.root.title("SO-101  /  Upright fixed point")
        self.root.geometry("705x456+85+85")
        self.lower=Event()
        self.down=tk.Button(self.root,text="LOWER",bg="#87c9ff",width=30,font=("Sans",15,"bold"),takefocus=0,
                            state="disabled",command=self.confirm)
        self.down.pack(pady=5)
        self.last_phase=""
    def confirm(self):
        self.lower.set()
        self.down.config(state="disabled")
        self.title.config(text="Lowering  /  Stay clear")
    def progress(self,row):
        phase=row["phase"]
        left=row["remaining"]
        current=row["peak_ma"]
        self.bar["value"]=min(row["elapsed_s"],self.duration)
        title="Raising   /   HANDS OFF"
        body=f"{left:.1f} s remaining. Stay clear. Watch the camera cable."
        color="#8fcafa"
        if phase=="balance":
            title="Checking balance   /   HANDS OFF"
            body="Wait for green PUSH."
        elif phase=="push":
            peak=row["movement_deg"]
            title=f"PUSH     |    {left:.1f} s"
            color="#68efbf"
            body=f"Soft pad only. Nudge the outer shell, then let go.\nMax joint offset    {peak:.2f} deg"
            if peak>=1.6:
                title="LET GO   /   Watch return"
                color="#ffc666"
        elif phase=="remove":
            title="HANDS OFF    /   Let go"
            color="#ffca63"
            body="Remove the pad. The arm will stay upright."
        elif phase=="clear":
            title="Clear the area"
            body="When hands and pad are out, click LOWER.\nThe arm will fold back to the starting pose."
            if not self.lower.is_set(): self.down.config(state="normal")
        elif phase in ("center","lower","fold","home"):
            title="Lowering   /   HANDS OFF"
        self.title.config(text=title,fg=color)
        self.info.config(text=body+f"\nPeak   {current:.1f} mA      |      {row['max_temp_c']} C")
    def wait_for_support(self,reason):
        self.down.config(state="disabled")
        self.title.config(fg="#ffca63")
        super().wait_for_support(reason)


def collect(path,out,policy=FixedPoint):
    plan=sh.read_json(path)
    home=make_route(plan,policy)
    out.mkdir(parents=True,exist_ok=False)
    log=out/"samples.csv.partial"
    ui=Panel((len(home.to_top)+len(home.home))/HZ+PUSH_SECONDS+5)
    message="No commands sent."
    try:
        ui.begin(False,title="5-axis fixed point",description="Bent, soft response. Wait for green PUSH." if policy is BentPoint else "Upright trial. Hands off. Wait for green PUSH.",
                 stop_text="STOP AND HOLD")
        before=sh.snapshot(sh.PORT,out/"before.json")
        route=make_route(before,policy)
        arm.check_delta(route.servo,home.servo,.25,"启动前姿态改变")
        info=check(before,policy)
        info["policy"]=policy.__name__
        info["simulation"]=simulate(before,policy)
        (out/"plan.json").write_text(json.dumps(info,indent=2)+"\n")
        def acquire(op):
            nonlocal message
            robot=sh.PositionFollower(SimpleNamespace(port=sh.PORT,serial_profile=ac.REFERENCE,max_tracking_deg=3.))
            robot.connect(timeout_s=.008)
            try:
                with log.open("x",newline="") as f:
                    message="Check servo power and state."
                    execute(robot,before,op,ui.lower,f,policy)
            finally:
                robot.disconnect()
                final=sh.snapshot(sh.PORT,out/"after.json")
                if any(m["operating_mode"] for m in final["motors"].values()):
                    raise RuntimeError("释放后模式异常")
                message="All six axes off. Position mode confirmed."
                print(message,flush=True)
        es.supervised(ui,acquire)
        log.rename(out/"samples.csv")
    except BaseException as exc:
        print(exc,flush=True)
        ui.finish(message+"\nSession interrupted.")
        raise
    ui.finish(message)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("check","collect"))
    parser.add_argument("--pose",required=True,type=Path)
    parser.add_argument("--out",type=Path)
    option=parser.add_mutually_exclusive_group()
    option.add_argument("--soft",action="store_true",help="定点轻推，渐进回弹")
    option.add_argument("--bent",action="store_true",help="弯臂立姿，轻推与渐进回弹")
    args=parser.parse_args()
    report=sh.read_json(args.pose)
    policy=BentPoint if args.bent else YieldingPoint if args.soft else FixedPoint
    info=check(report,policy)
    info["simulation"]=simulate(report,policy)
    print(json.dumps(info,indent=2),flush=True)
    if args.mode=="collect":
        if not args.out:
            parser.error("需要全新输出目录")
        collect(args.pose,args.out,policy)
