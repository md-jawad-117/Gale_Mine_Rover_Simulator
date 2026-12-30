"""Force-limited active struts and automatic wheel hold on built-in 4WS rovers."""
import numpy as np
import mujoco as mj

CORNERS = ("0_0","1_0","0_1","1_1")


def install(spec):
    for corner in CORNERS:
        motor = spec.add_actuator(name="level_"+corner,target="suspension_"+corner,
                                  trntype=mj.mjtTrn.mjTRN_JOINT,gear=[1,0,0,0,0,0],
                                  ctrllimited=True,ctrlrange=[-1,1])
        motor.set_to_motor()


class Leveling:
    def __init__(self,d):
        m = d.model
        self.ids = np.array([m.actuator("rover_level_"+c).id for c in CORNERS])
        joints = m.actuator_trnid[self.ids,0]
        self.k = m.jnt_stiffness[joints]
        self.q = m.jnt_qposadr[joints]
        self.stroke = m.jnt_range[joints]
        self.xy = m.body_pos[m.jnt_bodyid[joints],:2]
        self.scale = d.stability.scale
        limit = .116*self.scale*self.k
        m.actuator_ctrlrange[self.ids] = np.column_stack((-limit,limit))
        self.motor = np.array([w[0] for w in d.wheels])
        self.spin = m.jnt_dofadr[m.actuator_trnid[self.motor,0]]
        self.reset()

    def reset(self):
        self.trim = np.zeros(4)
        self.bias = np.zeros(4)
        self.idle = self.next = 0.
        self.holding = False
        self.state = "Ready"

    def update(self,d,manual):
        t = d.data.time
        st = d.stability
        idle = not manual and not d.home.active and not d.home.hold and not (d.kit and d.kit.anchor is not None)
        if not idle:
            self.idle = t
            self.bias.fill(0)
        self.holding = idle and t-self.idle>.22 and abs(d.motion[0])+abs(d.motion[1])<.025
        if self.holding:
            # Counter residual rolling through existing velocity servos.
            self.bias -= 7*d.model.opt.timestep*d.data.qvel[self.spin]
            np.clip(self.bias,-2.,2.,out=self.bias)
            d.data.ctrl[self.motor] = self.bias
        if not st.enabled:
            self.trim.fill(0)
            d.data.ctrl[self.ids] = 0.
            self.state = "Off"
            return
        if t<self.next:
            return
        self.next = t+.02-1e-9
        load = d.wheel_loads.normal
        weight = d.wheel_loads.bar_scale
        up = d.orientation[2]
        q = d.data.qpos[self.q]
        supported = np.count_nonzero(load>.025*weight)>=3 and up[2]>.8
        if supported and idle:
            # Positive slide displacement compresses the spring on the high side.
            error = self.xy@up[:2]
            error -= error.mean()
            error -= .04*self.scale*np.maximum(0.,1-load/(weight*.12))
            # The diagonal mode can relieve corner imbalance without commanding
            # a new pitch or roll. Gravity still requires axle/side load transfer.
            diagonal = np.array([1.,-1.,-1.,1.])
            error += diagonal*(diagonal@load)/(4*self.k)
            error -= error.mean()
            error[(q>self.stroke[:,1]-.014*self.scale)&(error>0)] = 0.
            error[(q<self.stroke[:,0]+.014*self.scale)&(error<0)] = 0.
            self.trim += np.clip(.052*error,-.002*self.scale,.002*self.scale)
            self.trim -= self.trim.mean()
            self.trim *= min(1.,.105*self.scale/max(1e-8,np.max(abs(self.trim))))
            self.state = "Travel limit" if max(abs(self.trim))>.102*self.scale else (
                "Leveling" if np.linalg.norm(up[:2])>.01 else "Level")
        else:
            # Ramp back to passive ride height when moving or unsupported.
            self.trim -= np.clip(self.trim,-.003*self.scale,.003*self.scale)
            self.state = "Driving" if manual else "Standby"
        d.data.ctrl[self.ids] = self.k*self.trim

