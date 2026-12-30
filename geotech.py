"""Inspection payload and controls. SI units except MJCF angle ranges in degrees."""
import math
import numpy as np
import mujoco as mj
from rover_design import box, cylinder, link, METAL, telescoping_link, servo

Y = (1.,.59,.035,1.)
K = (.095,.12,.14,1.)
WHITE = (1.,.98,.81,1.)
TEAL = (.06,.91,.87,1.)


def payload(spec):
    hull = spec.body("chassis")
    spec.geom("upper_shell").rgba[:] = Y
    hull.mass += 9.
    hull.inertia[:] += [.8,1.8,1.8]
    for b in list(spec.bodies):
        if b.name.startswith("bogie_"):
            b.add_joint(name="rock_"+b.name,axis=[1,0,0],range=[-8,8],
                        stiffness=80,damping=3,armature=.024)
    for sign in [-1,1]:
        y = sign*.304
        for x in [-.51,.48]:
            link(hull,(x,y,.12),(x*.83,y,.50),.027,K,solid=True)
        link(hull,(-.43,y,.50),(.40,y,.50),.029,Y,solid=True)
        link(hull,(-.52,y,.18),(.48,y,.18),.024,K,solid=True)
        link(hull,(-.43,y,.5),(.025,y,.18),.018,K,solid=True)
        for x in [-.37,-.29,.22,.30]:
            cylinder(hull,(x,y,.50),.03,.021,K,euler=(0,90,0))
        link(hull,(sign*.39,-.305,.5),(sign*.39,.305,.5),.024,K,solid=True)
        box(hull,(sign*.668,0,.161),(.04,.265,.043),K,solid=True)
        for j in range(-4,5):
            box(hull,(sign*.711,j*.055,.16),(.006,.021,.024),WHITE)
        hull.add_light(name="beam"+str(sign),pos=[sign*.76,0,.19],dir=[sign,0,-.12],
                       diffuse=[.96,.91,.76],attenuation=[1,.05,.018],
                       cutoff=47,exponent=3,castshadow=False)
    box(hull,(-.30,0,.32),(.15,.19,.078),Y,solid=True)
    for j in range(-4,5):
        box(hull,(-.456,j*.035,.32),(.007,.009,.053),K)
    for y in (-.115,.115):
        cylinder(hull,(-.30,y,.421),.036,.04,K,euler=(0,0,0))
        cylinder(hull,(-.30,y,.463),.031,.006,TEAL,euler=(0,0,0))
    # Front fairlead and drum.
    cylinder(hull,(.785,0,.05),.073,.14,K,solid=True)
    for y in np.linspace(-.12,.12,14):
        cylinder(hull,(.785,y,.05),.075,.005,METAL)
    box(hull,(.864,0,.05),(.012,.132,.033),Y)
    hull.add_site(name="hook",pos=[.90,0,.05],size=[.019,0,0],rgba=Y)
    # Compliant instrument platform, nested ram and laser head.
    for y in [-.085,.085]:
        cylinder(hull,(.025,y,.252),.041,.045,K,euler=(0,0,0))
    base = hull.add_body(name="isolation",pos=[.025,0,.302],mass=1.,ipos=[0]*3,
                         inertia=[.016]*3,explicitinertial=True)
    base.add_joint(name="isolator",type=mj.mjtJoint.mjJNT_SLIDE,axis=[0,0,1],
                   range=[-.024,.024],stiffness=3800,damping=82)
    box(base,(0,0,0),(.105,.126,.023),K,solid=True)
    cylinder(base,(0,0,.036),.068,.036,Y,euler=(0,0,0),solid=True)
    for z in [.058]:
        cylinder(base,(0,0,z),.073,.016,K,euler=(0,0,0))
    head = servo(spec,base,"lift",[0,0,.125],[0,0,1],[0,.44],1.55,2100,105,True)
    telescoping_link(spec,base,head,[0,0,.045],[0,0,-.035],.044)
    for z,r,h,c in [(-.04,.11,.039,K),(.01,.099,.024,TEAL),(.058,.105,.025,K),(.091,.08,.009,Y)]:
        cylinder(head,(0,0,z),r,h,c,euler=(0,0,0),solid=True)
    head.add_site(name="scanner",pos=[0,0,.01],size=[.001,0,0],rgba=[0]*4)
    pan = servo(spec,hull,"pan",[.48,0,.32],[0,0,1],[-160,160],.5,31,1.4)
    cylinder(pan,[0,0,-.04],.075,.08,K,euler=(0,0,0),solid=True)
    for y in [-.102,.102]:
        box(pan,(0,y,.076),(.035,.014,.096),Y,solid=True)
    eye = servo(spec,pan,"tilt",[0,0,.143],[0,-1,0],[-65,85],.48,30,1.35)
    box(eye,[0,0,0],[.079,.085,.064],K,solid=True)
    cylinder(eye,[.087,0,0],.05,.023,TEAL,euler=(0,90,0))
    eye.add_camera(name="inspect",pos=[.133,0,0],xyaxes=[0,-1,0,0,0,1],fovy=64)
    eye.add_light(name="scope",pos=[.14,0,0],dir=[1,0,0],diffuse=[.8,.86,.96],
                  attenuation=[1,.1,.025],cutoff=32,castshadow=False)


def tune(model, earth, geo):
    if earth:
        model.opt.gravity[2] = -9.81
    ratio = (9.81/3.71 if earth else 1.)*(1.19 if geo else 1.)
    for i in range(model.njnt):
        if "suspension_" in model.joint(i).name:
            model.jnt_stiffness[i] *= ratio
            model.dof_damping[model.jnt_dofadr[i]] *= math.sqrt(ratio)
    for i in range(model.nu):
        if model.actuator(i).name.endswith(("_drive","_steer")):
            model.actuator_forcerange[i] *= ratio
            model.actuator_gainprm[i,0] *= math.sqrt(ratio)
            model.actuator_biasprm[i,1:3] *= math.sqrt(ratio)
    if earth and "gate_motor" in [model.actuator(i).name for i in range(model.nu)]:
        model.actuator("gate_motor").forcerange[:] = [-2500,2500]


def panel(scene):
    # Rigid movable witness slab below the roof at local station x=19.
    body = scene.worldbody.add_body(name="witness",mocap=True,pos=[19,0,-1.35])
    body.add_geom(type=mj.mjtGeom.mjGEOM_BOX,size=[2.2,1.9,.10],euler=[0,7.4069,0],
                  rgba=[.43,.37,.31,1],group=3)


class Equipment:
    def __init__(self,drive):
        self.drive = drive
        self.anchor = None
        self.reel = False
        self.hook = drive.data.site("rover_hook").xpos
        self.ids = [drive.model.actuator("rover_"+k).id for k in ("lift","pan","tilt")]
        self.light = [drive.model.light("rover_"+k).id for k in ("beam1","beam-1","scope")]
        self.cable_force = 0.
        self.target = 0.
        self.extension = 0.
        self.changed = False

    def lamps(self):
        active = self.drive.model.light_active
        active[self.light] = not active[self.light[0]]

    def attach(self):
        if self.anchor is not None:
            self.anchor = None
            return "Cable released"
        d = self.drive
        direction = d.orientation[:,0].copy()
        hit = np.zeros(1,np.int32)
        r = mj.mj_ray(d.model,d.data,self.hook.copy(),direction,None,True,d.chassis,hit)
        if not .6 < r < 14 or d.model.geom_bodyid[hit[0]]!=0:
            return "Aim front hook at fixed geometry 0.6-14 m away"
        self.anchor = self.hook+r*direction
        self.length = r
        return "Anchored | hold U to reel | H release"

    def step(self):
        d = self.drive
        dt = d.model.opt.timestep
        self.extension += np.clip(self.target-self.extension,-.23*dt,.23*dt)
        d.data.ctrl[self.ids[0]] = self.extension
        force = d.data.xfrc_applied[d.chassis]
        force[:] = 0.
        self.cable_force = 0.
        if self.anchor is not None:
            delta = self.anchor-self.hook
            r = np.linalg.norm(delta)
            if r < .38 or r>16:
                self.anchor = None
                return
            if self.reel:
                self.length = max(.4,self.length-.62*dt)
            self.cable_force = np.clip((r-self.length)*1350,0,520)
            force[:3] = delta/r*self.cable_force
            force[3:] = np.cross(self.hook-d.data.xipos[d.chassis],force[:3])

    def draw(self,scene):
        if self.anchor is not None and scene.ngeom<scene.maxgeom:
            g = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_CAPSULE,np.ones(3),self.hook,np.eye(3).ravel(),np.array(Y,np.float32))
            mj.mjv_connector(g,mj.mjtGeom.mjGEOM_CAPSULE,.012,self.hook,self.anchor)
            scene.ngeom+=1

    def readings(self):
        # Nominal synthetic transducer signals, not measured field concentrations.
        t = self.drive.data.time
        speed = abs(float(self.drive.data.qvel[self.drive.chassis_dof]))
        return 3+.4*math.sin(.4*t),0.12+.04*speed,18+.6*math.sin(.1*t)

    def telemetry(self):
        co,dust,temp = self.readings()
        return (f"SIM   CO {co:.1f} ppm   Dust {dust:.2f} mg/m3   {temp:.1f} C",
                f"Mast {self.extension*100:.0f} cm   Cable {self.cable_force:.0f} N   "+("LED ON" if self.drive.model.light_active[self.light[0]] else "LED OFF"))

