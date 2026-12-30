"""Route replay in local SLAM coordinates. Only the simulated range driver sees world poses."""
import math
import numpy as np
import mujoco as mj


def bumper_ranges(drive,scale):
    """Virtual front scanner at the fairlead. Return points in chassis coordinates."""
    m,d = drive.model,drive.data
    az,el = np.meshgrid(np.linspace(-1.32,1.32,97),np.deg2rad([-6.,0.,10.,25.]))
    rays = np.stack((np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)),axis=-1).reshape(-1,3)
    mount = np.array([.94,0.,.06])*scale
    origin = drive.position+drive.orientation@mount
    directions = (rays@drive.orientation.T).ravel()
    ids = np.empty(len(rays),np.int32)
    ranges = np.empty(len(rays))
    drive.survey.cast(drive,origin,directions,drive.chassis,ids,ranges,5.)
    good = (ranges>0)&(ranges<5.)
    return mount+rays[good]*ranges[good,None]


def clearance(points,speed,scale,turning):
    # Chassis frame. Include front overhang, tracking margin, latency and braking.
    x,y,z = points.T
    band = (z>-.17*scale)&(z<1.38*scale)
    if turning and np.any(band & (np.hypot(x,y)<1.32*scale)):
        return False
    stop = 1.16*scale + .32*speed + speed**2/(2*1.15)
    return not np.any(band & (x>0) & (x<stop) & (np.abs(y)<1.04*scale))


class ReturnHome:
    def __init__(self):
        self.active = self.hold = False
        self.status = ""
        self.cmd = (0.,0.,True)
        self.brake_bias = {}
        self.resumable = False

    def stop(self,reason):
        self.active = False
        self.hold = True
        self.status = reason
        self.cmd = (0.,0.,True)
        return self.cmd

    def start(self,drive):
        s = drive.survey
        if self.active:
            return self.stop("Return canceled")
        if drive.preset not in ("geotech","survey","cargo"):
            return self.stop("Needs 4-wheel steering")
        if not s or not s.active or len(s.track)<4:
            return self.stop("Start I at home first")
        if drive.kit and drive.kit.anchor is not None:
            return self.stop("Release winch first")
        self.scale = 1.3 if drive.preset=="cargo" else 1.
        if self.status=="Home reached":
            return self.cmd
        if not self.resumable:
            self.end = len(s.track)
            self.index = self.end-1
        self.loop = -1
        self.refresh(s)
        if np.max(np.diff(self.length))>2.1 or np.linalg.norm(s.origin-self.route[self.index])>3.4:
            return self.stop("Route gap - manual")
        if self.length[-1]<1.5:
            return self.stop("Too little route")
        now = drive.data.time
        self.next = self.progress = now
        self.ready = now+.45
        self.best = np.inf
        self.active,self.hold = True,False
        self.resumable = True
        self.brake_bias.clear()
        self.status = "Braking before return"
        self.cmd = (0.,0.,True)

    def refresh(self,s):
        self.route = np.asarray(s.centers[:self.end])
        self.length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(self.route,axis=0),axis=1))]
        self.loop = s.graph.loops

    def control(self,drive):
        s = drive.survey
        now = drive.data.time
        if not s or not s.active or (drive.kit and drive.kit.anchor is not None):
            return self.stop("Sensor or winch stop")
        if now<self.next:
            return self.cmd
        self.next = now+.05-1e-9
        if now<self.ready:
            return self.cmd
        if self.status=="Braking before return" and np.linalg.norm(s.velocity)>.28:
            if now-self.ready>2.5:
                return self.stop("Unable to brake")
            return self.cmd
        if now-s.last_match>.85 or now-s.start-s.track[-1][0]>.42 or len(s.frames[-1])<150:
            return self.stop("Localization lost")
        if s.rotation[2,2]<.82 or not np.all(np.isfinite(s.origin)):
            return self.stop("Attitude stop")
        if self.loop!=s.graph.loops:
            self.refresh(s)
        # Advance only in sequence. Never jump to a spatially close crossing.
        p = s.origin
        while self.index>0 and np.linalg.norm(self.route[self.index]-p)<1.22:
            self.index-=1
        delta = self.route[self.index]-p
        dist = np.linalg.norm(delta)
        remaining = self.length[self.index]+dist
        if self.index==0 and dist<.34:
            return self.stop("Home reached")
        if dist>3.4:
            return self.stop("Off recorded route")
        if remaining<self.best-.14:
            self.progress,self.best = now,remaining
        if now-self.progress>11.:
            return self.stop("No progress")
        local = s.rotation.T@delta
        err = math.atan2(local[1],local[0])
        speed = np.linalg.norm(s.velocity)
        # The newest mast scan checks pivot clearance. A low front fan covers
        # the mast blind spot and checks the full stopping corridor when moving.
        cloud = (s.frames[-1]-p)@s.rotation
        pivot = abs(err)>.72
        if pivot:
            radius = np.hypot(cloud[:,0],cloud[:,1])
            if np.any((radius<1.32*self.scale)&(cloud[:,2]>-.17*self.scale)&(cloud[:,2]<1.38*self.scale)):
                return self.stop("Turn obstructed")
        else:
            obstacles = np.vstack((cloud,bumper_ranges(drive,self.scale)))
            # Refer height to the recorded chassis profile across grade breaks.
            # Use only the next few metres of this leg, never a crossing route.
            a = np.searchsorted(self.length,max(0.,self.length[self.index]-3.))
            segment = (self.route[a:self.index+1][::-1]-p)@s.rotation
            forward = np.r_[0.,segment[:,0]]
            inc = np.r_[True,forward[1:]>np.maximum.accumulate(forward)[:-1]+.01]
            profile = np.r_[0.,segment[:,2]][inc]
            offsets = np.interp(obstacles[:,0],forward[inc],profile)
            obstacles[:,2] -= np.clip(offsets,-.5,.5)
            if not clearance(obstacles,speed,self.scale,abs(err)>.32):
                return self.stop("Obstacle - stopped")
        v = min(1.35,drive.max_speed,remaining*.85)*max(0.,1-abs(err)/.72)
        turn = float(np.clip(2.05*err,-1.,1.))
        self.cmd = (v/drive.max_speed,turn,False)
        self.status = f"RETURN   {remaining:.1f} m left"
        return self.cmd

    def park(self,drive):
        # Integral wheel-speed feedback counters gravity on declines.
        for wheel,_,_ in drive.soil_wheels:
            motor,joint = wheel[2:4]
            rate = drive.data.qvel[drive.model.jnt_dofadr[joint]]
            bias = self.brake_bias.get(motor,0.)-5.*drive.model.opt.timestep*rate
            self.brake_bias[motor] = float(np.clip(bias,-2.,2.))
            drive.data.ctrl[motor] = self.brake_bias[motor]

