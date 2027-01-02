"""Local-frame mobile laser survey with body velocity/IMU prediction and LiDAR loop closure."""
from datetime import datetime
from pathlib import Path
import csv
import math

import mujoco as mj
import numpy as np
from mapping import Graph, exp, log

DEST = Path(__file__).resolve().parent / "results" / "surveys"
VOXEL = .12
RANGE = 38.
PERIOD = .125
POINT = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])


def survey_paths(folder=DEST):
    """Find saved point clouds in both the current and legacy layouts."""
    paths = [*folder.glob("mine_*.ply"), *folder.glob("mine_*/mine_*.ply")]
    return sorted(paths, key=lambda path: path.name)


def instrument(spec, chassis, scale,geo=False):
    body = spec.body(chassis)
    mount = np.array([.17,0,.41])*scale
    if not geo:
        from rover_design import scanner_lift
        head = spec.body("scan_lift")
        if head is None:
            head = scanner_lift(spec,body,scale)
        for dz, radius, height, color in [(-.065,.028,.045,[.19,.21,.22,1]),
                                          (-.02,.084,.065,[.085,.13,.16,1]),
                                          (.0,.085,.018,[.09,.93,.89,1])]:
            head.add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER,pos=mount+[0,0,dz*scale],
                          size=[radius*scale,height*scale,0],rgba=color,mass=0,contype=2,conaffinity=1)
        head.add_site(name="scanner",pos=mount,size=[.001,0,0],rgba=[0,0,0,0])
    body.add_site(name="imu",pos=[0,0,0],size=[.001,0,0],rgba=[0]*4)
    for name,kind in [("speed3",mj.mjtSensor.mjSENS_VELOCIMETER),("acc3",mj.mjtSensor.mjSENS_ACCELEROMETER),("gyro3",mj.mjtSensor.mjSENS_GYRO)]:
        spec.add_sensor(name=name,type=kind,objtype=mj.mjtObj.mjOBJ_SITE,objname="imu")


def colors(points):
    h = points[:,2]
    t = np.clip((h-h.min())/max(1.,np.ptp(h)),0,1)
    return np.column_stack([np.interp(t,[0,.45,.75,1],c) for c in
                            [(48,48,250,255),(104,223,206,100),(222,203,99,65)]]).astype(np.uint8)


class OnboardLidar:
    """Shared simulated scanner. World geometry stays inside the range sensor."""

    def __init__(self, drive):
        d = drive.data
        self.site = drive.model.site("rover_scanner").id
        self.geo = drive.kit is not None
        joint = "rover_lift" if self.geo else "rover_scan_lift"
        self.lift = d.joint(joint).qpos
        self.ids = np.empty(160*16,np.int32)
        self.ranges = np.empty(len(self.ids))
        self.patch = None
        if drive.terrain is not None:
            from local_rays import LocalField
            self.patch = LocalField(drive.model,RANGE)
            self.rocks = np.flatnonzero((drive.model.geom_group==5)&(drive.model.geom_bodyid!=0))
        self.allowed = np.ones(6,np.uint8)
        self.allowed[5] = 0
        self.robot = drive.model.body_rootid[drive.model.geom_bodyid] == drive.model.body_rootid[drive.chassis]

    def lever(self,drive):
        if self.geo:
            z = sum(drive.data.joint("rover_"+n).qpos[0] for n in ("lift","isolator"))
            return np.array([.025,0,.437+z])
        scale = 1.3 if drive.preset=="cargo" else 1.
        return np.array([.17*scale,0,.41*scale+self.lift[0]])

    def cast(self,drive,origin,vec,exclude,ids,dist,limit):
        d = drive.data
        # Separate terrain rays while retaining the nearby rock pool.
        terrain = self.patch is not None and not drive.underground
        if terrain:
            drive.model.geom_group[self.rocks] = 0
        try:
            args = (drive.model,d,origin,vec,self.allowed,True,exclude,ids,dist)
            try:
                mj.mj_multiRay(*args,None,len(ids),limit)
            except TypeError:  # Older MuJoCo bindings omit the normal buffer.
                mj.mj_multiRay(*args,len(ids),limit)
        finally:
            if terrain:
                drive.model.geom_group[self.rocks] = 5
        if terrain:
            ground = self.patch.intersect(origin,vec,limit)
            closer = (ground>0)&((dist<0)|(ground<dist))
            ids[closer] = drive.surface
            dist[closer] = ground[closer]

    def measure(self, drive, rng):
        # World pose is used ONLY for sensor simulation. Register local ranges with odometry.
        d = drive.data
        yaw,el = np.meshgrid((np.arange(160)+rng.random())*math.tau/160,
                             np.deg2rad(np.linspace(-32,28,16)))
        rays = np.stack([np.cos(el)*np.cos(yaw),np.cos(el)*np.sin(yaw),np.sin(el)],axis=-1).reshape(-1,3)
        vec = (rays @ d.site_xmat[self.site].reshape(3,3).T).ravel()
        self.cast(drive,d.site_xpos[self.site],vec,drive.model.site_bodyid[self.site],
                  self.ids,self.ranges,RANGE)
        keep = (self.ids>=0)&(~self.robot[self.ids])&(self.ranges>.35)&(self.ranges<=RANGE)
        distances = self.ranges[keep]+rng.normal(0,.015,keep.sum())
        return yaw, rays, keep, distances


class Survey(OnboardLidar):
    def __init__(self,drive):
        d = drive.data
        super().__init__(drive)
        self.speed = d.sensor("rover_speed3").data
        self.accel = d.sensor("rover_acc3").data
        self.graph = Graph()
        self.instruments = []
        self.frames = []
        self.raw = []
        self.reference = []
        self.dirty = False
        self.force = np.zeros(3)
        self.samples = 0
        self.velocity = np.zeros(3)
        self.mount = self.lever(drive)
        self.kit = drive.kit
        self.gyro = d.sensor("rover_gyro3").data
        # Level only once using simulated gravity direction. Initial heading defines +X.
        up = drive.orientation[2].copy()
        y = np.cross(up,[1.,0.,0.])
        if np.linalg.norm(y)<.01:
            y = np.cross(up,[0.,1.,0.])
        y /= np.linalg.norm(y)
        self.rotation = np.array([np.cross(y,up),y,up])
        self.q = np.empty(4)
        mj.mju_mat2Quat(self.q,self.rotation.ravel())
        self.ref_rotation = self.rotation@d.site_xmat[self.site].reshape(3,3).T
        self.ref_origin = d.site_xpos[self.site].copy()
        self.pos = np.zeros(3)
        self.origin = -self.rotation@self.mount
        self.rng = np.random.default_rng(288)
        self.active = True
        self.next = 0.
        self.start = d.time
        self.keys = set()
        self.chunks = []
        self.track = []
        self.centers = []
        self.last_match = -np.inf
        self.saved = 0
        self.preview = np.empty((0,3))
        self.distance = 0.
    @property
    def active(self):
        return self._active

    @active.setter
    def active(self, value):
        self._active = value
        if self.kit:
            self.kit.target = .44 if value else 0.
        self.force.fill(0)
        self.samples = 0

    def step(self,drive):
        dt = drive.model.opt.timestep
        gyro = self.gyro+self.rng.normal(0,.001,3)+[0,0,.00008]
        # MuJoCo reports local ground-relative velocity including lateral slip.
        # Integrate in the same body attitude as the velocity sample.
        force = self.accel+self.rng.normal(0,.045,3)
        if self.active:
            self.force += force
            self.samples += 1
        # Position/site sensors after mj_step describe the beginning of the step.
        # Advance from the previous sample before projecting this sweep.
        self.origin += self.velocity*dt
        self.velocity = self.rotation@(self.speed+self.rng.normal(0,.025,3))
        self.distance += np.linalg.norm(self.velocity)*dt
        self.mount = self.lever(drive)
        self.pos = self.origin+self.rotation@self.mount
        if self.active and drive.data.time >= self.next:
            self.next = max(self.next,drive.data.time-dt)+PERIOD
            mean = self.force/self.samples
            self.samples = 0
            self.force.fill(0)
            g = np.linalg.norm(drive.model.opt.gravity)
            norm = np.linalg.norm(mean)
            if g>0 and abs(norm-g)<.035*g and np.linalg.norm(gyro)<.09 and np.linalg.norm(self.velocity)<.35:
                tilt = np.cross(self.rotation@mean/norm,[0,0,1])
                if np.linalg.norm(tilt)<.10:
                    self.rotation = exp(.065*tilt)@self.rotation
                    self.pos = self.origin+self.rotation@self.mount
            self.scan(drive)
        mj.mju_quatIntegrate(self.q,gyro,dt)
        mj.mju_quat2Mat(self.rotation.ravel(),self.q)

    def scan(self,drive):
        d = drive.data
        yaw, rays, keep, distances = self.measure(drive, self.rng)
        raw = np.full(len(rays),np.nan,np.float32)
        raw[keep] = distances
        self.raw.append((yaw[0,0],raw))
        # Simulator reference is export-only.
        self.reference.append((d.time-self.start,
            *(self.ref_rotation@(d.site_xpos[self.site]-self.ref_origin)),
            *log(self.ref_rotation@d.site_xmat[self.site].reshape(3,3))))
        xyz = (rays[keep]*distances[:,None]) @ self.rotation.T+self.pos
        before = self.graph.matches
        correction = self.graph.match(xyz,self.pos)
        if self.graph.matches>before:
            self.last_match = d.time
        R = exp(correction[3:])
        xyz = (xyz-self.pos)@R.T+self.pos+correction[:3]
        self.rotation = R@self.rotation
        self.velocity = R@self.velocity
        self.pos += correction[:3]
        self.origin = self.pos-self.rotation@self.mount
        mj.mju_mat2Quat(self.q,self.rotation.ravel())
        if drive.kit:
            self.instruments.append((d.time-self.start,*drive.kit.readings(),d.joint("rover_lift").qpos[0],
                                     drive.kit.cable_force,self.graph.matches,self.graph.loops))
        self.centers.append(self.origin.copy())
        self.frames.append(xyz.astype(np.float32))
        self.track.append((d.time-self.start,*self.pos,*self.q,len(xyz)))
        updates = self.graph.keyframe(xyz,self.pos,self.rotation,len(self.track)-1,self.distance)
        if updates:
            self.dirty = True
            for n,(first,rot,shift) in enumerate(updates):
                end = updates[n+1][0] if n+1<len(updates) else len(self.track)
                for k in range(first if n else 0,end):
                    self.centers[k] = rot@self.centers[k]+shift
                    self.frames[k] = (self.frames[k]@rot.T+shift).astype(np.float32)

                    row = self.track[k]
                    mat = np.empty(9)
                    mj.mju_quat2Mat(mat,np.array(row[4:8]))
                    mj.mju_mat2Quat(self.q,(rot@mat.reshape(3,3)).ravel())
                    self.track[k] = (row[0],*(rot@row[1:4]+shift),*self.q,row[8])
            self.rotation = rot@self.rotation
            self.velocity = rot@self.velocity
            self.pos = rot@self.pos+shift
            self.origin = self.pos-self.rotation@self.mount
        self.insert(self.frames[-1])
        if self.chunks and (len(self.track)%4==1 or len(self.track)<5):
            # Bounded decimated plan view, independent of the mine blueprint.
            sample = self.frames[::max(1,len(self.frames)//500)]
            stride = max(1,math.ceil(sum(map(len,sample))/22000))
            self.preview = np.concatenate([c[::stride] for c in sample])

    def insert(self,xyz):
        cells = np.floor(xyz/VOXEL).astype(np.int64)
        keys = (cells[:,0]<<42) + (cells[:,1]<<21) + cells[:,2]
        fresh = []
        for index,key in enumerate(keys.tolist()):
            if key not in self.keys:
                fresh.append(index)
                self.keys.add(key)
        if fresh:
            self.chunks.append(xyz[fresh].astype(np.float32))

    def save(self,folder=DEST):
        if not self.chunks:
            return "No scan returns yet"
        name = datetime.now().strftime("mine_%Y%m%d_%H%M%S_%f")
        survey_folder = folder / name
        survey_folder.mkdir(parents=True)
        base = survey_folder / name
        if self.dirty:
            self.keys.clear()
            self.chunks.clear()
            for frame in self.frames:
                self.insert(frame)
            self.dirty = False
        np.savez(base.with_suffix(".raw.npz"),seconds=np.array(self.track)[:,0],
                 ranges_m=np.stack([r for _,r in self.raw]).reshape(-1,16,160),
                 azimuth_start_rad=np.array([a for a,_ in self.raw]),
                 elevation_rad=np.deg2rad(np.linspace(-32,28,16)))
        np.savetxt(base.with_suffix(".reference.csv"),self.reference,delimiter=",",
                   header="seconds,x_m,y_m,z_m,rx_rad,ry_rad,rz_rad",comments="")
        pts = np.concatenate(self.chunks)
        data = np.empty(len(pts),POINT)
        data["xyz"], data["rgb"] = pts, colors(pts)
        with base.with_suffix(".csv").open("w",newline="") as f:
            out = csv.writer(f)
            out.writerow("seconds x_m y_m z_m qw qx qy qz hits".split())
            out.writerows(self.track)
        if self.instruments:
            with base.with_suffix(".sensors.csv").open("w",newline="") as f:
                out = csv.writer(f)
                out.writerow("seconds sim_CO_ppm sim_dust_mg_m3 sim_temp_C mast_m cable_N ICP_updates loop_constraints".split())
                out.writerows(self.instruments)
        with base.with_suffix(".ply").open("wb") as f:
            f.write(("ply\nformat binary_little_endian 1.0\ncomment local survey metres\n"
                     f"element vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n"
                     "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
            data.tofile(f)
        self.last_path = base.with_suffix(".ply")
        self.saved = len(self.track)
        from survey_accuracy import report
        try:
            report(self.last_path)
        except (ValueError,OSError) as exc:
            print("Survey saved. Accuracy report unavailable",exc)
        return "Saved "+base.name+".ply"

    def draw(self,context,width,height):
        from drive_hud import canvas,rect,label,arrow,CYAN,MUTED,PANEL,AMBER
        from OpenGL import GL
        w = min(330,width-520)
        x,y = max(285,(width-w)//2),12
        with canvas(width,height):
            rect(x,y,w,159,PANEL)
            label(context,x+10,y+17,"LiDAR   "+("REC" if self.active else "PAUSED"),CYAN if self.active else AMBER)
            label(context,x+w-123,y+17,f"{len(self.keys):,} pts",MUTED)
            if len(self.preview):
                pts = self.preview[:,:2]
                lo,hi = np.minimum(pts.min(0),self.pos[:2]),np.maximum(pts.max(0),self.pos[:2])
                scale = min((w-20)/max(10,hi[0]-lo[0]),99/max(10,hi[1]-lo[1]))
                def project(p):
                    return (p-(lo+hi)/2)*[scale,-scale]+[width/2,y+78]
                GL.glPushClientAttrib(GL.GL_CLIENT_VERTEX_ARRAY_BIT)
                GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
                GL.glColor3f(.36,.78,.83)
                xy = np.ascontiguousarray(project(pts),np.float32)
                GL.glVertexPointer(2,GL.GL_FLOAT,0,xy)
                GL.glDrawArrays(GL.GL_POINTS,0,len(xy))
                GL.glPopClientAttrib()
                arrow(*project(self.centers[0][:2]),0,-1,6,(.2,1.,.45))
                arrow(*project(self.pos[:2]),self.rotation[0,0],-self.rotation[1,0],8,AMBER)
            label(context,x+10,y+149,f"ICP {self.graph.matches}  Loops {self.graph.loops}  {self.distance:.0f} m",MUTED)

