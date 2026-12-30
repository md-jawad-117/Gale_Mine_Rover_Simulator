"""Point-to-plane ICP and a six-axis pose graph for local surveys."""
import math
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def rz(angle):
    c,s = math.cos(angle),math.sin(angle)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])


class Surface:
    def __init__(self, cloud, neighbors=12):
        self.points = np.asarray(cloud,dtype=float)
        self.tree = cKDTree(self.points)
        distances,idx = self.tree.query(self.points,k=min(neighbors,len(cloud)))
        sides = self.points[idx]-self.points[:,None,:]
        cov = sides.transpose(0,2,1)@sides
        eig,basis = np.linalg.eigh(cov)
        self.normal = basis[:,:,0]
        self.good = (eig[:,1]>3*eig[:,0]) & (distances[:,-1]<1.6)

    def align(self,points,radius=.48,iterations=5,prior=6.,pivot=None):
        """Point-to-plane updates in XYZ and yaw with a wheel/IMU motion prior."""
        center = points.mean(0) if pivot is None else pivot
        state = np.zeros(4)
        for _ in range(iterations):
            local = (points-center)@rz(state[3]).T
            moved = local+center+state[:3]
            dist,index = self.tree.query(moved)
            use = (dist<radius)&self.good[index]
            if use.sum()<50:
                return np.zeros(4),0.,np.inf
            normals = self.normal[index[use]]
            residual = ((moved[use]-self.points[index[use]])*normals).sum(1)
            yaw = local[use,0]*normals[:,1]-local[use,1]*normals[:,0]
            J = np.column_stack((normals,yaw))
            W = J.T/(1+(residual/.10)**2)
            reg = np.diag([prior]*3+[prior*60])
            step = np.linalg.solve(W@J+reg,-W@residual-reg@state)
            state += step
            if np.linalg.norm(step)<.0006:
                break
        score = np.sum(np.abs(residual)<.105)/len(points)
        return state,score,np.median(np.abs(residual))



from scipy.spatial.transform import Rotation


def exp(v):
    return Rotation.from_rotvec(v).as_matrix()


def log(R):
    return Rotation.from_matrix(R).as_rotvec()


def fit(surface, points, center, radius, loop=False):
    delta = np.zeros(6)
    # A 125 ms body-velocity/gyro prediction is much tighter than wheel odometry.
    reg = np.diag([1,1,1,80,80,45] if loop else [160,160,160,85000,85000,85000])
    for k in range(10 if loop else 5):
        local = (points-center)@exp(delta[3:]).T
        moved = local+center+delta[:3]
        dist,idx = surface.tree.query(moved)
        use = (dist<max(.40,radius*.86**k)) & surface.good[idx]
        if use.sum()<45:
            return delta,0.,np.inf
        normals = surface.normal[idx[use]]
        residual = ((moved[use]-surface.points[idx[use]])*normals).sum(1)
        J = np.column_stack((normals,np.cross(local[use],normals)))
        W = J.T/(1+(residual/max(.07,.24*radius*.8**k))**2)
        step = np.linalg.solve(W@J+reg,-W@residual-reg@delta)
        delta[:3] += step[:3]
        delta[3:] = log(exp(step[3:])@exp(delta[3:]))
        if np.linalg.norm(step)<.0004:
            break
    return delta,np.sum(abs(residual)<.105)/len(points),np.median(abs(residual))


class Graph:
    def __init__(self):
        self.nodes = []
        self.edges = []
        self.last_loop = -100
        self.loops = self.matches = self.misses = 0
        self.target = None

    def match(self,points,pos):
        if self.target is not None and len(points)>150:
            travel = np.linalg.norm(pos-self.nodes[-1][2][:3])
            radius = min(.86,.45+.14*travel+.09*self.misses)
            step,score,error = fit(self.target,points[::3],pos,radius)
            if score>.46 and error<.075 and np.linalg.norm(step[:3])<.08 and np.linalg.norm(step[3:])<.008:
                self.matches += 1
                self.misses = 0
                return step
            self.misses += 1
        return np.zeros(6)

    def revisit(self,points,q,distance):
        pos = q[:3]
        candidates = sorted((np.linalg.norm(pos-old[:3]),i)
                            for i,(_,s,old,_) in enumerate(self.nodes[:-1])
                            if distance-s>16 and np.linalg.norm(pos-old[:3])<4.5)
        tried,verified = [],[]
        for _,i in candidates:
            if any(abs(i-j)<2 for j in tried):
                continue
            if len(tried)>=3:
                break
            tried.append(i)
            cloud = np.concatenate([node[3] for node in self.nodes[max(0,i-1):i+2]
                                    if distance-node[1]>14])
            surf = Surface(cloud)
            seed = np.zeros(3)
            dz = self.nodes[i][2][2]-pos[2]
            if abs(dz)>.55:
                seed[2] = dz
            delta,_,_ = fit(surf,points[::2]+seed,pos+seed,1.1,True)
            if np.linalg.norm(delta[:3])>.95 or np.linalg.norm(delta[3:])>.12:
                continue
            delta[:3] += seed
            R = exp(delta[3:])
            check = (points[1::2]-pos)@R.T+pos+delta[:3]
            dist,idx = surf.tree.query(check)
            residual = abs(((check-surf.points[idx])*surf.normal[idx]).sum(1))
            ok = (dist<.48)&surf.good[idx]&(residual<.09)
            score = ok.mean()
            ok_idx = idx[ok]
            if score>.58 and np.median(residual[ok])<.05 and np.linalg.eigvalsh(
                    surf.normal[ok_idx].T@surf.normal[ok_idx])[0]>.012*ok.sum():
                verified.append((score,i,delta))
        if not verified:
            return
        score,i,best = max(verified,key=lambda item:item[0])
        for quality,_,other in verified:
            if quality>score-.06 and (np.linalg.norm(other[:3]-best[:3])>.32 or
                                      np.linalg.norm(other[3:]-best[3:])>.035):
                return
        return i,np.r_[pos+best[:3],log(exp(best[3:])@exp(q[3:]))]

    def keyframe(self,points,pos,yaw,index,distance):
        if len(points)<160:
            return
        R = rz(yaw) if np.isscalar(yaw) else yaw
        q = np.r_[pos,log(R)]
        n = len(self.nodes)
        if n:
            prev = self.nodes[-1][2]
            if distance-self.nodes[-1][1]<1.25 and np.linalg.norm(log(R@exp(prev[3:]).T))<.48:
                return
            self.edges.append((n-1,n,self.relative(prev,q),1.))
        self.nodes.append([index,distance,q,points[::2].copy()])
        corrections = None
        if n-self.last_loop>=7:
            loop = self.revisit(points,q,distance)
            if loop:
                i,aligned = loop
                self.edges.append((i,n,self.relative(self.nodes[i][2],aligned),4.))
                self.loops += 1
                self.last_loop = n
                corrections = self.optimize()
        self.target = Surface(np.concatenate([node[3] for node in self.nodes[-4:]]))
        return corrections

    @staticmethod
    def relative(a,b):
        inv = exp(a[3:]).T
        return np.r_[inv@(b[:3]-a[:3]),log(inv@exp(b[3:]))]

    def optimize(self):
        poses = np.array([node[2] for node in self.nodes])
        i,j,obs,w = zip(*self.edges)
        i,j,obs = map(np.asarray,(i,j,obs))
        scale = np.asarray(w)[:,None]*[1,1,1,10,10,7]
        for _ in range(6):
            R = exp(poses[:,3:])
            arm = (R[i]@obs[:,:3,None]).squeeze(-1)
            error = np.column_stack((poses[j,:3]-poses[i,:3]-arm,
                        log(R[j]@(R[i]@exp(obs[:,3:])).transpose(0,2,1))))
            # World-frame increments with a fixed first keyframe.
            blocks = np.tile(np.eye(6),(len(i),1,1))
            left = -blocks
            left[:,:3,3:] = np.cross(np.eye(3),arm[:,None,:])
            a = np.concatenate((left,blocks),axis=2)*scale[:,:,None]
            edge,row,col = np.nonzero(a)
            cols = np.where(col<6,i[edge],j[edge])*6+col%6
            J = coo_matrix((a[edge,row,col],(6*edge+row,cols)),
                           shape=(6*len(i),6*len(poses))).tocsr()[:,6:]
            step = spsolve(J.T@J,-J.T@(scale*error).ravel()).reshape(-1,6)
            poses[1:,:3] += step[:,:3]
            poses[1:,3:] = log(exp(step[:,3:])@R[1:])
            if np.linalg.norm(step)<1e-5:
                break
        result = []
        for node,pose in zip(self.nodes,poses):
            index,_,old,cloud = node
            rot = exp(pose[3:])@exp(old[3:]).T
            shift = pose[:3]-rot@old[:3]
            node[2],node[3] = pose.copy(),cloud@rot.T+shift
            result.append((index,rot,shift))
        return result
