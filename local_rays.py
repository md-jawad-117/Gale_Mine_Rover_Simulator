"""Use MuJoCo's own ray intersections on a range-bounded copy of the Gale heightfield."""
import mujoco as mj
import numpy as np


class LocalField:
    def __init__(self,model,limit):
        sx,sy,h,base = model.hfield_size[0]
        n = int(model.hfield_nrow[0])
        self.spacing = 2*sx/(n-1)
        self.grid = model.hfield_data[:n*n].reshape(n,n)
        self.zero = (n-1)//2
        self.k = int(np.ceil(limit/self.spacing))+2
        size = self.k*self.spacing
        count = 2*self.k+1
        self.model = mj.MjModel.from_xml_string(f"""<mujoco><asset>
            <hfield name="patch" nrow="{count}" ncol="{count}" size="{size} {size} {h} {base}"/>
            </asset><worldbody><geom type="hfield" hfield="patch"/></worldbody></mujoco>""")
        self.data = mj.MjData(self.model)
        mj.mj_forward(self.model,self.data)
        self.center = None

    def intersect(self,p,vec,limit):
        x,y = np.clip(np.rint(p[:2]/self.spacing).astype(int),-self.zero+self.k,self.zero-self.k)
        if self.center!=(x,y):
            self.center = x,y
            a,b = self.zero+x,self.zero+y
            self.model.hfield_data[:] = self.grid[b-self.k:b+self.k+1,a-self.k:a+self.k+1].ravel()
        origin = p-np.array([x*self.spacing,y*self.spacing,0.])
        n = vec.size//3
        ids,dist = np.empty(n,np.int32),np.empty(n)
        args = self.model,self.data,origin,vec,None,True,-1,ids,dist
        try:
            mj.mj_multiRay(*args,None,n,limit)
        except TypeError:
            mj.mj_multiRay(*args,n,limit)
        return dist

