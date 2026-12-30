"""Offline simulator evaluation. No trajectory fitting or realignment."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw, ImageFont


def report(path):
    path = Path(path)
    track = np.loadtxt(path.with_suffix(".csv"),delimiter=",",skiprows=1,ndmin=2)
    ref = np.loadtxt(path.with_suffix(".reference.csv"),delimiter=",",skiprows=1,ndmin=2)
    if len(track)!=len(ref) or not np.allclose(track[:,0],ref[:,0]):
        raise ValueError("Reference timestamps differ")
    error = np.linalg.norm(track[:,1:4]-ref[:,1:4],axis=1)
    angle = (Rotation.from_quat(track[:,[5,6,7,4]])*
             Rotation.from_rotvec(ref[:,4:]).inv()).magnitude()
    length = np.linalg.norm(np.diff(ref[:,1:4],axis=0),axis=1).sum()
    summary = (f"{length:.1f} m driven    |    3D RMSE {np.mean(error**2)**.5:.3f} m    |    "
               f"Final {error[-1]:.3f} m    |    Peak {error.max():.3f} m    |    "
               f"Attitude RMS {np.degrees(np.mean(angle**2)**.5):.2f} deg")
    image = Image.new("RGB",(1120,650),"#102030")
    pen = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=19)
    def label(x,y,value,color="#eef7ff"):
        pen.text((x,y),value,fill=color,font=font)
    label(40,24,"MINE SURVEY    /    Scanner trajectory in local metres")
    label(40,62,summary)
    cyan,gold = "#45dfdb","#ffbc61"
    label(40,110,"MuJoCo reference",cyan)
    label(40,139,"SLAM estimate",gold)
    xy = np.vstack((track[:,1:3],ref[:,1:3]))
    center = (xy.max(0)+xy.min(0))/2
    scale = min([760,310]/np.maximum(np.ptp(xy,axis=0),.01))
    for data,color,width in [(ref,cyan,7),(track,gold,2)]:
        pts = (data[:,1:3]-center)*[scale,-scale]+[640,264]
        pen.line(list(map(tuple,pts)),fill=color,width=width)
    label(40,445,"3D position error  /  metres")
    t = track[:,0]
    peak = max(.01,error.max())
    for y,val in [(490,peak),(590,0)]:
        pen.line((110,y,1070,y),fill="#53677b")
        label(40,y-12,f"{val:.3f}")
    pen.line(list(zip(110+960*t/max(t[-1],.001),590-100*error/peak)),fill=gold,width=2)
    label(110,605,"0 s")
    label(960,605,f"{t[-1]:.1f} s")
    image.save(path.with_suffix(".accuracy.png"))
    return summary


if __name__=="__main__":
    import sys
    print(report(sys.argv[1]))
