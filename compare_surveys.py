"""Register two local surveys and estimate absolute normal displacement on shared surfaces."""
from datetime import datetime
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from mapping import Surface, rz
from survey_scan import DEST, POINT, survey_paths
from view_survey import read_scan, view

BANDS = np.array([.04,.08,.12,.18])
PALETTE = np.array([[46,115,230],[43,207,135],[250,219,70],[255,134,32],[255,40,61]],np.uint8)
UNKNOWN = [78,86,96]


def compare(baseline,repeat,folder=None):
    first,_ = read_scan(baseline)
    second,_ = read_scan(repeat)
    a,b = first["xyz"].astype(float),second["xyz"].astype(float)
    if min(len(a),len(b))<600:
        raise ValueError("Collect at least 600 points on each pass.")
    ref = Surface(a[::max(1,len(a)//140000)],18)
    sample = b[::max(1,len(b)//14000)]
    pivot = np.zeros(3)
    transform,score,err = ref.align(sample,.75,24,.1,pivot)
    if score<.48 or err>.065 or np.linalg.norm(transform[:3])>1.5 or abs(transform[3])>.18:
        raise ValueError("Poor registration. Start near the same position and heading and rescan common surfaces.")
    xyz = b@rz(transform[3]).T+transform[:3]
    values = np.full(len(xyz),np.nan)
    # Median over several baseline normal projections, with local plane tests.
    for start in range(0,len(xyz),20000):
        q = xyz[start:start+20000]
        dist,idx = ref.tree.query(q,k=9)
        residual = np.abs(np.sum((q[:,None,:]-ref.points[idx])*ref.normal[idx],axis=2))
        usable = (dist[:,-1]<.52)&(ref.good[idx].sum(1)>=6)&(dist[:,0]<.39)
        usable &= np.median(np.abs(residual-np.median(residual,1)[:,None]),1)<.038
        values[start:start+len(q)][usable] = np.median(residual[usable],axis=1)
    known = np.isfinite(values)
    if known.sum()<500:
        raise ValueError("Insufficient shared planar surfaces for comparison.")
    # Reject isolated speckles without classifying unsupported regions as stable.
    tree = cKDTree(xyz[known])
    d,ix = tree.query(xyz[known],k=7)
    values[known] = np.where(d[:,-1]<.42,np.median(values[known][ix],axis=1),np.nan)
    known = np.isfinite(values)
    if known.sum()<400:
        raise ValueError("Overlap is too sparse for a heatmap.")
    bands = np.searchsorted(BANDS,values,side="right")
    data = np.empty(len(xyz),POINT)
    data["xyz"] = xyz
    data["rgb"] = UNKNOWN
    data["rgb"][known] = PALETTE[bands[known]]
    name = datetime.now().strftime("change_%Y%m%d_%H%M%S_%f")
    comparison_folder = (folder or DEST / "changes") / name
    comparison_folder.mkdir(parents=True)
    path = comparison_folder / (name + ".ply")
    with path.open("wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\ncomment absolute normal displacement bands\n"
                 f"element vertex {len(data)}\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        data.tofile(f)
    np.savez_compressed(path.with_suffix(".npz"),xyz=xyz.astype("f4"),displacement_m=values.astype("f4"))
    red = known & (values>=BANDS[-1])
    report = dict(baseline=baseline.name,repeat=repeat.name,alignment_xyz_yaw=transform.tolist(),
                  inlier_fraction=float(score),alignment_median_m=float(err),
                  bands_mm=[40,80,120,180],point_counts=np.bincount(bands[known],minlength=5).tolist(),
                  unsupported=int((~known).sum()),median_red_mm=float(1000*np.median(values[red])) if red.any() else None,
                  red_center_m=np.median(xyz[red],axis=0).tolist() if red.any() else None)
    path.with_suffix(".json").write_text(json.dumps(report,indent=2))
    print(path,report)
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files",type=Path,nargs="*")
    parser.add_argument("--no-view",action="store_true")
    args=parser.parse_args()
    paths = args.files or survey_paths()[-2:]
    if len(paths)!=2:
        parser.error("Provide baseline.ply repeat.ply or collect two surveys first.")
    try:
        path=compare(*paths)
    except ValueError as e:
        parser.error(str(e))
    if not args.no_view:
        view(path)

