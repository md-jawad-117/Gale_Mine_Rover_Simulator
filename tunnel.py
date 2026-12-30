"""Connect a fictional tunnel to an excavated approach in the Gale training map."""


import numpy as np

from drive_presets import PORTAL_X, PORTAL_Y, TRENCH_TOP, TRENCH_X, TUNNEL_FLOOR
from mine_gallery import FLOOR, centerline, grade_elevation


PORTAL_CUT_END = PORTAL_X + 11.


def approach_height(x, y, surface):
    if TRENCH_X <= x <= PORTAL_X+2. and abs(y-PORTAL_Y) < 2.6:
        fraction = min(1., (x-TRENCH_X)/(PORTAL_X-TRENCH_X))
        return max(surface, TRENCH_TOP+(TUNNEL_FLOOR-TRENCH_TOP)*fraction)
    return surface


def lower_approach(heights, east, north):
    x = east[None, :]
    local = east - PORTAL_X - 2.
    center = np.array([centerline(t) for t in local])
    across = np.abs(north[:, None] - PORTAL_Y - center)
    blend_x = np.clip((x-TRENCH_X+2.5)/3.5, 0., 1.) * np.clip((PORTAL_CUT_END-x)/5., 0., 1.)
    inner = np.clip((x-PORTAL_X+7.)/7., 0., 1.)
    blend_y = np.clip((7.+2.*inner-across)/(3.3-.7*inner), 0., 1.)
    fraction = np.clip((x - TRENCH_X) / (PORTAL_X-TRENCH_X), 0., 1.)
    grade = np.array([grade_elevation(t)-FLOOR for t in local])
    floor = TRENCH_TOP + (TUNNEL_FLOOR-TRENCH_TOP)*fraction + grade - .27 - .65*inner
    return heights - np.maximum(0., heights-floor)*blend_x*blend_y


def carve_field(model, field, x, y, base):
    sx, sy, height, _depth = model.hfield_size[field]
    if x+sx < TRENCH_X-3 or x-sx > PORTAL_CUT_END or abs(y-PORTAL_Y) > sy+15:
        return base
    rows, cols = model.hfield_nrow[field], model.hfield_ncol[field]
    start = model.hfield_adr[field]
    data = model.hfield_data[start:start+rows*cols].reshape(rows, cols)
    east = np.linspace(x-sx, x+sx, cols)
    north = np.linspace(y-sy, y+sy, rows)
    cropped = lower_approach(data*height + base, east, north)
    new_base = min(base, float(cropped.min()))
    model.hfield_size[field, 2] = max(height, float(cropped.max()) - new_base)
    data[:] = (cropped-new_base) / model.hfield_size[field, 2]
    return new_base
