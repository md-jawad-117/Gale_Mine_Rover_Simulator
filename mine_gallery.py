"""Connected development headings. Grid units are six metres."""
import math

FLOOR = -3.5
# Each polyline joins the existing network. Adjacent cells share open faces.
ROUTES = [
    [(0,0),(11,0),(11,3),(17,3),(17,0),(27,0),(27,-3),(34,-3),(34,0),(40,0)],
    [(5,0),(5,7),(10,7),(10,10),(17,10),(17,3)],
    [(8,0),(8,-6),(14,-6),(14,-9),(21,-9),(21,0)],
    [(14,3),(14,-3),(8,-3)], [(5,4),(8,4),(8,7)],
    [(17,7),(23,7),(23,4),(30,4),(30,9),(36,9),(36,0)],
    [(24,0),(24,4)], [(33,9),(33,6),(36,6)],
    [(27,-3),(27,-9),(33,-9),(33,-6),(38,-6),(38,0)],
    [(21,-6),(24,-6),(24,-9),(27,-9)],
    [(30,-3),(30,1),(33,1)], [(11,7),(14,7),(14,10)],
    [(5,7),(5,10)], [(10,10),(10,12),(7,12)],
    [(17,10),(20,10),(20,12)], [(23,7),(26,7),(26,10)],
    [(14,-6),(18,-6),(18,-3)], [(8,-6),(5,-6),(5,-9)],
    [(30,-9),(30,-12),(34,-12)], [(36,4),(40,4),(40,7)],
    [(38,-6),(40,-6),(40,-9)], [(21,0),(21,2)],
    [(11,-3),(11,-5)], [(27,4),(27,2)], [(33,-6),(33,-3)],
]
DIRS = [(1,0),(0,1),(-1,0),(0,-1)]


def layout():
    cells = set()
    for line in ROUTES:
        for (x,y),(u,v) in zip(line,line[1:]):
            assert x == u or y == v
            cells.update((i,j) for i in range(min(x,u),max(x,u)+1)
                         for j in range(min(y,v),max(y,v)+1))
    return cells


CELLS = layout()


def centerline(x):
    return 0.


def grade_elevation(x):
    return FLOOR + sum(slope * max(0., min(x, b)-a) for a,b,slope in
                       [(4,40,-.13),(52,76,.055),(82,118,-.17),
                        (130,160,-.08),(166,196,.10),(202,238,-.15)])


def section(x,y):
    cell = (math.floor((x+2)/6), round(y/6))
    i,j = cell
    count = sum((i+a,j+b) in CELLS for a,b in DIRS)
    return ("Survey face" if count == 1 and i else "Crosscut" if count >= 3
            else "Decline" if grade_elevation(x+1)<grade_elevation(x) else "Gallery")
