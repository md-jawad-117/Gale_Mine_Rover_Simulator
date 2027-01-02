"""Draw close surface detail and cheaper distant tiles over the measured terrain."""

from functools import lru_cache
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from tunnel import carve_field, lower_approach
from drive_presets import PORTAL_X, PORTAL_Y, TUNNEL_FLOOR



TILE = 259.0208
HALF = TILE / 2
POST = 2.0236
DETAIL_RADIUS = 16
IDENTITY = np.eye(3).ravel()
ROCK_SIZE_CLASSES = (0, 1, 2, 3, 4)
ROCK_SLOTS = 4
BASE_ROCK_DENSITY = .40
ROCK_FRACTION = .25
# New arrangement per launch, stable across resets and rover changes.
ROCK_SEED = np.random.SeedSequence().entropy
PORTAL_TILE = (3, 2)


def add_portal_view(spec, model, scenes):
    """Keep the surrounding tile visible through the gate without filling the gallery."""
    row, col = PORTAL_TILE
    field = mj.mj_name2id(model, mj.mjtObj.mjOBJ_HFIELD, f"high_{row}{col}")
    rows, cols = model.hfield_nrow[field], model.hfield_ncol[field]
    start = model.hfield_adr[field]
    offsets = np.fromfile(Path(scenes) / "gale-view" / "offsets.bin", dtype="<f8").reshape(8, 8, 2)
    heights = model.hfield_data[start:start+rows*cols].reshape(rows, cols)
    heights = heights*model.hfield_size[field, 2] + offsets[row, col, 0]
    u, v = np.meshgrid(np.linspace(0., 1., cols), np.linspace(0., 1., rows))
    x, y = (u + col - 4)*TILE, (v + 3 - row)*TILE
    # Preserve the hill over the roof. Only the row of faces crossing the
    # vertical portal plane needs an opening, sealed by the headwall.
    heights = np.where(x > PORTAL_X, heights, lower_approach(heights, x[0], y[:, 0]))
    grid = np.arange(rows*cols).reshape(rows, cols)
    a, b, c, d = grid[:-1,:-1], grid[:-1,1:], grid[1:,1:], grid[1:,:-1]
    center_y = (y[:-1,:-1]+y[1:,1:])/2.
    opening = (x[:-1,:-1] <= PORTAL_X) & (x[:-1,1:] > PORTAL_X) & (abs(center_y-PORTAL_Y)<4.2)
    # Embed the upper rim inside the masonry, so no sky is exposed.
    rim = np.unique(np.concatenate((b[opening], c[opening])))
    heights.flat[rim] = TUNNEL_FLOOR + 5.38
    x.flat[rim] = PORTAL_X + .32
    keep = ~opening
    faces = np.concatenate((np.stack((a[keep], b[keep], c[keep]), axis=1),
                            np.stack((a[keep], c[keep], d[keep]), axis=1)))
    spec.add_mesh(name="portal_surface", uservert=np.stack((x, y, heights), axis=-1).ravel(),
                  usertexcoord=np.stack((u, v), axis=-1).ravel(), userface=faces.ravel(),
                  userfacetexcoord=faces.ravel(), inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL,
                  smoothnormal=True, maxhullvert=24)


def add_rock_pool(spec):
    for size in ROCK_SIZE_CLASSES:
        for variant in range(3):
            mesh = f"stone_{size}_{variant}"
            for slot in range(ROCK_SLOTS):
                body = spec.worldbody.add_body(name=f"collision_{mesh}_{slot}", mocap=True, pos=[0, 0, -80.])
                body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=mesh, group=5,
                              conaffinity=9, friction=[.83, .006, .0002])


class TerrainView:
    def __init__(self, model, scenes):
        self.model = model
        self.stones_in_cell = lru_cache(maxsize=80)(self._stones_in_cell)
        self.ground = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "gale_surface")
        self.detail = NearGround(model)
        offsets = np.fromfile(Path(scenes) / "gale-view" / "offsets.bin", dtype="<f8").reshape(8, 8, 2)
        self.tiles = []
        self.rock_models = []
        self.rock_slots = {}
        self.rock_anchor = None
        self.portal_mesh = mj.mj_name2id(model, mj.mjtObj.mjOBJ_MESH, "portal_surface")
        self.portal_rotation = np.empty(9)
        mj.mju_quat2Mat(self.portal_rotation, model.mesh_quat[self.portal_mesh])
        for size in range(5):
            variants = []
            for variant in range(3):
                index = mj.mj_name2id(model, mj.mjtObj.mjOBJ_MESH, f"stone_{size}_{variant}")
                rotation = np.empty(9)
                mj.mju_quat2Mat(rotation, model.mesh_quat[index])
                variants.append((index, model.mesh_pos[index], rotation.reshape((3, 3))))
                if size in ROCK_SIZE_CLASSES:
                    names = [f"collision_stone_{size}_{variant}_{slot}" for slot in range(ROCK_SLOTS)]
                    bodies = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name) for name in names]
                    self.rock_slots[index] = model.body_mocapid[bodies]
            self.rock_models.append(variants)
        for row in range(8):
            for col in range(8):
                label = f"{row}{col}"
                x, y = (col - 3.5) * TILE, (3.5 - row) * TILE
                variants = []
                for variant, z in zip(("high", "low"), offsets[row, col]):
                    field = mj.mj_name2id(model, mj.mjtObj.mjOBJ_HFIELD, f"{variant}_{label}")
                    variants.append((field, np.array([x, y, carve_field(model, field, x, y, z)])))
                mat = mj.mj_name2id(model, mj.mjtObj.mjOBJ_MATERIAL, f"ground_{label}")
                texture = mj.mj_name2id(model, mj.mjtObj.mjOBJ_TEXTURE, f"photo_{label}")
                self.tiles.append((x, y, *variants, mat, texture, (row, col) == PORTAL_TILE))

    def add_tiles(self, scene, *, show_portal=False):
        camera = scene.camera[0]
        fx, fy = camera.forward[:2]
        length = math.hypot(fx, fy)
        if length > .01:
            fx, fy = fx / length, fy / length
        for x, y, close, far, material, texture, portal in self.tiles:
            dx, dy = x - camera.pos[0], y - camera.pos[1]
            along, side = dx * fx + dy * fy, dy * fx - dx * fy
            if length > .01 and (along < -190 or abs(side) > max(0., along) * 1.25 + 300):
                continue
            if portal and show_portal:
                geom = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_MESH, np.ones(3), self.model.mesh_pos[self.portal_mesh],
                                self.portal_rotation, self.model.mat_rgba[material])
                geom.dataid, geom.matid, geom.texid = 2*self.portal_mesh, material, texture
                geom.texrepeat[:] = (1., 1.)
                geom.specular = 0.
                scene.ngeom += 1
            else:
                distance = math.hypot(max(0., abs(dx) - HALF), max(0., abs(dy) - HALF))
                field, pos = close if distance < 48 else far
                draw_field(self.model, scene, field, pos, material, texture)

    def _stones_in_cell(self, col, row, data):
        cell = [col + 512, row + 512]
        original = np.random.default_rng([*cell, 7201])
        previous = round(BASE_ROCK_DENSITY * int(original.integers(12, 38)))
        rng = np.random.default_rng([*cell, ROCK_SEED])
        # Stochastic rounding keeps odd cell counts unbiased.
        count = math.floor(previous * ROCK_FRACTION + rng.random())
        rocks = []
        top = self.model.hfield_size[0, 2] + 5.
        down = np.array([0., 0., -1.])
        for _ in range(count):
            # Favor separated locations without lining the stones up on a grid.
            for attempt in range(12):
                x, y = 8 * (col + rng.random()), 8 * (row + rng.random())
                if all((x-r[4][0])**2 + (y-r[4][1])**2 >= 1.25**2 for r in rocks):
                    break
            point = np.array([x, y, top])
            if -32. < point[0]-PORTAL_X < 12. and abs(point[1]-PORTAL_Y) < 9.:
                continue
            ray = mj.mj_rayHfield(self.model, data, self.ground, point, down)
            if ray < 0:
                continue
            size = min(4, int(rng.random() ** 1.75 * 5))
            mesh, offset, mesh_rotation = self.rock_models[size][rng.integers(0, 3)]
            point[2] = top - ray
            anchor = point.copy()
            angle = rng.uniform(0, 2 * math.pi)
            c, s = math.cos(angle), math.sin(angle)
            yaw = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            point += yaw @ offset
            frame = (yaw @ mesh_rotation).ravel()
            base = rng.uniform(.27, .55)
            color = np.array([base * 1.14, base * .87, base * .70, 1.], dtype=np.float32)
            quaternion = np.array([math.cos(angle/2), 0., 0., math.sin(angle/2)])
            rocks.append((point, mesh, frame, color, anchor, quaternion))
        return rocks

    def reset_rocks(self):
        self.rock_anchor = None

    def update_rock_colliders(self, data, position, underground):
        x, y = position[:2]
        anchor = math.floor(x / 3), math.floor(y / 3), underground
        if self.rock_anchor == anchor:
            return
        self.rock_anchor = anchor
        for slots in self.rock_slots.values():
            data.mocap_pos[slots] = [0., 0., -80.]
        if underground:
            return
        col, row = math.floor(x / 8), math.floor(y / 8)
        candidates = []
        for i in range(col-2, col+3):
            for j in range(row-2, row+3):
                for point, mesh, _frame, _color, center, quaternion in self.stones_in_cell(i, j, data):
                    if mesh in self.rock_slots:
                        distance = math.hypot(point[0]-x, point[1]-y)
                        if distance < 13.:
                            candidates.append((distance, mesh, center, quaternion))
        counts = {}
        for _distance, mesh, center, quaternion in sorted(candidates, key=lambda item: item[0]):
            slot = counts.get(mesh, 0)
            if slot < ROCK_SLOTS:
                mocap = self.rock_slots[mesh][slot]
                data.mocap_pos[mocap] = center
                data.mocap_quat[mocap] = quaternion
                counts[mesh] = slot + 1

    def add_stones(self, scene, data, position):
        x, y = position[:2]
        col, row = math.floor(x / 8), math.floor(y / 8)
        camera = scene.camera[0]
        for i in range(col - 2, col + 3):
            for j in range(row - 2, row + 3):
                for point, mesh, frame, color, _center, _quaternion in self.stones_in_cell(i, j, data):
                    if scene.ngeom == scene.maxgeom:
                        return
                    dx, dy = point[0] - camera.pos[0], point[1] - camera.pos[1]
                    if dx * dx + dy * dy > 22**2 or dx * camera.forward[0] + dy * camera.forward[1] < -1.:
                        continue
                    geom = scene.geoms[scene.ngeom]
                    mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_MESH, np.ones(3), point, frame, color)
                    geom.dataid = 2*mesh
                    geom.specular = .03
                    scene.ngeom += 1


def draw_field(model, scene, field, pos, material, texture):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_HFIELD, model.hfield_size[field, :3],
                    pos, IDENTITY, model.mat_rgba[material])
    geom.dataid = field
    geom.matid = material
    geom.texid = texture
    geom.texrepeat[:] = (1., 1.)
    geom.specular = 0
    geom.shininess = 0
    geom.category = mj.mjtCatBit.mjCAT_STATIC
    scene.ngeom += 1


class NearGround:
    """Blend a cosmetic grain pattern into HiRISE albedo near the rover."""

    def __init__(self, model):
        self.model = model
        self.mesh = mj.mj_name2id(model, mj.mjtObj.mjOBJ_MESH, "near_detail_grid")
        self.texture = mj.mj_name2id(model, mj.mjtObj.mjOBJ_TEXTURE, "near_gravel")
        self.material = mj.mj_name2id(model, mj.mjtObj.mjOBJ_MATERIAL, "near_ground")
        self.texels = self.texture_data(self.texture)
        photo = mj.mj_name2id(model, mj.mjtObj.mjOBJ_TEXTURE, "hirise_red")
        self.photo = self.texture_data(photo)[:, :, 0]
        size = len(self.texels)
        rng = np.random.default_rng(5039)
        grain = rng.standard_normal((size, size), dtype=np.float32)
        clusters = np.repeat(np.repeat(rng.standard_normal((size // 4, size // 4), dtype=np.float32), 4, axis=0), 4, axis=1)
        self.grain = grain * 3.7 + clusters * 4.4
        along = (np.arange(size) + .5) / size
        edge = np.minimum(along, 1 - along)
        fade = np.clip(edge / .22, 0, 1).astype(np.float32)
        self.fade = np.minimum(fade[:, None], fade[None, :])
        self.along = along
        axis = np.arange(-DETAIL_RADIUS, DETAIL_RADIUS+1) * POST
        self.grid_x, self.grid_y = np.meshgrid(axis, axis)
        n = model.hfield_nrow[0]
        self.elevation = model.hfield_data[:n*n].reshape(n, n) * model.hfield_size[0, 2]
        self.center = None
        self.position = np.zeros(3)

    def texture_data(self, texture):
        model = self.model
        height, width = model.tex_height[texture], model.tex_width[texture]
        buffer = model.tex_data if hasattr(model, "tex_data") else model.tex_rgb
        nchannel = model.tex_nchannel[texture] if hasattr(model, "tex_nchannel") else 3
        start = model.tex_adr[texture]
        return buffer[start:start + height * width * nchannel].reshape(height, width, nchannel)

    def update(self, x, y, context):
        center = (round((x / POST + 512) / 8) * 8, round((y / POST + 512) / 8) * 8)
        cx, cy = center
        if not (DETAIL_RADIUS <= cx <= 1024 - DETAIL_RADIUS and DETAIL_RADIUS <= cy <= 1024 - DETAIL_RADIUS):
            return False
        if center == self.center:
            return True
        r, c = cy - DETAIL_RADIUS, cx - DETAIL_RADIUS
        h = self.elevation[r:r+33, c:c+33].copy()
        # Preserve the stitched visual tile borders while copying the measured posts.
        for k in range(33):
            if (r + k) % 128 == 0:
                h[k, 1::2] = (h[k, :-2:2] + h[k, 2::2]) / 2
            if (c + k) % 128 == 0:
                h[1::2, k] = (h[:-2:2, k] + h[2::2, k]) / 2
        low = h.min()
        vertex = self.model.mesh_vertadr[self.mesh]
        normal = self.model.mesh_normaladr[self.mesh]
        self.model.mesh_vert[vertex:vertex+33**2] = np.column_stack(
            [self.grid_x.ravel(), self.grid_y.ravel(), (h-low).ravel()])
        sy, sx = np.gradient(h, POST)
        normals = np.column_stack([-sx.ravel(), -sy.ravel(), np.ones(h.size)])
        self.model.mesh_normal[normal:normal+33**2] = normals/np.linalg.norm(normals, axis=1)[:, None]
        self.position[:] = [(cx - 512) * POST, (cy - 512) * POST, low + .019]

        # Sample the true orthoimage in north-first row order.
        pixels = len(self.photo)
        u = (c + 32 * self.along) * pixels / 1024 - .5
        v = (1024 - r - 32 * (1 - self.along)) * pixels / 1024 - .5
        x0 = np.clip(u.astype(int), 0, pixels-2)
        y0 = np.clip(v.astype(int), 0, pixels-2)
        wx = (u - x0).astype(np.float32)[None, :]
        wy = (v - y0).astype(np.float32)[:, None]
        top = self.photo[y0[:, None], x0] * (1 - wx) + self.photo[y0[:, None], x0 + 1] * wx
        bottom = self.photo[y0[:, None] + 1, x0] * (1 - wx) + self.photo[y0[:, None] + 1, x0 + 1] * wx
        real = (top * (1 - wy) + bottom * wy) * .87 + 19
        size = len(self.texels)
        shift = ((-cy * size // 32) % size, (cx * size // 32) % size)
        noise = np.roll(self.grain, shift, axis=(0, 1)) * self.fade
        self.texels[:] = np.clip(real + noise, 0, 255).astype(np.uint8)[:, :, None]
        mj.mjr_uploadTexture(self.model, context, self.texture)
        mj.mjr_uploadMesh(self.model, context, self.mesh)
        self.center = center
        return True

    def add(self, scene, position, context):
        if self.update(*position[:2], context):
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_MESH, np.ones(3), self.position,
                            IDENTITY, self.model.mat_rgba[self.material])
            geom.dataid = 2*self.mesh
            geom.matid = self.material
            geom.texid = self.texture
            geom.texcoord = 1
            geom.texrepeat[:] = (1., 1.)
            geom.specular = geom.shininess = 0.
            scene.ngeom += 1
