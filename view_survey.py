"""Inspect exported survey PLYs. Drag to orbit, right-drag to pan, wheel to zoom."""
from pathlib import Path
import sys

import numpy as np
import glfw
from OpenGL import GL
from survey_scan import POINT, survey_paths


def read_scan(path):
    with path.open("rb") as f:
        header = []
        for _ in range(32):
            line = f.readline().strip()
            if line == b"end_header":
                break
            header.append(line)
        if header[:2] != [b"ply", b"format binary_little_endian 1.0"]:
            raise ValueError("Select a PLY created by the mine survey tool")
        n = int(next(l for l in header if l.startswith(b"element vertex ")).split()[-1])
        data = np.fromfile(f,dtype=POINT,count=n)
        if len(data)!=n or n==0:
            raise ValueError("Incomplete point cloud")
    csv = path.with_suffix(".csv")
    route = np.loadtxt(csv,delimiter=",",skiprows=1,usecols=(1,2,3),ndmin=2) if csv.exists() else np.empty((0,3))
    return data,route


def change_banner(path,width):
    import json
    from PIL import Image, ImageDraw, ImageFont
    from compare_surveys import PALETTE, UNKNOWN
    info = json.loads(path.with_suffix(".json").read_text())
    canvas = Image.new("RGB",(1240,104),(14,35,49))
    draw = ImageDraw.Draw(canvas)
    def font(size):
        try:
            return ImageFont.truetype("segoeuib.ttf",size)
        except OSError:
            return ImageFont.load_default(size=size)
    draw.text((26,12),"ROOF SURVEY    /    Absolute normal change (mm)",font=font(23),fill="#f2f7fc")
    median = info["median_red_mm"]
    value = "No red points" if median is None else f"Red median   {median:.1f} mm"
    draw.text((1205,15),value,font=font(20),fill="#ffbd7b",anchor="ra")
    for i,(label,color) in enumerate(zip(["< 40","40 to < 80","80 to < 120","120 to < 180","180 or more","Unmeasured"],[*PALETTE,UNKNOWN])):
        x = 28+i*199
        draw.rectangle((x,64,x+21,85),tuple(map(int,color)))
        draw.text((x+31,61),label,font=font(17),fill="#deecf7")
    return np.ascontiguousarray(np.asarray(canvas.resize((width,max(1,int(width*104/1240)))))[::-1])


def view(path,preview=None):
    points,route = read_scan(path)
    xyz = np.ascontiguousarray(points["xyz"])
    rgb = np.ascontiguousarray(points["rgb"])
    heat = path.name.startswith("change_") and path.with_suffix(".json").exists()
    banner = None
    origin = (xyz.min(0)+xyz.max(0))*.5
    radius = max(5.,np.linalg.norm(np.ptp(xyz,axis=0))*.52)
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
    if preview:
        glfw.window_hint(glfw.VISIBLE,0)
    win = glfw.create_window(1240,780,f"Mine survey   |   {len(xyz):,} points   |   Drag orbit   Right pan   Wheel zoom   T plan   P path   R reset   Esc exit",None,None)
    if not win:
        glfw.terminate()
        raise RuntimeError("No OpenGL window")
    glfw.make_context_current(win)
    glfw.swap_interval(1)
    yaw,pitch,zoom,px,py = -25.,58.,1.42,0.,0.
    if heat:
        yaw,pitch,zoom,py = -10.,39.,1.8,-radius*.05
        red = xyz[np.all(rgb==[255,40,61],axis=1)]
        if len(red)>40:
            origin = np.median(red,axis=0)
            zoom = min(3.2,radius/6.)
            py = .65
    last = glfw.get_cursor_pos(win)
    show_path = True

    def move(w,x,y):
        nonlocal last,yaw,pitch,px,py
        dx,dy = x-last[0],y-last[1]
        last = x,y
        if glfw.get_mouse_button(w,glfw.MOUSE_BUTTON_LEFT):
            yaw += dx*.35
            pitch += dy*.35
        elif glfw.get_mouse_button(w,glfw.MOUSE_BUTTON_RIGHT):
            k = 2*radius/(zoom*max(1,glfw.get_window_size(w)[1]))
            px += k*dx
            py -= k*dy

    def scroll(w,x,y):
        nonlocal zoom
        zoom = min(100.,max(.3,zoom*1.16**y))

    def key(w,k,scan,action,mods):
        nonlocal yaw,pitch,zoom,px,py,show_path
        if action!=glfw.PRESS:
            return
        if k==glfw.KEY_ESCAPE:
            glfw.set_window_should_close(w,True)
        if k==glfw.KEY_T:
            yaw,pitch,zoom,px,py = 0.,0.,1.,0.,0.
        if k==glfw.KEY_P:
            show_path = not show_path
        if k==glfw.KEY_R:
            yaw,pitch,zoom,px,py = -25.,58.,1.42,0.,0.

    glfw.set_key_callback(win,key)
    glfw.set_cursor_pos_callback(win,move)
    glfw.set_scroll_callback(win,scroll)
    try:
        while not glfw.window_should_close(win):
            w,h = glfw.get_framebuffer_size(win)
            if not w or not h:
                glfw.wait_events()
                continue
            GL.glViewport(0,0,w,h)
            GL.glClearColor(.028,.052,.081,1.)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT|GL.GL_DEPTH_BUFFER_BIT)
            GL.glMatrixMode(GL.GL_PROJECTION)
            GL.glLoadIdentity()
            span = radius/zoom
            GL.glOrtho(-span*w/h,span*w/h,-span,span,-radius*4,radius*4)
            GL.glMatrixMode(GL.GL_MODELVIEW)
            GL.glLoadIdentity()
            GL.glTranslatef(px,py,0)
            GL.glRotatef(-pitch,1,0,0)
            GL.glRotatef(yaw,0,0,1)
            GL.glTranslatef(*-origin)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glPointSize(min(5,max(1.5,zoom*1.8)))
            GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
            GL.glEnableClientState(GL.GL_COLOR_ARRAY)
            GL.glVertexPointer(3,GL.GL_FLOAT,0,xyz)
            GL.glColorPointer(3,GL.GL_UNSIGNED_BYTE,0,rgb)
            GL.glDrawArrays(GL.GL_POINTS,0,len(xyz))
            GL.glDisableClientState(GL.GL_COLOR_ARRAY)
            GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
            GL.glDisable(GL.GL_DEPTH_TEST)
            if show_path:
                GL.glColor3f(1.,1.,1.)
                GL.glLineWidth(2.)
                GL.glBegin(GL.GL_LINE_STRIP)
                for p in route:
                    GL.glVertex3f(*p)
                GL.glEnd()
            if heat:
                if banner is None or banner.shape[1]!=w:
                    banner = change_banner(path,w)
                GL.glWindowPos2i(0,h-len(banner))
                GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT,1)
                GL.glDrawPixels(w,len(banner),GL.GL_RGB,GL.GL_UNSIGNED_BYTE,banner)
            if preview:
                from PIL import Image
                image = GL.glReadPixels(0,0,w,h,GL.GL_RGB,GL.GL_UNSIGNED_BYTE)
                Image.frombytes("RGB",(w,h),image).transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(preview)
                break
            glfw.swap_buffers(win)
            glfw.wait_events_timeout(.08)
    finally:
        glfw.destroy_window(win)
        glfw.terminate()


if __name__=="__main__":
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        surveys = survey_paths()
        path = surveys[-1] if surveys else None
    if path is None:
        raise SystemExit("No surveys yet. Press I while driving, then K to save.")
    view(path)

