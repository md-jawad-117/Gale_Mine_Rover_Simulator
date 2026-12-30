"""Batch HUD glyphs into one draw per canvas."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from OpenGL import GL

pending = []
texture = None


def label(context,x,y,text,color=(.86,.93,.95)):
    pending.append((round(x),round(y),text,color))


def flush():
    global texture
    if not pending:
        return
    if texture is None or not GL.glIsTexture(texture):
        img = Image.new("L",(128*10,20))
        try:
            font = ImageFont.truetype("consolab.ttf",14)
        except OSError:
            font = ImageFont.load_default(size=13)
        draw = ImageDraw.Draw(img)
        for i in range(32,127):
            draw.text((10*i,0),chr(i),font=font,fill=255)
        texture = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D,texture)
        GL.glTexParameteri(GL.GL_TEXTURE_2D,GL.GL_TEXTURE_MIN_FILTER,GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D,GL.GL_TEXTURE_MAG_FILTER,GL.GL_NEAREST)
        GL.glTexImage2D(GL.GL_TEXTURE_2D,0,GL.GL_ALPHA,img.width,img.height,0,GL.GL_ALPHA,GL.GL_UNSIGNED_BYTE,img.tobytes())
    lengths = [len(row[2]) for row in pending]
    if not sum(lengths):
        pending.clear()
        return
    glyphs = np.frombuffer("".join(row[2] for row in pending).encode("ascii","replace"),np.uint8)
    origin = np.repeat(np.array([[x,y,*c[:3]] for x,y,_,c in pending],np.float32),lengths,axis=0)
    origin[:,0] += 8*(np.arange(len(glyphs))-np.repeat(np.cumsum(lengths)-lengths,lengths))
    pending.clear()
    quads = np.empty((len(glyphs),4,7),np.float32)
    quads[:,:,0] = origin[:,0,None]+[0,10,10,0]
    quads[:,:,1] = origin[:,1,None]+[-13,-13,7,7]
    quads[:,:,2] = (glyphs[:,None]+[0,1,1,0])/128.
    quads[:,:,3] = [0,0,1,1]
    quads[:,:,4:] = origin[:,None,2:]
    GL.glEnable(GL.GL_TEXTURE_2D)
    GL.glBindTexture(GL.GL_TEXTURE_2D,texture)
    GL.glTexEnvi(GL.GL_TEXTURE_ENV,GL.GL_TEXTURE_ENV_MODE,GL.GL_MODULATE)
    GL.glPushClientAttrib(GL.GL_CLIENT_VERTEX_ARRAY_BIT)
    for flag,func,arr in [(GL.GL_VERTEX_ARRAY,GL.glVertexPointer,quads[:,:,:2]),
                          (GL.GL_TEXTURE_COORD_ARRAY,GL.glTexCoordPointer,quads[:,:,2:4]),
                          (GL.GL_COLOR_ARRAY,GL.glColorPointer,quads[:,:,4:])]:
        GL.glEnableClientState(flag)
        func(arr.shape[2],GL.GL_FLOAT,0,np.ascontiguousarray(arr))
    GL.glDrawArrays(GL.GL_QUADS,0,len(glyphs)*4)
    GL.glPopClientAttrib()
    GL.glDisable(GL.GL_TEXTURE_2D)

