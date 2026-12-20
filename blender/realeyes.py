# Moonlit Studio: real eyes. From two lines per eye to round eyeballs that can look around, eyelids that close over them and
# lashes that go down with the lid. The painted eyes are cut out of the head and these parts take their place:
#   Eye_L, Eye_R        the eyeballs, in the character's own eye colours, each with its origin in its middle
#   Lid_L, Lid_R        the skin round the eye, with the shape EyeBlink_L / EyeBlink_R
#   Lashes_L, Lashes_R  new lashes with the same shape (only where the model's own lashes stick out of the face)
# make() builds them, save() keeps them, put_back() places them in a download without working them out again.
import json,math,os
import bmesh,bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import blinklib as B
import studio_lib as L
PW,PH=6000,2400
sm=lambda t:(lambda t:t*t*(3-2*t))(np.clip(t,0,1))
def gauss(F,s,ax,wrap=False):
    if s<=0: return F
    r=int(3*s+1); k=np.exp(-.5*(np.arange(-r,r+1)/s)**2); k/=k.sum(); G=np.moveaxis(np.asarray(F,float),ax,0); n=len(G)
    ix=(np.arange(-r,n+r)%n) if wrap else np.clip(np.arange(-r,n+r),0,n-1); pad=G[ix]; return np.moveaxis(sum(k[i]*pad[i:i+n] for i in range(2*r+1)),0,ax)
def samp(F,x,y):
    h,w=F.shape[:2]; x=np.clip(x-.5,0,w-1.001); y=np.clip(y-.5,0,h-1.001); i,j=x.astype(int),y.astype(int); a,b=x-i,y-j
    if F.ndim==3: a,b=a[...,None],b[...,None]
    return F[j,i]*(1-a)*(1-b)+F[j,i+1]*a*(1-b)+F[j+1,i]*(1-a)*b+F[j+1,i+1]*a*b
def inside(q,poly):
    o=np.zeros(len(q),bool)
    for (x1,y1),(x2,y2) in zip(poly,np.roll(poly,-1,0)):
        if y1!=y2: o^=((q[:,1]>min(y1,y2))&(q[:,1]<=max(y1,y2))&(q[:,0]<(q[:,1]-y1)*(x2-x1)/(y2-y1)+x1))
    return o
def slide(F,r,fn):                                   # running max / min over a square of 2r+1
    for ax in (0,1):
        G=np.moveaxis(F,ax,0); n=len(G); out=G.copy()
        for d in range(1,r+1): out=fn(out,fn(G[np.clip(np.arange(n)+d,0,n-1)],G[np.clip(np.arange(n)-d,0,n-1)]))
        F=np.moveaxis(out,0,ax)
    return F
def fill(I,ok):                                      # holes are filled from what is round them
    if min(ok.shape)<4 or ok.all(): return np.where(ok[...,None],I,I[ok].mean(0) if ok.any() else 0)
    h,w=ok.shape; H,Wd=(h+1)//2*2,(w+1)//2*2; P=np.zeros((H,Wd,I.shape[2])); K=np.zeros((H,Wd)); P[:h,:w]=I*ok[...,None]; K[:h,:w]=ok
    s=lambda Z:Z[::2,::2]+Z[1::2,::2]+Z[::2,1::2]+Z[1::2,1::2]; k=s(K); p=s(P)/np.maximum(k,1e-9)[...,None]; low=fill(p,k>0)
    yy,xx=np.mgrid[0:h,0:w]; up=samp(low,(xx+.5)/2,(yy+.5)/2) if min(low.shape[:2])>1 else np.broadcast_to(low[0,0],I.shape); return np.where(ok[...,None],I,up)
lum=lambda c:c@np.array([.3,.59,.11])
def even(P,n,s=16):
    P=np.asarray(P,float); l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; q=np.stack([np.interp(np.linspace(0,l[-1],801),l,P[:,k]) for k in (0,1)],1)
    a,b=q[0].copy(),q[-1].copy(); q=gauss(np.concatenate([2*a-q[60:0:-1],q,2*b-q[-2:-62:-1]]),s,0)[60:-60]; q[0],q[-1]=a,b; return q[np.linspace(0,800,n).round().astype(int)]
PT,PV=np.array([0,.08,.19,.33,.58,1.]),np.array([1,.94,.66,.36,.075,0])     # how much of the closing the skin above the edge takes along (measured on a scanned face)
NS,NR=160,44

SURE=False                                           # True: pictures by the processor (slower, but sure)
class Face:
    """The eyes of the model seen straight from the front: a picture of its bare colours, and how deep every spot lies"""
    def __init__(s,m,E,work):
        s.c=np.mean([E[k][q] for k in "LR" for q in ("inner","outer")],0); wide=float(np.linalg.norm(np.array(E["L"]["outer"])-np.array(E["R"]["outer"]))); s.S=wide*1.5
        s.A=s.picture(m,wide,work)
        V,_=B._world(m); me=m.data; me.calc_loop_triangles(); tri=np.empty(len(me.loop_triangles)*3,np.int32); me.loop_triangles.foreach_get("vertices",tri); tri=tri.reshape(-1,3)
        tri=tri[((np.abs(V[:,0]-s.c[0])<s.S*.52)&(np.abs(V[:,2]-s.c[2])<s.S*.22)&(V[:,1]<s.c[1]+wide)&(V[:,1]>s.c[1]-4*wide))[tri].all(1)]
        if not len(tri): raise ValueError("there is no face behind them")
        used=np.unique(tri); rm=np.full(len(V),-1); rm[used]=np.arange(len(used)); tree=BVHTree.FromPolygons(V[used].tolist(),rm[tri].tolist()); nx,nz=900,360; D=np.full((nz,nx),np.nan); ahead=Vector((0,1,0))
        for r in range(nz):
            z=s.c[2]+(.5-(r+.5)/nz)*s.S*.4
            for q in range(nx):
                h=tree.ray_cast(Vector((s.c[0]+((q+.5)/nx-.5)*s.S,s.c[1]-5*wide,z)),ahead)[0]
                if h: D[r,q]=h.y
        s.D=np.where(np.isfinite(D),D,np.nanmax(D))
    def picture(s,m,wide,work):
        work=os.path.abspath(work)
        sc=bpy.context.scene; hidden=[o for o in bpy.data.objects if o!=m and not o.hide_render]; put=[]
        for o in hidden: o.hide_render=True
        for mt in {x.material for x in m.material_slots if x.material}:
            if not mt.use_nodes: continue
            nt=mt.node_tree; p=next((n for n in nt.nodes if n.type=="BSDF_PRINCIPLED"),None); out=next((n for n in nt.nodes if n.type=="OUTPUT_MATERIAL" and n.is_active_output),None)
            if not p or not out: continue
            em=nt.nodes.new("ShaderNodeEmission"); em.inputs[0].default_value=p.inputs["Base Color"].default_value; l=p.inputs["Base Color"].links; was=out.inputs[0].links[0].from_socket if out.inputs[0].links else p.outputs[0]
            if l: nt.links.new(l[0].from_socket,em.inputs[0])
            nt.links.new(em.outputs[0],out.inputs[0]); put.append((nt,em,was,out))
        for name in ("CYCLES",) if SURE else ("BLENDER_EEVEE","BLENDER_EEVEE_NEXT"):
            try: sc.render.engine=name; break
            except TypeError: pass
        if SURE: sc.cycles.device="CPU"; sc.cycles.samples=4; sc.cycles.use_denoising=False; sc.cycles.max_bounces=0
        sc.view_settings.view_transform="Standard"; sc.render.film_transparent=False
        cd=bpy.data.cameras.new("EyeView"); cd.type="ORTHO"; cd.ortho_scale=s.S; cd.clip_start=wide*.01; cd.clip_end=wide*40; cam=bpy.data.objects.new("EyeView",cd); cam.location=(s.c[0],s.c[1]-5*wide,s.c[2]); cam.rotation_euler=(math.pi/2,0,0); sc.collection.objects.link(cam); sc.camera=cam
        sc.render.resolution_x,sc.render.resolution_y,sc.render.resolution_percentage=PW,PH,100; sc.render.image_settings.file_format="PNG"; sc.render.filepath=work; bpy.ops.render.render(write_still=True)
        im=bpy.data.images.load(work); A=np.empty(PW*PH*4,np.float32); im.pixels.foreach_get(A); bpy.data.images.remove(im); os.remove(work)
        for nt,em,was,out in put: nt.links.new(was,out.inputs[0]); nt.nodes.remove(em)
        for o in hidden: o.hide_render=False
        bpy.data.objects.remove(cam,do_unlink=True); return A.reshape(PH,PW,4)[::-1,:,:3].copy()
    def w2p(s,P): return np.stack([((P[...,0]-s.c[0])/s.S+.5)*PW,(.5-(P[...,2]-s.c[2])/(s.S*.4))*PH],-1)
    def p2w(s,p): return np.stack([s.c[0]+(p[...,0]/PW-.5)*s.S,np.zeros(p.shape[:-1]),s.c[2]+(.5-p[...,1]/PH)*s.S*.4],-1)
    def dep(s,p,F=None): F=s.D if F is None else F; return samp(F,p[...,0]*F.shape[1]/PW,p[...,1]*F.shape[0]/PH)

def find(F,top,bottom,side):
    """From the two rough lines (points in the model's space) to the exact edges, the iris and the lashes, all in picture points."""
    o=1 if side=="L" else -1; T,B=(F.w2p(np.array(x,float)) for x in (top,bottom)); T,B=(x[np.argsort(o*x[:,0])] for x in (T,B)); A=F.A; R={}
    for i in (0,-1): T[i]=B[i]=(T[i]+B[i])/2          # the two lines always meet at the corners
    def calm(L):                                     # a hand-drawn line: keep its bow, drop the wobble
        e=even(L,NS+1); t=np.linspace(0,1,NS+1)[:,None]; c=e[0]*(1-t)+e[-1]*t; d=e-c; B_=np.hstack([t*(1-t)*t**k for k in range(4)]); return c+B_@np.linalg.lstsq(B_,d,rcond=None)[0]
    U,Lo=calm(T),calm(B); pw=np.linalg.norm(B[-1]-B[0]); s=np.linspace(0,1,NS+1)
    loop=np.concatenate([U,Lo[::-1]]); mid=loop.mean(0)
    x0,y0=np.maximum((loop.min(0)-.5*pw).astype(int),0); x1,y1=np.minimum((loop.max(0)+.5*pw).astype(int),[PW,PH]); C=A[y0:y1,x0:x1]; mx=C.max(2); white=(mx>.42)&((mx-C.min(2))/np.maximum(mx,.01)<.21)
    def wh(p): i=np.clip((p-[x0,y0]).astype(int),0,[x1-x0-1,y1-y0-1]); return white[i[...,1],i[...,0]]
    def snap(E,sg):                                  # sg: outwards
        t=np.gradient(gauss(E,6,0),axis=0); n=np.stack([t[:,1],-t[:,0]],1); n/=np.linalg.norm(n,axis=1)[:,None]; n*=np.sign((n[:,1]*sg).sum() or 1)
        ts=np.linspace(-.07,.07,71); q=E[:,None]+n[:,None]*ts[None,:,None]*pw; c=gauss(gauss(samp(A,q[...,0],q[...,1]),2,1),2,0); ch=c.max(2)-c.min(2)
        edge=(-np.gradient(lum(c),axis=1)+.7*np.gradient(ch,axis=1))*np.exp(-(ts/.035)**2)[None]; k_=edge[:,3:-3].argmax(1)+3; off=np.where(edge.max(1)>.012,ts[k_],np.nan)     # the sharpest edge near the user's line
        ok=np.isfinite(off)&(s>.04)&(s<.98); R.setdefault("hit",[]).append(round(float(ok.mean()),2))
        if ok.sum()<15: return E
        z=np.interp(s,s[ok],off[ok]); z=np.median(np.stack([np.pad(z,8,mode='edge')[j:j+NS+1] for j in range(17)]),0); ok&=np.abs(off-z)<.015
        for _ in range(5):                           # a lid edge is one smooth bow: anything off that bow is a lash or a highlight
            if ok.sum()<15: return E
            pf=np.polyval(np.polyfit(s[ok],off[ok],4),s); d_=np.abs(off-pf); ok=np.isfinite(off)&(s>.04)&(s<.98)&(d_<max(.005,2.5*np.median(d_[ok])))
        a=gauss(np.interp(s,np.r_[0,s[ok],1],np.r_[0,off[ok],0]),5,0)+.006; a=a*sm(s/.06)*sm((1-s)/.03); return E+n*a[:,None]*pw
    U2,L2=snap(U,-1),snap(Lo,1)
    end=(U2[-1]+L2[-1])/2
    # the outer corner sits where the white ends
    ray=L2[-12:].mean(0); U2=even(U2,NS+1,8); L2=even(L2,NS+1,8); U2[-1]=L2[-1]=end
    loop=np.concatenate([U2,L2[::-1]]); mid=loop.mean(0)
    # the iris: the round thing that is not white
    yy,xx=np.mgrid[y0:y1:2,x0:x1:2]; P=np.stack([xx.ravel()+.5,yy.ravel()+.5],1); P=P[inside(P,mid+(loop-mid)*.93)]; cc=samp(A,P[:,0],P[:,1]); dk=~wh(P)&(cc[:,0]<.64)
    if dk.sum()<50 or dk.mean()>.93: raise ValueError("the iris of the %s eye was not found between them"%("left" if side=="L" else "right"))
    c0=np.median(P[dk],0)
    pts=[]; poly=mid+(loop-mid)*.97
    for a in np.linspace(0,2*np.pi,181)[:-1]:
        q=c0+np.outer(np.arange(.06,.5,.002)*pw,[math.cos(a),math.sin(a)]); i=inside(q,poly); w_=wh(q)&i; run=np.convolve(w_,np.ones(8),"valid")>=8; k=np.where(run)[0]
        if len(k) and i[:k[0]+8].all(): pts.append(q[k[0]])
    if len(pts)<20: raise ValueError("the white round the iris of the %s eye was not found"%("left" if side=="L" else "right"))
    pts=np.array(pts); keep=np.ones(len(pts),bool)
    for _ in range(6):
        q=pts[keep]; sol=np.linalg.lstsq(np.c_[2*q,np.ones(len(q))],(q**2).sum(1),rcond=None)[0]; ic=sol[:2]; ir=math.sqrt(sol[2]+ic@ic); e=np.abs(np.linalg.norm(pts-ic,axis=1)-ir); keep=e<max(.012*pw,1.5*np.median(e))
    R.update(U=U2,Lo=L2,ic=ic,ir=ir,pw=pw,iris_pts=len(pts),iris_err=float(np.median(e)/pw),box=(x0,y0,x1,y1)); return R

def spread(seed,room):                               # everything of room that hangs together with the seed
    on=seed&room
    for _ in range(4000):
        g=on.copy(); g[1:]|=on[:-1]; g[:-1]|=on[1:]; g[:,1:]|=on[:,:-1]; g[:,:-1]|=on[:,1:]; g&=room
        if (g==on).all(): return on
        on=g
    return on
def shrink(M,n):
    for _ in range(n): q=M.copy(); q[1:]&=M[:-1]; q[:-1]&=M[1:]; q[:,1:]&=M[:,:-1]; q[:,:-1]&=M[:,1:]; M=q
    return M
def propose(A,inner,outer):
    """inner, outer: where the eye was roughly found, in picture points. The two lines from the whites of the eye, or None"""
    o=1 if outer[0]>inner[0] else -1; w=abs(outer[0]-inner[0]); mid=(np.array(inner)+outer)/2; st=4
    X0,X1=int(max(0,mid[0]-.85*w)),int(min(PW,mid[0]+.85*w)); Y0,Y1=int(max(0,mid[1]-.5*w)),int(min(PH,mid[1]+.5*w)); C=A[Y0:Y1:st,X0:X1:st]; mx,mn=C.max(2),C.min(2); sat=(mx-mn)/np.maximum(mx,.01); R=w/st
    yy,xx=np.mgrid[0:C.shape[0],0:C.shape[1]]; dx,dy=(xx-(mid[0]-X0)/st)/R,(yy-(mid[1]-Y0)/st)/R
    seed=shrink((mx>.42)&(sat<.21),2)&(abs(dx)<.62)&(abs(dy)<.3)
    if seed.sum()<.01*R*R: return None
    ws=np.median(sat[seed]); sk=np.median(sat[(abs(dx)<.8)&(dy>.3)]); lim=min(ws+.5*(sk-ws),.32); on=spread(seed,(mx>.27)&(sat<lim)&(abs(dx)<.75)&(abs(dy)<.4)); on=shrink(on,1)
    x=np.where(on.sum(0)>=2)[0]
    if len(x)<.3*R: return None
    u=(x-x[0])/(x[-1]-x[0]); u=u if o>0 else 1-u; top=np.array([np.where(on[:,k])[0][0] for k in x])-1.5; bot=np.array([np.where(on[:,k])[0][-1] for k in x])+1.5
    def bow(y,sg):                                   # an opening is round: only the edge points on its outer hull count (the iris cuts into the white)
        y=y*sg; h=[]
        for k in range(len(x)):
            while len(h)>1 and (y[h[-1]]-y[h[-2]])*(x[k]-x[h[-2]])>=(y[k]-y[h[-2]])*(x[h[-1]]-x[h[-2]]): h.pop()
            h.append(k)
        ok=(y-np.interp(x,x[h],y[h])<.012*R)&(u>.06)&(u<.96); return np.polyfit(u[ok],y[ok]*sg,3)
    pt,pb=bow(top,1),bow(bot,-1); L=x[-1]-x[0]; v=np.polyval
    def corner(a,b,lo,hi,ft=1,fb=1):                           # past a and b the two lids run straight on until they meet
        kt,kb=ft*(v(pt,b)-v(pt,a))/(b-a),fb*(v(pb,b)-v(pb,a))/(b-a); dk=kt-kb; m=b+(v(pb,b)-v(pt,b))/dk if abs(dk)>1e-6 else lo; m=m if (m-b)*(b-a)>0 else (lo if b<a else hi); m=float(np.clip(m,lo,hi)); return m,.5*(v(pt,b)+kt*(m-b)+v(pb,b)+kb*(m-b))
    ui,yi=corner(.22,.1,-.15,-.03,1.5,.2); uo,yo=corner(.80,.93,1.01,1.07); s=np.linspace(0,1,33); uu=ui+(uo-ui)*s; out=[]
    for p in (pt,pb):
        y=v(p,np.clip(uu,.1,.93)); y=np.where(uu<.1,yi+(v(p,.1)-yi)*(uu-ui)/(.1-ui),y); y=np.where(uu>.93,v(p,.93)+(yo-v(p,.93))*(uu-.93)/(uo-.93),y); xp=(x[0]+uu*L) if o>0 else (x[-1]-uu*L); out.append(np.stack([X0+xp*st,Y0+y*st],1))
    return out

def propose_on(m,eyes,work):
    """The lines the Blink step shows first: along the whites of the eyes (blinklib's own outline where there are none)"""
    F=Face.__new__(Face); F.c=np.mean([eyes[k][q] for k in "LR" for q in ("inner","outer")],0); wide=float(np.linalg.norm(np.array(eyes["L"]["outer"])-np.array(eyes["R"]["outer"]))); F.S=wide*1.5; A=F.picture(m,wide,work); out={}
    for s,e in eyes.items():
        got=propose(A,F.w2p(np.array(e["inner"],float)),F.w2p(np.array(e["outer"],float)))
        if got is None: out[s]=e; continue
        deep=(e["inner"][1]+e["outer"][1])/2; T,Lo=([[float(q[0]),float(deep),float(q[2])] for q in F.p2w(P)] for P in got); on=B.snap_eyes(m,{s:{"inner":Lo[0],"outer":Lo[-1],"upper":T,"lower":Lo}})[s]; out[s]=B.from_lines({s:{"top":on["upper"],"bottom":on["lower"]}})[s]
    return out

def mkimg(n,a):
    h,w=a.shape[:2]; im=bpy.data.images.new(n,w,h); px=np.ones((h,w,4),np.float32); px[...,:3]=np.clip(a,0,1); im.pixels.foreach_set(px[::-1].ravel()); im.pack(); return im
def material(n,im,rough,spec=.5):
    mt=bpy.data.materials.new(n); mt.use_nodes=True; nt=mt.node_tree; b=next(x for x in nt.nodes if x.type=="BSDF_PRINCIPLED"); b.inputs["Roughness"].default_value=rough; b.inputs["Specular IOR Level"].default_value=spec
    if isinstance(im,tuple): b.inputs["Base Color"].default_value=(*im,1)
    else: t=nt.nodes.new("ShaderNodeTexImage"); t.image=im; t.extension="EXTEND"; nt.links.new(t.outputs[0],b.inputs["Base Color"])
    return mt
def obj(n,V,faces,uv,mt,loops=False):
    me=bpy.data.meshes.new(n); me.from_pydata(np.asarray(V).tolist(),[],[list(map(int,f)) for f in faces]); 
    if uv is not None:
        u=me.uv_layers.new(name="UVMap"); li=np.empty(len(me.loops),np.int32); me.loops.foreach_get("vertex_index",li); u.data.foreach_set("uv",(uv if loops else uv[li]).astype(np.float32).ravel())
    me.materials.append(mt); me.shade_smooth(); o=bpy.data.objects.new(n,me); bpy.context.scene.collection.objects.link(o); return o
lin=lambda c:tuple(float(x) for x in np.where(c<.04045,c/12.92,((c+.055)/1.055)**2.4))

def build(F,E,side,reach,ink=None):
    """E: what find() gave. Adds Lid_, Eye_ and Lashes_ objects; returns the outline to cut out of the head."""
    A,pw,U,Lo=F.A,E["pw"],E["U"],E["Lo"]; s=np.linspace(0,1,NS+1); out={}
    loop=np.concatenate([U,Lo[-2:0:-1]]); N=len(loop); s01=np.r_[s,s[::-1][1:-1]]; isU=np.arange(N)<=NS
    w=pw/PW*F.S; cell=F.S/F.D.shape[1]; rad=max(2,int(round(.045*w/cell)))
    Dc=slide(slide(F.D,rad,np.maximum),rad,np.minimum); Dc=gauss(gauss(Dc,1.2,0),1.2,1); spike=Dc-F.D              # the skin without the lashes that stick out of it
    I0,O0=F.p2w(U[0]),F.p2w(U[-1]); I0[1],O0[1]=F.dep(U[0],Dc),F.dep(U[-1],Dc); w=np.linalg.norm(O0-I0)
    if abs(O0[1]-I0[1])>.5*w: O0[1]=I0[1]+.3*w
    w=np.linalg.norm(O0-I0); ax=(O0-I0)/w; up=np.array([0,0,1.])-ax[2]*ax; up/=np.linalg.norm(up); f=np.cross(ax,up); f=-f if f[1]>0 else f
    to=lambda X:np.stack([(X-I0)@ax,(X-I0)@up,(X-I0)@f],-1)/w; back=lambda Q:I0+(Q[...,:1]*ax+Q[...,1:2]*up+Q[...,2:]*f)*w
    G=gauss(loop,14,0,True); tn=np.roll(G,-1,0)-np.roll(G,1,0); nr=np.stack([tn[:,1],-tn[:,0]],1); nr/=np.linalg.norm(nr,axis=1)[:,None]; nr*=np.sign(((G-G.mean(0))*nr).sum(1))[:,None]; nr=gauss(nr,9,0,True); nr/=np.linalg.norm(nr,axis=1)[:,None]
    # lashes and liner round the eye: dark, or sticking out of the skin
    x0,y0,x1,y1=E["box"]; st=3; yy,xx=np.mgrid[y0:y1:st,x0:x1:st]; C=samp(A,xx+.5,yy+.5); sp=samp(spike,(xx+.5)*F.D.shape[1]/PW,(yy+.5)*F.D.shape[0]/PH)/w
    q=np.stack([xx.ravel()+.5,yy.ravel()+.5],1); eyeball=inside(q,loop).reshape(xx.shape)
    ring=samp(A,(loop+nr*pw*.16)[NS+10:-10,0],(loop+nr*pw*.16)[NS+10:-10,1]); skin=np.median(ring,0); sl=lum(skin)
    of_=np.linspace(.03,.14,12); ln_=F.dep(loop[12:NS-4,None]+nr[12:NS-4,None]*of_[None,:,None]*pw)/w; stick=float(np.median(np.abs(ln_-gauss(ln_,5,0)),axis=0).max()); lashes=stick>.0035
    # how far the lid may reach: below the eyebrow; by the outer corner over the tips of the lashes
    rs=np.interp(s01,reach[0],reach[2]); wid=np.where(isU,np.clip(rs+.01,.13,.20)*(1 if not lashes else 1.0),.16+.05*np.sin(np.pi*s01))
    if lashes:
        wing=np.interp(nr[:,1]*-1,[-.25,-.05],[0,1])*sm((s01-.80)/.15); low=~isU; wid=np.where(low,.032+.07*np.exp(-(s01/.06)**2),wid); wid=np.where(s01>.75,wid*(1-wing)+.41*wing,wid)
        wid=np.where(low&(wing<.02),np.minimum(wid,.11),wid)
    wid=gauss(wid,5,0,True)*pw
    # hair in front of the skin stops it
    tt=np.linspace(0,1,60); full=wid.copy(); col_=F.dep(loop[:,None]+nr[:,None]*wid[:,None,None]*tt[None,:,None],Dc if lashes else None); jump=(col_[:,:-3]-col_[:,3:])/w; jj=jump>.05; jj[:,:int(6)]=False
    jj[:,:24]&=lashes; stop=np.where(jj.any(1),tt[np.argmax(jj,1)]-.06,1); stop=np.where(stop<1,np.clip(stop,.2,1),1); stop=-slide(-stop[:,None]*1.,3,np.maximum)[:,0] if (stop<1).any() else stop; out["hair"]=int((stop<1).sum()); wid=gauss(wid*stop,3,0,True)
    r=np.linspace(0,1,NR+1)**1.25; P=loop[:,None]+nr[:,None]*wid[:,None,None]*r[None,:,None]
    d2=np.where(isU[:,None]|(wid[:,None]>.12*pw),F.dep(P,Dc),F.dep(P)) if lashes else F.dep(P); ab=r[None]*wid[:,None]/pw; need_=np.where(isU,.022,.014)
    for i in range(N):
        k0=min(int(np.searchsorted(ab[i],need_[i])),NR-8); sl_=(d2[i,k0]-d2[i,k0+6])/(r[k0+6]-r[k0]); d2[i,:k0]=d2[i,k0]+np.clip(sl_*(r[k0]-r[:k0])*.5,-.01*w,.01*w)
    d2=gauss(d2,1.2,0,True); d3=gauss(d2,4,0,True); m_=sm((.05-ab)/.03); d2=d2*(1-m_)+d3*m_
    if lashes: e_=np.where(isU,1.,0)[:,None]*sm((.9-r[None])/.2); d2=d2*(1-e_)+gauss(d2,7,0,True)*e_
    W=F.p2w(P); W[...,1]=d2; Qo=to(W)
    # the ball, through the painted eye's own surface
    mid=loop.mean(0); gy,gx=np.mgrid[0:F.D.shape[0],0:F.D.shape[1]]; gp=np.stack([(gx.ravel()+.5)*PW/F.D.shape[1],(gy.ravel()+.5)*PH/F.D.shape[0]],1); gp=gp[inside(gp,mid+(loop-mid)*.82)]; X=F.p2w(gp); X[:,1]=F.dep(gp); q=to(X); q=q[(q[:,0]>.17)&(q[:,0]<.87)]
    best=None
    for R in np.arange(.46,.96,.02):
        c=np.array([.5,q[:,1].mean(),np.percentile(q[:,2],98)-R]); ok=np.ones(len(q),bool)
        for it in range(50):
            v=q[ok]-c; l=np.linalg.norm(v,axis=1); c=c+np.linalg.lstsq(np.vstack([-v/l[:,None],[[0,3,0]]]),np.r_[R-l,(q[:,1].mean()-c[1])*3],rcond=None)[0]
            if it in (15,30): e=np.abs(np.linalg.norm(q-c,axis=1)-R); ok=e<max(.01,2.5*np.median(e))
        er=np.median(np.abs(np.linalg.norm(q[ok]-c,axis=1)-R))
        if best is None or er<best[0]-2e-4: best=(er,R,c)
    er,R,c=best; R-=.012; ball=lambda a,b:c[2]+np.sqrt(np.clip(R*R-(a-c[0])**2-(b-c[1])**2,0,None)); th=.022
    near=np.exp(-(ab/.035)**2); need=ball(Qo[...,0],Qo[...,1])+th; Qo[...,2]+=near*np.maximum(gauss(np.maximum(need-Qo[...,2],0),2,0,True),0)
    # the skin under the lashes
    L_=lum(C); dark=(L_<.66*sl); mask=(dark|(sp>.006))&~eyeball; k=max(1,int(.012*pw/st)); 
    brown=slide((L_<.66*sl)*1.,1,np.minimum)
    Pn=np.stack([(P[...,0]-x0)/st,(P[...,1]-y0)/st],-1); 
    def columns(Z,n=256):
        t=np.linspace(0,1,n); p=loop[:NS+1,None]+nr[:NS+1,None]*wid[:NS+1,None,None]*t[None,:,None]; return t,samp(Z,(p[...,0]-x0)/st,(p[...,1]-y0)/st)
    t,dkc=columns(dark*1.); t,spc=columns((sp>.006)*1.); wr=(wid[:NS+1]/pw)[:,None]
    dkc=dkc>.5; base_=np.zeros(NS+1); fold=np.zeros(NS+1); tip=np.zeros(NS+1)
    for i in range(NS+1):
        a=dkc[i]; st0=np.argmax(a[:40]) if a[:40].any() else 0; e=st0
        while e<250 and a[e:e+6].any(): e+=1
        base_[i]=t[e]; z=np.where(a&(t*wr[i]<(.17 if not lashes else .4)))[0]; fold[i]=t[z[-1]] if len(z) and t[z[-1]]<.9 else base_[i]
        z=np.where((a|(spc[i]>.5)))[0]; tip[i]=(t[z[z<250][-1]] if len(z[z<250]) else 0)*wr[i,0]
    med=lambda v,n=9:np.median(np.stack([np.pad(v,n,mode="edge")[j:j+len(v)] for j in range(2*n+1)]),0)
    base_=gauss(med(base_),4,0); fold=np.maximum(gauss(med(fold),4,0)+.02,base_+.01); tip=gauss(med(tip),6,0)
    if lashes:
        line=np.clip(base_*wr[:,0],.006,.05); lt=ct=np.clip(line/wr[:,0]+.02,.03,.5); q_=np.ones(NS+1)
        near_=slide(mask*1.,k,np.maximum)>0; dist=np.ones(xx.shape,bool); ok=~near_&~eyeball&(np.abs(L_-sl)<.35*sl)&(C[...,0]-C[...,2]>.08); clean=fill(C,ok); clean=gauss(gauss(clean,3,0),3,1); soft_=gauss(gauss(near_*1.,2.5,0),2.5,1)[...,None]
        Cc=C*(1-soft_)+clean*soft_; Cc=np.where(eyeball[...,None],clean,Cc); take=lambda p:samp(Cc,(p[...,0]-x0)/st,(p[...,1]-y0)/st)
    else:
        lt,ct=base_,fold; q_=1-.85*sm((ct-lt)/.05)*sm((1-s)/.14); take=lambda p:samp(A,p[...,0],p[...,1])
    # closing
    low=Qo[np.r_[0,np.arange(N-1,NS,-1),NS],0]; s2=s-.06*np.sin(np.pi*s); tgt=np.stack([np.interp(s2,s,low[:,k_]) for k_ in range(3)],1); op=Qo[:NS+1,0]; gap=np.linalg.norm(op[:,:2]-tgt[:,:2],axis=1); tgt[:,1]-=.016*sm(gap/.06); mv=tgt-op; mv[:,2]=0; mv[[0,-1]]=0
    lt_,ct_,qq=lt[:,None],ct[:,None],q_[:,None]; c2=lt_+(ct_-lt_)*qq; R0=r[None]
    rc=np.where(R0<lt_,R0,np.where(R0<ct_,lt_+(R0-lt_)*qq,c2+(R0-ct_)*(1-c2)/(1-ct_))); rc=gauss(rc,.8,1); rc[:,0]=0; rc[:,-1]=1
    prof=gauss(np.interp(np.clip((R0-ct_)/(1-ct_),0,1),PT,PV),1.,1); prof[:,-3:]=0; prof[:,-5:-3]*=.5
    Qc=Qo.copy()
    for n_ in range(NS+1):
        for k_ in range(3): Qc[n_,:,k_]=np.interp(rc[n_],r,Qo[n_,:,k_])
    Qc[:NS+1]+=mv[:,None]*prof[...,None]
    def softmax(a,b,k=.02): h=np.clip(.5+.5*(a-b)/k,0,1); return b+(a-b)*h+k*h*(1-h)*.5
    onb=ball(Qc[:NS+1,:,0],Qc[:NS+1,:,1])+th+.018*prof; moved=sm(np.linalg.norm(mv,axis=1)/.05)[:,None]*sm(prof/.12); Qc[:NS+1,:,2]=Qc[:NS+1,:,2]*(1-moved)+softmax(onb,Qo[:NS+1,:,2])*moved; Qc[:NS+1,:,2]=gauss(Qc[:NS+1,:,2],1.2,1); Qc[:NS+1,-3:]=Qo[:NS+1,-3:]
    worst=min((lambda Z:(Z[...,2]-ball(Z[...,0],Z[...,1])).min())(Qo[:NS+1]*(1-v)+Qc[:NS+1]*v) for v in (0,.25,.5,.75,1))
    # inside of the lids
    ds=.014+.105*np.exp(-(s01/.08)**2)+.03*np.exp(-((1-s01)/.05)**2); xd=F.p2w(loop+nr*pw*.01)-F.p2w(loop); o2=np.stack([xd@ax,xd@up],1); o2/=np.linalg.norm(o2,axis=1)[:,None]; Io,Ic=[],[]
    for t_ in (.15,.35,.6,.8,1.,1.25):
        for Q_,O_ in ((Qo,Io),(Qc,Ic)):
            e=Q_[:,0].copy(); e[:,:2]-=o2*(ds*t_)[:,None]; b_=ball(e[:,0],e[:,1])-.012; u=min(t_,1.); e[:,2]=Q_[:,0,2]*(1-u**1.6)+b_*u**1.6-(0 if t_<=1 else .04); O_.append(e)
    Ao,Ac=np.concatenate([np.stack(Io,1)[:,::-1],Qo],1),np.concatenate([np.stack(Ic,1)[:,::-1],Qc],1); K=Ao.shape[1]; Wo,Wc=back(Ao),back(Ac); Wo[:,-10:,1]-=w*.0006; Wc[:,-10:,1]-=w*.0006
    # paint
    TU,TV=2048,512; tr=np.interp(np.linspace(0,1,TV),np.linspace(0,1,NR+1),r); ti=np.linspace(0,N,TU,endpoint=False); i0=ti.astype(int)%N; a=(ti-ti.astype(int))[:,None]; i1=(i0+1)%N
    lp,ln,lw=(z[i0]*(1-a)+z[i1]*a for z in (loop,nr,wid[:,None])); col=take(lp[:,None]+ln[:,None]*lw[:,None]*tr[None,:,None]); soft=gauss(gauss(col,30 if lashes else 10,0,True),14 if lashes else 9,1); sh=s01[i0]
    li=np.where(isU[i0],np.interp(sh,s,ct),9)[:,None]; mix=(sm((tr[None]-li-.03)/.08)*sm((.97-tr[None])/.1))[...,None]; col=col*(1-mix)+soft*mix
    dk_=A[y0:y1:st,x0:x1:st][:C.shape[0],:C.shape[1]][dark&~eyeball&(L_<.45*sl)]; ink0=np.percentile(dk_,30,axis=0) if len(dk_)>50 else skin*.3
    out['ink']=ink=ink0 if ink is None else ink
    if lashes:
        lw_=np.where(isU[i0],np.interp(sh,s,line),0)*sm(sh/.12); aa=tr[None]*lw/pw; m1=(1-sm((aa/np.maximum(lw_,1e-4)[:,None]-.55)/.6))*(lw_>.002)[:,None]; col=col*(1-m1[...,None])+ink*m1[...,None]
    inn=lp[:,0] if False else None; ix=[E["U"][int(.07*NS)]*.5+E["Lo"][int(.07*NS)]*.5]; cp=np.median(A[int(ix[0][1])-6:int(ix[0][1])+7,int(ix[0][0])-10:int(ix[0][0])+11].reshape(-1,3),0); cp=np.clip(cp,skin*[.6,.45,.45],[.85,.55,.48]); wt=take((loop+nr*pw*.02)[i0]); cor=np.exp(-(sh/.10)**2)[:,None]
    body=gauss(np.where(isU[i0][:,None],col[:,2]*.8,wt*np.array([1.03,.97,.95])),14,0,True); b2=body*(1-cor)+cp*cor; g_=sm((np.linspace(0,1,64)-.75)/.25)[None,:,None]; col=np.concatenate([b2[:,None]*(1-g_)+col[:,:1]*g_,col],1); TV2=TV+64
    vv=np.r_[np.linspace(.01,.95,K-NR-1)*64/TV2,(64+np.linspace(0,1,NR+1)*TV)/TV2]; ii,kk=np.meshgrid(np.arange(N),np.arange(K-1),indexing="ij"); ii,kk=ii.ravel(),kk.ravel(); id_=lambda i,k:(i%N)*K+k
    Fc=np.stack([id_(ii,kk),id_(ii+1,kk),id_(ii+1,kk+1),id_(ii,kk+1)],1); UV=np.stack([np.stack([ii/N,1-vv[kk]],1),np.stack([(ii+1)/N,1-vv[kk]],1),np.stack([(ii+1)/N,1-vv[kk+1]],1),np.stack([ii/N,1-vv[kk+1]],1)],1)
    V=Wo.reshape(-1,3); qn=V[Fc[(NS//2)*(K-1)+K-12]]
    if np.cross(qn[1]-qn[0],qn[2]-qn[0])[1]>0: Fc,UV=Fc[:,::-1],UV[:,::-1]
    lid=obj("Lid_"+side,V,Fc,UV.reshape(-1,2),material("Lid_"+side,mkimg("lid_"+side,np.swapaxes(col,0,1)),.5),True); lid.shape_key_add(name="Basis"); kb=lid.shape_key_add(name="EyeBlink_"+side); kb.data.foreach_set("co",Wc.reshape(-1,3).astype(np.float32).ravel()); kb.value=0
    # eyeball in the character's own colours
    ic,ir=E["ic"],E["ir"]; cw=back(c[None])[0]; iw=F.p2w(ic); RW=R*w; dx,dz=iw[0]-cw[0],iw[2]-cw[2]; axis=np.array([dx,-math.sqrt(RW**2-dx*dx-dz*dz),dz])/RW
    yy2,xx2=np.mgrid[max(0,int(ic[1]-1.5*ir)):int(ic[1]+1.5*ir),int(ic[0]-2.6*ir):int(ic[0]+2.6*ir)]; pp=np.stack([xx2.ravel()+.5,yy2.ravel()+.5],1); ins=inside(pp,mid+(loop-mid)*np.array([.93,.88])); cc=A[yy2,xx2].reshape(-1,3)[ins]; rd=np.linalg.norm(pp[ins]-ic,axis=1)/ir
    ed=np.linspace(0,1.1,90); pc=np.array([np.median(cc[(rd>=e-.014)&(rd<e+.014)],0) for e in ed]); iswh=(cc.min(1)>.58)&(cc.max(1)-cc.min(1)<.17)&(rd>1.2); wh_=np.percentile(cc[iswh],72,axis=0) if iswh.sum()>20 else np.array([.86,.85,.84]); pc[ed>1.05]=wh_
    TS=1024; yy3,xx3=np.mgrid[0:TS,0:TS]; ang=np.hypot(xx3+.5-TS/2,yy3+.5-TS/2)/(TS/2)*math.pi/2; ph=np.arctan2(TS/2-yy3-.5,xx3+.5-TS/2); rr_=np.sin(np.clip(ang,0,math.pi/2))*RW/(ir/PW*F.S)
    e_=np.stack([np.interp(rr_,ed,pc[:,k_]) for k_ in range(3)],-1); fr=sm((rr_-1.04)/.1)[...,None]; e_=e_*(1-fr)+wh_*(1-.10*sm((rr_-1.4)/1.2)[...,None]*np.array([.4,1,1]))*fr
    st_=gauss(np.random.default_rng(3).normal(size=720),1.2,0,True); st_=np.interp((ph+math.pi)/(2*math.pi)*720,np.arange(720),st_)*sm((rr_-.45)/.1)*sm((.88-rr_)/.1); e_=e_*(1+.16*st_[...,None])
    e1=np.cross(axis,[0,0,1.]); e1/=np.linalg.norm(e1); e2=np.cross(e1,axis); e2=e2 if e2[2]>0 else -e2; e1=e1 if e1[0]>0 else -e1
    # where his or her own painted iris can be seen, it is used as it is
    dirs=axis*np.cos(ang)[...,None]+(e1*np.cos(ph)[...,None]+e2*np.sin(ph)[...,None])*np.sin(ang)[...,None]; sp_=F.w2p(cw+dirs*RW); see=np.zeros(rr_.shape); z=rr_<1.05
    for shr in (.80,.84,.88,.92): see[z]+=inside(sp_[z],mid+(loop-mid)*np.array([shr+.04,shr]))*.25
    own=samp(A,sp_[...,0],sp_[...,1]); see=(gauss(gauss(see,3,0),3,1)*sm((.97-rr_)/.05))[...,None]; e_=e_*(1-see)+own*see
    nA,nB=96,72; t2=np.linspace(0,math.pi*.62,nA+1); p2=np.linspace(0,2*math.pi,nB,endpoint=False); V=np.concatenate([[axis*RW]]+[(axis*math.cos(a_)+(np.outer(np.cos(p2),e1)+np.outer(np.sin(p2),e2))*math.sin(a_))*RW for a_ in t2[1:]]); uv=np.concatenate([[[.5,.5]]]+[np.stack([.5+np.cos(p2)*min(a_/math.pi,.5),.5+np.sin(p2)*min(a_/math.pi,.5)],1) for a_ in t2[1:]])
    fc=[(0,1+b,1+(b+1)%nB) for b in range(nB)]+[(1+(a_-1)*nB+b,1+a_*nB+b,1+a_*nB+(b+1)%nB,1+(a_-1)*nB+(b+1)%nB) for a_ in range(1,nA) for b in range(nB)]; nn=np.cross(V[fc[0][1]]-V[0],V[fc[0][2]]-V[0])
    if nn@axis<0: fc=[x[::-1] for x in fc]
    eo=obj("Eye_"+side,V,fc,uv,material("Eye_"+side,mkimg("eye_"+side,e_),.12)); eo.location=cw
    # new lashes, as long and as dark as the old ones
    if lashes:
        rng=np.random.default_rng(7); Vo,Vc,Fa=[],[],[]; on=np.where(tip>.035)[0]; s_a=s[on[0]] if len(on) else .2; n=110; seg=7; ss_=np.sort(s_a+(1-s_a)*(np.linspace(0,1,n)**.9))
        for j,sj in enumerate(ss_):
            L0=np.interp(sj,s,tip); L0=np.clip(L0,.03,.26)*rng.uniform(.8,1.3)*(1.0 if j%3 else .7); lean=np.interp(sj,[0,.3,.6,.85,1],[-.25,.05,.45,.95,1.35])+rng.normal(0,.10); po=np.array([np.interp(sj,s,Qo[:NS+1,0,k_]) for k_ in range(3)]); pc_=np.array([np.interp(sj,s,Qc[:NS+1,0,k_]) for k_ in range(3)]); po[1]+=.004; pc_[1]+=.003; b0=len(Vo)*1
            u_=np.linspace(0,1,seg+1); hgt=L0*math.cos(lean); sid=L0*math.sin(lean); fw=L0*.75
            # open: out of the lid, then curling up. closed: the same hair turned down and forwards
            oy,of=hgt*(u_**1.55),fw*(1-(1-u_)**1.8)*.85; an=-math.radians(82); cy=oy*math.cos(an)+of*math.sin(an)*.55; cf=-oy*math.sin(an)+of*math.cos(an)+of*.35; sx=sid*(u_**1.15)
            for lst,p0,y_,f_ in ((Vo,po,oy,of),(Vc,pc_,cy,cf)):
                P3=p0+np.stack([sx,y_,f_+.004],1); tg=np.gradient(P3,axis=0); tg/=np.linalg.norm(tg,axis=1)[:,None]; n1=np.cross(tg,[0,.3,1.]); n1/=np.linalg.norm(n1,axis=1)[:,None]; n2=np.cross(tg,n1); rw=(.0072*(1-u_**1.6)+.0006)*(1 if L0>.06 else .8)
                for k_ in range(seg+1):
                    for c_ in range(5): aa=2*math.pi*c_/5; lst.append(P3[k_]+(n1[k_]*math.cos(aa)+n2[k_]*math.sin(aa))*rw[k_])
            for k_ in range(seg):
                for c_ in range(5): Fa.append((b0+k_*5+c_,b0+k_*5+(c_+1)%5,b0+(k_+1)*5+(c_+1)%5,b0+(k_+1)*5+c_))
        la=obj("Lashes_"+side,back(np.array(Vo)),Fa,None,material("Lashes_"+side,lin(ink*.75),.55,.3)); bm=bmesh.new(); bm.from_mesh(la.data); bmesh.ops.recalc_face_normals(bm,faces=bm.faces); bm.to_mesh(la.data); bm.free(); la.shape_key_add(name="Basis"); kb=la.shape_key_add(name="EyeBlink_"+side); kb.data.foreach_set("co",back(np.array(Vc)).astype(np.float32).ravel()); kb.value=0
    out.update(cut=loop+nr*wid[:,None]*.9,wide=loop+nr*(np.where(stop<1,np.minimum(full,wid+.05*pw),full+.04*pw)[:,None]),I0=I0,f=f,w=w,Dc=Dc,lashes=bool(lashes),isU=isU,loop=loop)
    print(f"EYE {side} lashes {lashes} ({stick:.2f}) ball R {R:.3f} off {er:.4f} gap {gap.max():.3f} lid to ball {worst:.3f} iris r {ir/pw:.3f} err {E['iris_err']:.4f} from {E['iris_pts']} edges found {E['hit']} hair columns {out['hair']} | lash line {np.round(base_[::32],2)} fold {np.round(fold[::32],2)} lash length {np.round(tip[::32],3)}"); return out

def old_eyes(m,F,outs):
    """Which points of the head belong to the painted eyes and the old lashes"""
    n=len(m.data.vertices); V=np.empty(n*3,np.float32); m.data.vertices.foreach_get("co",V); V=V.reshape(-1,3).astype(float); M=np.array(m.matrix_world); V=V@M[:3,:3].T+M[:3,3]; kill=np.zeros(n,bool); pv=F.w2p(V)
    for o in outs:
        big=o["wide"]; i=np.where(np.all((pv>big.min(0))&(pv<big.max(0)),1)&(np.abs((V-o["I0"])@o["f"])<.6*o["w"]))[0]; a=inside(pv[i],o["cut"]); kill[i[a]]=True
        if o["lashes"]:                              # tips of the old lashes that reach over the cut
            j=i[~a]; j=j[inside(pv[j],big)]; st=(F.dep(pv[j],o["Dc"])-V[j,1])/o["w"]; lo_=o['loop'][~o['isU']]; lo_=lo_[np.argsort(lo_[:,0])]; px_=o['w']/F.S*PW; out_=(pv[j][:,0]<o['loop'][:,0].min())|(pv[j][:,0]>o['loop'][:,0].max()); upper=pv[j][:,1]<np.interp(pv[j][:,0],lo_[:,0],lo_[:,1])+np.where(out_,.05,-.01)*px_; kill[j[(st>.010)&(st<.13)&upper]]=True
    return kill

def take_out(m,kill):
    """Removes the faces between the given points (the faces, not the points: the skin round them stays closed)"""
    bm=bmesh.new(); bm.from_mesh(m.data); bm.verts.ensure_lookup_table(); gone={f for i in np.where(kill)[0] for f in bm.verts[i].link_faces if all(kill[v.index] for v in f.verts)}; bmesh.ops.delete(bm,geom=list(gone),context="FACES"); bm.to_mesh(m.data); bm.free(); return len(gone)

PARTS=tuple(n+s for n in ("Lid_","Lashes_","Eye_") for s in "LR")
def parts(): return [bpy.data.objects[n] for n in PARTS if n in bpy.data.objects]

def make(m,eyes,work):
    """eyes: what blinklib.from_lines gave. work: a picture file that may be written and is removed again.
    Returns where the removed points were (for save)."""
    E=B.snap_eyes(m,eyes); L.step("Looking closely at the eyes")
    low=min(p[2] for e in E.values() for p in e["lower"]); wide=max(np.linalg.norm(np.array(e["inner"])-np.array(e["outer"])) for e in E.values()); pic=B.face_picture(m,low-2.5*wide,400); reach={s:B.skin_reach(B.Eye(E[s]),pic) for s in E}; F=Face(m,E,work); outs=[]
    try: found={s:find(F,eyes[s]["top"],eyes[s]["bottom"],s) for s in "LR"}
    except ValueError:                               # a graphics card that is busy or full can give a wrong picture: once more, by the processor
        global SURE
        SURE=True; F=Face(m,E,work); SURE=False; found={s:find(F,eyes[s]["top"],eyes[s]["bottom"],s) for s in "LR"}
    for s in "LR": L.step("Making the %s eye, its lid and lashes"%("left" if s=="L" else "right")); outs.append(build(F,found[s],s,reach[s],outs[0]["ink"] if outs else None))
    L.step("Putting the new eyes in"); kill=old_eyes(m,F,outs); V,_=B._world(m); gone=V[kill]
    if take_out(m,kill)<50: raise ValueError("they are not on the eyes")
    return gone

def save(path,gone):
    bpy.data.libraries.write(path+".blend",set(parts()),compress=True); np.savez_compressed(path+".npz",gone=gone)

def put_back(m,path):
    """The parts save() kept go into this copy of the character"""
    with bpy.data.libraries.load(path+".blend") as (have,want): want.objects=[n for n in have.objects if n in PARTS]
    for o in want.objects: bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update()              # (else the parts still say they stand at the floor)
    gone=np.load(path+".npz")["gone"]; V,_=B._world(m); size=np.ptp(gone,axis=0).max(); near=np.where(((V>gone.min(0)-size*1e-3)&(V<gone.max(0)+size*1e-3)).all(1))[0]; tree=KDTree(len(gone))
    for i,p in enumerate(gone.tolist()): tree.insert(p,i)
    tree.balance(); kill=np.zeros(len(V),bool)
    for i in near: kill[i]=tree.find(V[i])[2]<size*1e-5
    if kill.sum()<.5*len(gone): L.fail("The character changed after its blink was made. Open the Blink step and make the blink again.")
    take_out(m,kill)

def to_skeleton(m,arm):
    """The parts follow the head, the eyeballs get a bone each (eye_l, eye_r), and all of it becomes one mesh with the body"""
    bpy.context.view_layer.update(); names={g.index:g.name for g in m.vertex_groups}; V,_=B._world(m); all_=parts(); mid={s:np.array(bpy.data.objects["Eye_"+s].matrix_world.translation) for s in "LR"}
    if "head" not in arm.data.bones: L.fail("The skeleton has no head bone.")
    near=np.argsort(np.linalg.norm(V-(mid["L"]+mid["R"])/2,axis=1))[:400]; share={}
    for i in near:
        for g in m.data.vertices[int(i)].groups: share[names[g.group]]=share.get(names[g.group],0)+g.weight
    total=sum(share.values()) or 1; share={k:v/total for k,v in share.items() if v/total>.01} or {"head":1.}
    bpy.ops.object.select_all(action="DESELECT"); arm.hide_set(False); bpy.context.view_layer.objects.active=arm; bpy.ops.object.mode_set(mode="EDIT"); eb=arm.data.edit_bones; into=arm.matrix_world.inverted()
    for s in "LR":
        b=eb.new("eye_"+s.lower()); b.head=into@Vector(mid[s]); b.tail=b.head+(eb["head"].tail-eb["head"].head); b.roll=eb["head"].roll; b.parent=eb["head"]
    bpy.ops.object.mode_set(mode="OBJECT")
    for o in all_:
        for k,v in ({"eye_"+o.name[-1].lower():1.} if o.name.startswith("Eye_") else share).items(): o.vertex_groups.new(name=k).add(range(len(o.data.vertices)),v,"REPLACE")
        o.select_set(True)
    m.hide_set(False); m.select_set(True); bpy.context.view_layer.objects.active=m; bpy.ops.object.join()
