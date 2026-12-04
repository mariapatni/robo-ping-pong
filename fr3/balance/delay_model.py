"""How much room does each beat and arm delay leave? A rough point ball on a tilting plane, not MuJoCo.

    .venv/bin/python -m fr3.balance.delay_model

A hand-written predictor that is told the arm's delay to within 30 ms, with its gain chosen per case. Use
it to compare designs, not to promise a score: 300 tries a cell, so differences under 4 points are noise.
"""
import sys, json, numpy as np, multiprocessing as mp
DT,G,R=.01,.6*9.81,.0785
def dlqr(A,B,Q,r):
    P=Q.copy()
    for _ in range(3000):
        K=np.linalg.solve(r+B.T@P@B,B.T@P@A); P=Q+A.T@P@(A-B@K)
    return K
def run(a):
    D,B,plan,rr,push,vmax,miss,seed,N,LK,LIM=a
    g=np.random.default_rng(seed); n=int(round(B/DT)); T=int(20/DT); sub=.02 if plan else B; ns=int(round(sub/DT))
    A=np.array([[1,sub],[0,1]]); Bm=np.array([[G*sub*sub/2],[G*sub]])
    K=dlqr(A,Bm,np.diag([1/R**2,.02/.15**2])*sub,np.array([[rr*sub/LIM**2]]))[0]
    # Kalman over one beat: p, v, accel bias
    h=LK or B; nl=int(round(h/DT)); F=np.array([[1,h,h*h/2],[0,1,h],[0,0,1]]); Qk=np.diag([1e-8,push**2/4*h+(.03*h)**2*(B/h)*0+(.03*h)**2,1e-7*h])
    H=np.array([[1.,0,0]]); Pk=np.diag([1.5e-3**2,.05**2,(G*np.radians(1.0))**2]); Ls=[]
    for _ in range(T//nl+3):  # the gain changes while it learns: quick at first
        Pp=F@Pk@F.T+Qk; L=Pp@H.T/(H@Pp@H.T+1.5e-3**2); Pk=(np.eye(3)-L@H)@Pp; Ls.append(L[:,0])
    ang=g.uniform(0,2*np.pi,N); off=np.radians(1.5)*np.sqrt(g.random(N)); lev=G*np.sin(off)[None]*np.stack([np.cos(ang),np.sin(ang)])
    rad=.03*np.sqrt(g.random(N)); ph=g.uniform(0,2*np.pi,N)
    p=rad*np.stack([np.cos(ph),np.sin(ph)]); v=g.normal(0,.04,(2,N)); camoff=g.uniform(-.005,.005,(2,N))
    cam=3; dly=int(round(D/DT)); dtrue=np.clip(dly+np.round(miss/DT*g.choice([-1,1],N)).astype(int),0,None)
    M=T+n*3+dly+60; U=np.zeros((M,2,N)); tilt=np.zeros((2,N)); tn=np.zeros((2,N)); TN=np.zeros((M,2,N))
    P=np.zeros((T+1,2,N)); alive=np.ones(N,bool); x=np.zeros((3,2,N)); life=np.full(N,20.)
    idx=np.arange(N); nextpush=g.exponential(4,N) if push else np.full(N,1e9)
    tn_t=0  # nominal tilt known up to here
    for t in range(T):
        P[t]=p
        if t%n==0:
            tc=max(0,t-cam)
            if t==0: x[0]=P[0]+camoff+g.normal(0,1e-3,(2,N)); last=0; li=0
            else:
                while True:
                    nxt=last+1
                    while (nxt+cam)%nl: nxt+=1
                    if nxt>tc: break
                    for s_ in range(last,nxt):
                        ac=G*TN[s_]+x[2]; x[0]+=DT*x[1]; x[1]+=DT*ac
                    last=nxt; z=P[last]+camoff+g.normal(0,1e-3,(2,N))
                    x=x+Ls[li][:,None,None]*(z-x[0])[None]; li+=1
                y0=x.copy()
                for s_ in range(last,tc):
                    ac=G*TN[s_]+y0[2]; y0[0]+=DT*y0[1]; y0[1]+=DT*ac
            te=t+n+dly
            U[t+n:t+2*n+60]=U[t+n-1] if t+n>0 else 0
            for s in range(tn_t,te):   # commands are known up to here
                u=U[s-dly] if s>=dly else 0*tn
                tn=tn+np.clip(u-tn,-vmax*DT,vmax*DT); TN[s]=tn
            tn_t=te
            y=(x if t==0 else y0)[:2].copy()
            for s in range(tc,te):
                y[0]+=DT*y[1]; y[1]+=DT*(G*TN[s]+x[2])
            m=n//ns if plan else 1
            for j in range(m):
                u=np.clip(-(K[0]*y[0]+K[1]*y[1])-x[2]/G,-LIM,LIM)
                a0=t+n+j*ns; U[a0:t+2*n+60]=u
                for _ in range(ns):
                    y[0]+=DT*y[1]; y[1]+=DT*(G*u+x[2])
        k=t-dtrue; u=np.where(k>=0,U[np.clip(k,0,M-1),:,idx].T,0)
        tilt=tilt+np.clip(u-tilt,-vmax*DT,vmax*DT)
        hit=(t*DT>nextpush); 
        if hit.any():
            v[:,hit]+=g.normal(0,push,(2,hit.sum())); nextpush[hit]=t*DT+g.exponential(4,hit.sum())
        p=p+DT*v; v=v+DT*(G*tilt+lev)
        out=alive&(np.hypot(*p)>R); life[out]=t*DT; alive&=~out
        p[:,~alive]=0; v[:,~alive]=0
    return float(alive.mean())
if __name__=="__main__":
    RR=(.03,.1,.3,1,3); jobs=[];keys=[]
    cases=[("today: 1 look, 1 tilt, 6 deg, 40/s",0,0,6,40),("+ plan",1,0,6,40),("+ looks every 20 ms",0,.02,6,40),("+ looks + plan",1,.02,6,40),
           ("looks, 6 deg, 80/s",0,.02,6,80),("looks, 6 deg, 20/s",0,.02,6,20)]
    for nme,plan,LK,lim,vm in cases:
        for push in (.06,.03,0):
            for D in (.06,.10,.16,.20,.28):
                for B in (.05,.10,.20):
                    for rr in RR: keys.append((nme,push,D,B)); jobs.append((D,B,plan,rr,push,np.radians(vm),.03,1,300,LK,np.radians(lim)))
    with mp.Pool(7) as pool: res=pool.map(run,jobs,chunksize=2)
    best={}
    for kk,r in zip(keys,res): best[kk]=max(best.get(kk,0),r)
    for push in (.06,.03,0):
        print("pushes",push,"m/s; each delay: 50/100/200 ms beat")
        for nme,*_ in cases:
            print("  %-36s"%nme,"   ".join("D%d: "%(D*1000)+"/".join("%d"%round(100*best[(nme,push,D,B)]) for B in (.05,.1,.2)) for D in (.06,.10,.16,.20,.28)))
