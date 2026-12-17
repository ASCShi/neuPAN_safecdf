"""Turning-circle guidance and encounter logic for simulated powered vessels.
CCW heading, port positive. RTC = 1, LTC = 2, free choice = 0.
"""
from dataclasses import dataclass
import numpy as np
from .traffic import rot, sdf

MODES=('tc','rules','tc_rules')
def unit(v):
    return v/max(1e-9,np.linalg.norm(v))


@dataclass
class Decision:
    role: str
    side: int
    axis: np.ndarray
    normal: np.ndarray
    initial_course: float
    avoidance: bool = False


def assess(state,c):
    """Relative bearing, closest point predictions and relative velocity."""
    pos=c.center-state[:2]
    f=rot(state[2])
    vel=f@state[3:5]-c.velocity
    beta=np.arctan2(pos@f[:,1],pos@f[:,0])
    t=pos@vel/(vel@vel) if vel@vel>1e-8 else np.inf
    d=np.linalg.norm(pos-max(0,t)*vel) if np.isfinite(t) else np.linalg.norm(pos)
    return beta,t,d,vel


def classify(x,c):
    beta,t,d,vel=assess(x,c)
    course=rot(x[2])[:,0]
    other=unit(c.velocity)
    if not c.vessel or np.linalg.norm(c.velocity)<.05:
        return 'static',0
    vec=unit(c.center-x[:2])
    fast=np.linalg.norm(x[3:5])-np.linalg.norm(c.velocity)
    # Own vessel approaching within the target's 135 degree stern sector.
    if vec@other>np.cos(np.deg2rad(67.5)) and vel@other>.05 and fast>.05:
        return 'overtake',1 if beta>=0 else 2
    if abs(beta)>np.deg2rad(112.5) and fast<-.05 and vel@course<0:
        return 'overtaken',0
    if abs(beta)<np.deg2rad(15) and course@other<np.cos(np.deg2rad(165)):
        return 'head_on',1
    if -np.deg2rad(112.5)<=beta<0:
        return 'give_way',1
    if 0<=beta<=np.deg2rad(112.5):
        return 'stand_on',0
    return 'other',0


def decide(planner,state,contacts):
    cfg=planner.cfg
    active={}
    for c in contacts:
        beta,t,d,v=assess(state,c)
        rel=c.center-state[:2]
        dist=np.linalg.norm(rel)
        prev=planner.memory.get(c.id)
        if prev is not None:
            # Keep the original duty/side through a turn, including an overtake.
            past=-rel@prev.axis
            if dist>cfg.risk_range+5 or past>cfg.length/2+c.extent+2:
                continue
            decision=prev
        elif (0<t<cfg.risk_time and dist<cfg.risk_range and
              d<cfg.width/2+c.extent+2.4):
            role,side=classify(state,c)
            if role in ('static','other'):
                continue
            axis=unit(v)
            normal=np.array([axis[1],-axis[0]])*(-1 if side==2 else 1)
            decision=Decision(role,side,axis,normal,state[2])
        else:
            continue
        if decision.role in ('stand_on','overtaken') and 0<t<7.0 and d<c.extent+cfg.width/2+.7:
            decision.avoidance=True
            # An unresponsive ship on our port side: prefer slowing, never request a port turn.
            if decision.role=='stand_on':
                decision.side=1
        active[c.id]=decision
    planner.memory=active
    return active


def circle_centers(x,cfg):
    if cfg.turn_rate<=0:
        raise ValueError("Design turn rate must be positive")
    radius=np.maximum(x[:,3],0)/cfg.turn_rate
    right=np.stack([np.sin(x[:,2]),-np.cos(x[:,2])],axis=1)
    return x[:,None,:2]+radius[:,None,None]*right[:,None,:]*np.array([1.,-1.])[None,:,None],radius


class Guidance:
    """One frozen set of encounter decisions per control step."""
    def __init__(self,planner,state,contacts):
        self.cfg=planner.cfg
        self.mode=planner.mode
        self.contacts=contacts
        if len(set(c.id for c in contacts))!=len(contacts):
            raise ValueError("Each tracked contact requires a unique id")
        self.active=decide(planner,state,contacts) if self.mode in ('rules','tc_rules') else {}
        self.hold=bool(self.active) and all(
            d.role in ('stand_on','overtaken') and not d.avoidance for d in self.active.values())
        times=np.arange(1,self.cfg.horizon+1)*self.cfg.dt
        self.centers=[c.center+c.velocity*times[:,None] for c in contacts]

    def circles(self,x):
        p,R=circle_centers(x,self.cfg)
        gaps=[]
        for c,centers in zip(self.contacts,self.centers):
            d=p-centers[:,None,:]
            dist=np.linalg.norm(d,axis=-1)-c.radius if c.offsets is None else sdf(d,c.offsets)
            # Guidance surrogate uses beam radius. Full hull clearance remains in the optimizer.
            h=dist-R[:,None]-self.cfg.width/2
            dec=self.active.get(c.id)
            if dec is not None and not dec.side and not dec.avoidance:
                continue
            side=dec.side if dec else 0
            gaps.append(h[:,side-1] if side else h.max(axis=1))
        return np.min(gaps,axis=0) if gaps else np.full(len(x),100.)

    def rule_rows(self,x):
        # A supporting half-plane normal to the initial relative track, activated near CPA.
        # Starboard crossing gives a component opposite target travel, preferring passage astern.
        j=np.zeros_like(x)
        b=np.ones(len(x))
        for c,p in zip(self.contacts,self.centers):
            dec=self.active.get(c.id)
            if not dec:
                continue
            v=np.zeros_like(x)
            rel=x[:,:2]-p
            along=rel@dec.axis
            if dec.role in ('stand_on','overtaken'):
                if not dec.avoidance or dec.role=='overtaken':
                    continue
                v[:,3]=-1.
                v[:,2]=-1.6
                offset=.65+1.6*dec.initial_course
            else:
                v[:,:2]=dec.normal
                support=c.radius if c.offsets is None else max(c.offsets@dec.normal)
                goal=self.cfg.width/2+support+self.cfg.d0+.7
                offset=-(p@dec.normal)-goal
            w=np.clip((9.-abs(along))/5.,0.,1.)
            v*=w[:,None]
            offset=offset*w+(1.-w)*.2
            chosen=(v*x).sum(1)+offset<(j*x).sum(1)+b
            j[chosen]=v[chosen]
            b[chosen]=offset[chosen]
        return j,b

    def score(self,x):
        if not self.active:
            return 0.
        j,b=self.rule_rows(x[1:])
        return self.cfg.rule_weight*np.sum(np.minimum(0,(j*x[1:]).sum(1)+b)**2)

    def diagnostics(self):
        return {str(key):dict(role=d.role,side=d.side,avoidance=d.avoidance) for key,d in self.active.items()}


def bind(planner,state,tracks,marine):
    if planner.mode not in MODES:
        return
    if tracks is None:
        raise ValueError("Turning or encounter guidance needs tracks with distinct ids; pass tracks=[] in clear water")
    planner.guidance=marine.guidance=Guidance(planner,np.asarray(state).reshape(6),list(tracks))

