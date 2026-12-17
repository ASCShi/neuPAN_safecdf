"""Convex footprints for RDA, point observations for NeuPAN, and tracked contacts.
Axes are east / north, heading CCW. Offsets already include object orientation.
"""
from dataclasses import dataclass, replace
import numpy as np

def rot(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]])


@dataclass
class Contact:
    id: object
    center: np.ndarray
    velocity: np.ndarray
    offsets: np.ndarray | None = None
    radius: float = 0.
    vessel: bool = False

    def __post_init__(self):
        self.center=np.asarray(self.center,float).reshape(2)
        self.velocity=np.asarray(self.velocity,float).reshape(2)
        if not np.isfinite([self.center,self.velocity]).all():
            raise ValueError("Invalid contact")
        if self.offsets is None:
            if not np.isfinite(self.radius) or self.radius<=0:
                raise ValueError("Circle needs a positive radius")
        else:
            v=np.asarray(self.offsets,float).reshape(-1,2)
            if self.radius or len(v)<3 or not np.isfinite(v).all():
                raise ValueError("Provide either a circle or a convex polygon")
            e=np.roll(v,-1,axis=0)-v
            delta=v[None]-v[:,None]
            side=e[:,0,None]*delta[...,1]-e[:,1,None]*delta[...,0]
            if np.any(np.linalg.norm(e,axis=-1)<1e-7) or not (
                (side.min()>=-1e-9 and side.max()>1e-8) or (side.max()<=1e-9 and side.min()<-1e-8)):
                raise ValueError("Supply ordered convex vertices without repeated endpoint. Split concave obstacles.")
            self.offsets=v if side.min()>=-1e-9 else v[::-1].copy()

    @property
    def extent(self):
        return self.radius if self.offsets is None else np.linalg.norm(self.offsets,axis=1).max()

    def at(self,t):
        return replace(self,center=self.center+t*self.velocity)

    def samples(self,spacing=.20):
        if self.offsets is None:
            theta=np.arange(48)*np.pi/24
            return self.center+self.radius*np.stack([np.cos(theta),np.sin(theta)],axis=-1)
        v=self.offsets
        return self.center+np.vstack([np.linspace(p,q,int(np.ceil(np.linalg.norm(q-p)/spacing)),endpoint=False)
                        for p,q in zip(v,np.roll(v,-1,axis=0))])


def cloud(contacts):
    if not contacts:
        return np.empty((2,0)),np.empty((2,0))
    parts=[c.samples() for c in contacts]
    return np.vstack(parts).T,np.vstack([np.broadcast_to(c.velocity,a.shape) for c,a in zip(contacts,parts)]).T


def sdf(q,v):
    """Point(s) to a CCW convex polygon at the origin, in metres."""
    edge=np.roll(v,-1,axis=0)-v
    delta=q[...,None,:]-v
    u=np.clip(np.sum(delta*edge,axis=-1)/(edge**2).sum(1),0.,1.)
    d=np.sqrt(((delta-u[...,None]*edge)**2).sum(-1).min(-1))
    inside=(edge[:,0]*delta[...,1]-edge[:,1]*delta[...,0]>=0.).all(-1)
    return np.where(inside,-d,d)


def body_vertices(x,cfg):
    f=np.stack([np.cos(x[:,2]),np.sin(x[:,2])],axis=1)
    n=np.stack([-f[:,1],f[:,0]],axis=1)
    a,b=cfg.half
    v=np.stack([f*a+n*b,-f*a+n*b,-f*a-n*b,f*a-n*b],axis=1)
    return x[:,None,:2]+v


def polygon_gap(x,centers,v,cfg):
    """Exact Euclidean separation, negative minimum separating translation on overlap."""
    f=np.stack([np.cos(x[:,2]),np.sin(x[:,2])],axis=1)
    n=np.stack([-f[:,1],f[:,0]],axis=1)
    rel=centers-x[:,:2]
    z=(rel[:,None,:]+v)@np.stack([f,n],axis=-1)
    half=cfg.half
    sep_rect=np.maximum(z.min(1)-half,-z.max(1)-half).max(1)
    edge=np.roll(v,-1,axis=0)-v
    normal=np.stack([edge[:,1],-edge[:,0]],axis=1)/np.linalg.norm(edge,axis=1,keepdims=True)
    support=abs(f@normal.T)*half[0]+abs(n@normal.T)*half[1]
    sep_poly=(-rel@normal.T-(v*normal).sum(1)-support).max(1)
    # Also test opposite polygon normals for penetration, including containment.
    sep_other=(rel@normal.T+(v@normal.T).min(0)-support).max(1)
    sat=np.maximum.reduce([sep_rect,sep_poly,sep_other])
    d1=np.linalg.norm(np.maximum(0,abs(z)-half),axis=-1).min(1)
    d2=sdf(body_vertices(x,cfg)-centers[:,None,:],v).min(1)
    return np.where(sat<=0,sat,np.minimum(d1,d2))


class Forecast:
    """Per-shape RDA clearance, including mixed disks and convex polygons."""
    def __init__(self,contacts,times):
        self.contacts=contacts
        self.centers=np.array([c.center+times[:,None]*c.velocity for c in contacts]).transpose(1,0,2)
        self.shape=self.centers.shape

    def gaps(self,x,cfg):
        from .ship import hull_gaps
        cols=[]
        for i,c in enumerate(self.contacts):
            if c.offsets is None:
                cols.append(hull_gaps(x,self.centers[:,i:i+1],c.radius,cfg)[:,0])
            else:
                cols.append(polygon_gap(x,self.centers[:,i],c.offsets,cfg))
        return np.stack(cols,axis=1)

