"""3-DOF vessel, SI units. X is (x,y,psi,u,v,r); U is (Tp,Ts), in N."""
from dataclasses import dataclass
import numpy as np
from .density import p_norm_bump

DIV = -1.1391 + 0.0161 - 0.9860  # divergence wrt all six states at fixed thrust


@dataclass(frozen=True)
class Config:
    dt: float = .4
    horizon: int = 16
    iterations: int = 2
    length: float = 5.
    width: float = 2.8
    speed: float = 1.6
    thrust_max: float = 500.
    slew: float = 300.       # N/s per thruster
    differential: float = 18.
    diff_slew: float = 30.   # N/s
    d0: float = .5
    dmax: float = 1.45
    eta: float = .9
    band: float = 2.4
    alpha: float = .6
    cdf_weight: float = 7.
    tolerance: float = 1.0
    max_steps: int = 100
    points_per_circle: int = 48
    local: bool = True
    shoot: bool = True
    inner_band: float = 1.2
    stage_weight: float = 3.
    turn_rate: float = .4   # nominal design rate, not an instantaneous yaw command
    turn_weight: float = 1.8
    rule_weight: float = 6.
    risk_time: float = 13.
    risk_range: float = 22.

    @property
    def half(self):
        return np.array([self.length, self.width])/2

    @property
    def trim(self):
        return np.full(2, self.speed*1.1391/.0056)


def rhs(x, thrust):
    """Vectorized over all leading dimensions. Continuous-time user model, no clipping."""
    psi, u, v, r = np.moveaxis(np.asarray(x)[..., 2:], -1, 0)
    tp, ts = np.moveaxis(np.asarray(thrust), -1, 0)
    c, s = np.cos(psi), np.sin(psi)
    moment = (tp-ts)*2.44/2
    return np.stack(np.broadcast_arrays(u*c-v*s, u*s+v*c, r,
        -1.1391*u+.0028*(tp+ts), .0161*v-.0052*r+.002*moment,
        8.2861*v-.9860*r+.0307*moment), -1)


def step(x, a, dt):
    k1 = rhs(x,a)
    k2 = rhs(x+dt*k1/2,a)
    k3 = rhs(x+dt*k2/2,a)
    k4 = rhs(x+dt*k3,a)
    return x+dt/6*(k1+2*k2+2*k3+k4)


def rollout(state, commands, dt,advance=step):
    states = [np.asarray(state).reshape(6)]
    for a in commands:
        states.append(advance(states[-1], a, dt))
    return np.asarray(states)


def linearize(states, commands, dt,advance=step):
    """Centered derivatives of the selected discrete map at the nominal."""
    z = np.column_stack([states[:-1], commands])
    eps = np.array([1e-5]*6+[1e-3]*2)
    delta = np.diag(eps)
    def evaluate(b):
        return advance(b[..., :6], b[..., 6:], dt)
    jac = ((evaluate(z[:,None]+delta)-evaluate(z[:,None]-delta))/(2*eps[:,None])).transpose(0,2,1)
    return jac[:,:,:6], jac[:,:,6:], evaluate(z)-np.einsum('tij,tj->ti',jac,z)


def reference(state, waypoints, cfg):
    """Project onto a polyline and advance by arc length. Continuous heading near state."""
    xy = np.asarray(waypoints, dtype=float).reshape(-1, 2)
    delta = np.diff(xy, axis=0)
    length = np.linalg.norm(delta, axis=1)
    if not len(length) or np.any(length < 1e-7):
        raise ValueError("Provide at least two consecutive distinct waypoints")
    unit = delta/length[:,None]
    proj = np.clip(((state[:2]-xy[:-1])*unit).sum(1),0,length)
    i = np.argmin(np.linalg.norm(xy[:-1]+unit*proj[:,None]-state[:2],axis=1))
    knots = np.r_[0.,length.cumsum()]
    arc = np.minimum(knots[-1], knots[i]+proj[i]+np.arange(cfg.horizon+1)*cfg.speed*cfg.dt)
    idx = np.minimum(np.searchsorted(knots,arc,side="right")-1,len(length)-1)
    ref = np.zeros((len(arc),6))
    ref[:,:2] = xy[idx]+unit[idx]*(arc-knots[idx])[:,None]
    ref[:,2] = np.unwrap(np.r_[state[2],np.arctan2(unit[idx,1],unit[idx,0])])[1:]
    ref[:,3] = cfg.speed
    return ref


def hull_gaps(x, centers, radii, cfg):
    """Signed distance from a heading-dependent rectangular hull to circles/points."""
    if hasattr(centers,'gaps'):
        return centers.gaps(x,cfg)
    rel = centers-x[:,None,:2]
    c, s = np.cos(x[:,2,None]), np.sin(x[:,2,None])
    body = np.stack([c*rel[...,0]+s*rel[...,1], -s*rel[...,0]+c*rel[...,1]], -1)
    d = abs(body)-cfg.half
    return np.linalg.norm(np.maximum(d,0),axis=-1)+np.minimum(d.max(-1),0)-radii


def clearance_field(x, centers, radii, cfg):
    """Distance to the union at each instant. Differentiate a fixed active face/point."""
    if centers.shape[1] == 0:
        return np.full(len(x),1e3), np.zeros((len(x),3))
    d = hull_gaps(x, centers, radii, cfg)
    idx = np.argmin(d,axis=1)
    ar = np.arange(len(x))
    if hasattr(centers,'gaps'):
        def selected(z):
            return centers.gaps(z,cfg)[ar,idx]
        jac=np.column_stack([(selected(x+a)-selected(x-a))/2e-5 for a in np.eye(6)[:3]*1e-5])
        return d[ar,idx],jac
    chosen = centers[ar,idx][:,None,:]
    def dist(z):
        return hull_gaps(z,chosen,0.,cfg)[:,0]
    jac = np.column_stack([(dist(x+a)-dist(x-a))/2e-5 for a in np.eye(6)[:3]*1e-5])
    return d[ar,idx], jac


def bump_at_gap(d,cfg,width):
    b = np.array([p_norm_bump(np.array([max(0.,a)]), np.zeros(1), cfg.d0,
                              cfg.d0+width, p=1.) for a in d])
    z = np.clip((d-cfg.d0)/width, 1e-8, 1.-1e-8)
    db = b*(1-b)*(1/z**2+1/(1-z)**2)/width
    return b,db


def density_rows(x, goal, d, jd, cfg, mode):
    """Linearize the discrete CDF transport on a moving obstacle field.
    cdf: physical, unmodified six-state divergence. volume: time-weighted density,
    normalized by the deterministic drift of the volume factor (ablation).
    """
    b,db = bump_at_gap(d,cfg,cfg.band)
    e = x[:,:2]-goal
    V = (e**2).sum(1)+1.
    rho = b/V**cfg.alpha
    grad = db[:,None]*jd/V[:,None]**cfg.alpha
    grad[:,:2] -= 2*cfg.alpha*(rho/V)[:,None]*e
    factor = (1-cfg.dt*DIV) if mode not in ("volume","guarded") else 1.
    # Positive scale frozen at this nominal. No effect on sign.
    scale = cfg.band/2 * V[:-1]**cfg.alpha
    if cfg.local:
        # A local safety signal: do not force exponential growth in open water.
        # Freeze activation at the nominal trajectory in each convex subproblem.
        closest = np.minimum(d[:-1],d[1:])
        scale *= np.clip((cfg.d0+cfg.band-closest)/(.35*cfg.band),0.,1.)
    r = (rho[1:]-factor*rho[:-1])*scale
    a0, a1 = -factor*grad[:-1]*scale[:,None], grad[1:]*scale[:,None]
    offset = r-(a0*x[:-1,:3]+a1*x[1:,:3]).sum(1)
    return a0, a1, offset, r

