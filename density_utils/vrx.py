"""Twin-thruster VRX update. Public poses and twists are ENU/ROS, thrust in N."""
from dataclasses import dataclass
import numpy as np
import cvxpy as cp
from .ship import Config

REFLECT=np.array([1.,-1.,-1.,1.,-1.,-1.])

def maneuver_step(q,thrust,dt=.2):
    """Right-positive maneuver frame (x,y,psi,u,v,r); advance twist then yaw then x,y."""
    x,y,p,u,v,r=np.moveaxis(np.asarray(q),-1,0)
    left,right=np.moveaxis(np.asarray(thrust),-1,0)
    un=u+dt/380*(400*v*r-100*u-150*abs(u)*u+left+right)
    vn=v+dt/400*(-380*u*r-100*v-150*abs(v)*v)
    rn=r+dt/1430*(-20*u*v-980*r-950*abs(r)*r+1.25*(left-right))
    pn=p+dt*rn
    xn=x+dt*(un*np.cos(pn)-vn*np.sin(pn))
    yn=y+dt*(un*np.sin(pn)+vn*np.cos(pn))
    return np.stack(np.broadcast_arrays(xn,yn,pn,un,vn,rn),axis=-1)


def advance(x,a,dt):
    return REFLECT*maneuver_step(np.asarray(x)*REFLECT,a,dt)


def trim(u):
    return (100*u+150*abs(u)*u)/2


@dataclass(frozen=True)
class VRXConfig(Config):
    dt: float=.2
    horizon: int=25
    thrust_min: float=-500.
    thrust_max: float=1000.
    # The legacy boat's extra limits are inactive for VRX.
    slew: float=7500.
    differential: float=1500.
    diff_slew: float=15000.
    max_steps: int=180
    dock: bool=False
    tolerance: float=.8
    turn_rate: float=.4
    advance=staticmethod(advance)
    @property
    def trim(self):
        return np.full(2,trim(self.speed))

    def reference(self,state,xy):
        """Project onto the common approach line; decelerate near a berth."""
        delta=np.diff(xy,axis=0)
        lengths=np.linalg.norm(delta,axis=1)
        tangents=delta/lengths[:,None]
        s=np.clip(((state[:2]-xy[:-1])*tangents).sum(1),0,lengths)
        i=np.argmin(np.linalg.norm(state[:2]-xy[:-1]-s[:,None]*tangents,axis=1))
        knots=np.r_[0.,lengths.cumsum()]
        arc=knots[i]+s[i]
        out=np.zeros((self.horizon+1,6))
        for j in range(len(out)):
            k=min(np.searchsorted(knots,arc,side='right')-1,len(lengths)-1)
            out[j,:2]=xy[k]+(arc-knots[k])*tangents[k]
            out[j,2]=np.arctan2(tangents[k,1],tangents[k,0])
            if not self.dock:
                # LOS correction toward the line, decaying along the horizon.
                e=(state[:2]-xy[k])@np.array([-tangents[k,1],tangents[k,0]])
                angle=state[2]-out[j,2]
                drift=state[3]*np.sin(angle)+state[4]*np.cos(angle)
                out[j,2]-=np.arctan2(e+1.5*drift,4.)*np.exp(-j*self.dt/2.5)
            speed=min(self.speed,.74*(knots[-1]-arc)) if self.dock else self.speed
            out[j,3]=speed
            arc=min(knots[-1],arc+self.dt*speed)
        out[:,2]=np.unwrap(np.r_[state[2],out[:,2]])[1:]
        return out

    def cost(self,block,x,a,nominal,incr):
        block.feedforward=cp.Parameter((2,self.horizon))
        block.terminal=cp.Parameter((6,self.horizon+1),nonneg=True)
        block.target=cp.Parameter((6,self.horizon+1))
        err=cp.multiply(block.terminal,x)-block.target
        diff=a[0]-a[1]
        obj=(cp.sum_squares(err)+.065*cp.sum_squares((a-block.feedforward)/320)
             +.13*cp.sum_squares(incr/145)+.12*cp.sum_squares(diff/310)
             +.07*cp.sum_squares((incr[0]-incr[1])/190)
             +.07*cp.sum_squares(x[:3]-nominal[:3]))
        return obj,[a>=self.thrust_min,a<=self.thrust_max]

    def update_cost(self,block,solver,ref):
        block.feedforward.value=np.tile(trim(ref[:-1,3]),(2,1))
        w=np.tile(np.array([.43,.54,1.65,1.35,1.4,1.35])[:,None],(1,len(ref)))
        fade=1.
        if self.dock:
            # Prioritize heading, position and a complete stop for all methods.
            arrival=np.clip(1.-ref[:,3]/self.speed,0,1)
            w+=np.array([2.,3.,6.,1.8,2.5,2.8])[:,None]*arrival
            fade=np.clip(ref[0,3]/self.speed,0,1)**2
        block.terminal.value=w
        block.target.value=w*ref.T
        if hasattr(solver,'para_slack_gain'):
            solver.para_slack_gain.value=block.reward*fade
        elif hasattr(block,'eta_param'):
            block.eta_param.value=block.reward*fade
        return fade

