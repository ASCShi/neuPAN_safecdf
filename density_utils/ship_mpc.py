"""Shared tracking and local CDF terms for RDA's primal block and NeuPAN's NRMP."""
import cvxpy as cp
import numpy as np
from .ship import linearize, clearance_field, density_rows, rollout, reference, hull_gaps, step, bump_at_gap
from .seamanship import MODES


class MarineCost:
    def __init__(self, cfg, mode):
        self.cfg, self.mode = cfg, 'guarded' if mode in MODES else mode
        self.advance=getattr(cfg,'advance',step)
        self.turn=mode in ('tc','tc_rules')
        self.rules=mode in ('rules','tc_rules')
        if self.mode not in ('base','cdf','volume','hybrid','fixed','guarded','wide','stage'):
            raise ValueError(mode)
        t = cfg.horizon
        self.ref = cp.Parameter((6,t+1))
        self.prev = cp.Parameter(2)
        self.j = cp.Parameter((3,t))
        self.b = cp.Parameter(t)
        self.a0 = cp.Parameter((3,t))
        self.a1 = cp.Parameter((3,t))
        self.offset = cp.Parameter(t)
        self.inner_j = cp.Parameter((3,t))
        self.inner_b = cp.Parameter(t)
        if self.turn:
            self.turn_j=cp.Parameter((4,t))
            self.turn_b=cp.Parameter(t)
        if self.rules:
            self.rule_j=cp.Parameter((6,t))
            self.rule_b=cp.Parameter(t)
            self.hold=cp.Parameter(nonneg=True)
            self.hold_reference=cp.Parameter((2,t))

    @property
    def reward(self):
        return self.cfg.eta if self.mode in ('base','hybrid') else 0.

    def terms(self, x, a, nominal):
        cfg = self.cfg
        errors = cp.multiply(np.array([.36,.51,1.8,1.5,2.,1.2])[:,None], x-self.ref)
        diff = a[0]-a[1]
        incr = cp.hstack([cp.reshape(a[:,0]-self.prev,(2,1),order='F'),a[:,1:]-a[:,:-1]])
        objective = (cp.sum_squares(errors)+.07*cp.sum_squares((a-cfg.trim[:,None])/220)
                     +.12*cp.sum_squares(incr/80)+.10*cp.sum_squares(diff/8)
                     +.10*cp.sum_squares((incr[0]-incr[1])/8)
                     +.055*cp.sum_squares(x[:3]-nominal[:3]))
        cons = [a>=0, a<=cfg.thrust_max, cp.abs(diff)<=cfg.differential,
                cp.abs(incr)<=cfg.slew*cfg.dt, cp.abs(incr[0]-incr[1])<=cfg.diff_slew*cfg.dt]
        if hasattr(cfg,'cost'):
            objective,cons=cfg.cost(self,x,a,nominal,incr)
        # Common close-range penalty is deliberately soft. No safety claim.
        gap = cp.sum(cp.multiply(self.j,x[:3,1:]),axis=0)+self.b
        objective += 180*cp.sum_squares(cp.neg(gap-cfg.d0))
        if self.mode=='wide':
            objective += 12.*cp.sum_squares(cp.neg(gap-(cfg.d0+.55)))
        if self.mode in ('guarded','stage'):
            spatial_bump = cp.sum(cp.multiply(self.inner_j,x[:3,1:]),axis=0)+self.inner_b
            objective += cfg.stage_weight*cp.sum_squares(cp.neg(spatial_bump-1.))
        if self.mode in ('cdf','volume','hybrid','guarded'):
            residual = cp.sum(cp.multiply(self.a0,x[:3,:-1])+cp.multiply(self.a1,x[:3,1:]),axis=0)+self.offset
            objective += cfg.cdf_weight*cp.sum_squares(cp.neg(residual))
        if self.turn:
            margin=cp.sum(cp.multiply(self.turn_j,x[:4,1:]),axis=0)+self.turn_b
            objective+=cfg.turn_weight*cp.sum_squares(cp.neg(margin))
        if self.rules:
            margin=cp.sum(cp.multiply(self.rule_j,x[:,1:]),axis=0)+self.rule_b
            objective+=cfg.rule_weight*cp.sum_squares(cp.neg(margin))
            objective+=12*cp.sum_squares(self.hold*x[2:4,1:]-self.hold_reference)
        return objective,cons

    def update(self, block, x, u, ref, prev, centers, radii):
        cfg = self.cfg
        self.ref.value, self.prev.value = ref.T, prev
        block.para_s.value = x.T
        fade=cfg.update_cost(self,block,ref) if hasattr(cfg,'update_cost') else 1.
        A,B,C = linearize(x,u,cfg.dt,self.advance)
        for i in range(cfg.horizon):
            block.para_A_list[i].value=A[i]
            block.para_B_list[i].value=B[i]
            block.para_C_list[i].value=C[i,:,None]
        d, j = clearance_field(x, centers, radii, cfg)
        self.j.value = j[1:].T
        self.b.value = d[1:]-(j[1:]*x[1:,:3]).sum(1)
        if self.mode in ('guarded','stage'):
            b,db = bump_at_gap(d[1:],cfg,cfg.inner_band)
            jac = j[1:]*db[:,None]
            self.inner_j.value = fade*jac.T
            self.inner_b.value = 1+fade*(b-1-(jac*x[1:,:3]).sum(1))
        if self.mode in ('cdf','volume','hybrid','guarded'):
            v0,v1,offset,_ = density_rows(x,ref[-1,:2],d,j,cfg,self.mode)
            self.a0.value,self.a1.value,self.offset.value = fade*v0.T,fade*v1.T,fade*offset
        if self.turn:
            f=self.guidance.circles
            z=x[1:]
            h=f(z)
            jac=np.column_stack([(f(z+a)-f(z-a))/2e-5 for a in np.eye(6)[:4]*1e-5])
            # Retain a slope inside the flat, zero-density part of the bump.
            B,dB=bump_at_gap(h,cfg,cfg.band)
            deriv=dB+.35*(h<cfg.d0)
            J=jac*deriv[:,None]
            self.turn_j.value=fade*J.T
            self.turn_b.value=fade*(B-1+.35*np.minimum(0,h-cfg.d0)-(J*z[:,:4]).sum(1))
        if self.rules:
            j,b=self.guidance.rule_rows(x[1:])
            self.rule_j.value,self.rule_b.value=j.T,b
            self.hold.value=float(self.guidance.hold)
            self.hold_reference.value=self.hold.value*ref[1:,2:4].T

    @staticmethod
    def parameters(block, cfg):
        n = cfg.horizon
        block.para_s = cp.Parameter((6,n+1))
        block.para_A_list = [cp.Parameter((6,6)) for _ in range(n)]
        block.para_B_list = [cp.Parameter((6,2)) for _ in range(n)]
        block.para_C_list = [cp.Parameter((6,1)) for _ in range(n)]


def solve(problem):
    problem.solve(solver='CLARABEL', warm_start=True, tol_gap_rel=1e-6,
                  tol_gap_abs=1e-6, tol_feas=1e-7, max_iter=120)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError("Marine MPC solver: "+str(problem.status))


def initialize(planner, cfg, waypoints, mode):
    planner.cfg, planner.mode = cfg, mode
    planner.route = np.asarray(waypoints,dtype=float).reshape(-1,2)
    planner.dt, planner.T = cfg.dt, cfg.horizon
    reset(planner)


def reset(planner):
    planner.memory={}
    planner.guidance=None
    planner.prev = planner.cfg.trim
    planner.cur_vel_array = np.tile(planner.prev[:,None], (1,planner.T))
    planner.info = {}


def prepare(planner,state,centers,radii):
    cfg = planner.cfg
    x0 = np.asarray(state,dtype=float).reshape(6)
    ref = cfg.reference(x0,planner.route) if hasattr(cfg,'reference') else reference(x0,planner.route,cfg)
    advance=getattr(cfg,'advance',step)
    u = planner.cur_vel_array.T.copy()
    x = rollout(x0,u,cfg.dt,advance)
    # Use the SAME deterministic warm starts for every comparison. They seed
    # linearization only, never bypass the RDA/PAN optimizer.
    planner.reseeded = False
    if cfg.shoot and centers.shape[1]:
        gap = hull_gaps(x,centers,radii,cfg).min()
        if gap < .18 or (x0[3] < .45 and gap < cfg.d0+.35):
            t = np.arange(cfg.horizon)*cfg.dt
            pulse = np.where(t<1.6,1.,np.where(t<3.2,-1.,0.))
            delta = np.array([-10.,-6.,-3.,3.,6.,10.])
            if hasattr(cfg,'advance'):
                delta=np.array([-700.,-430.,-230.,230.,430.,700.])
            seeds = cfg.trim+delta[:,None,None]*pulse[None,:,None]*np.array([.5,-.5])
            paths = [np.tile(x0,(len(delta),1))]
            for a in seeds.transpose(1,0,2):
                paths.append(advance(paths[-1],a,cfg.dt))
            paths = np.stack(paths,axis=1)
            def score(path):
                gap = hull_gaps(path,centers,radii,cfg).min()
                return (np.sum((path[:,:2]-ref[:,:2])**2)*.08
                        +(planner.guidance.score(path) if planner.guidance else 0.)
                        +150*max(.8-gap,0)**2 + 2*path[-1,2]**2)
            scores = [score(path) for path in paths]
            best = np.argmin(scores)
            if scores[best]+.2<score(x):
                x,u = paths[best],seeds[best]
                planner.reseeded = True
    return x,u,ref


def finish(planner, x, u, ref, centers, radii, **diagnostics):
    cfg = planner.cfg
    if not np.isfinite(u).all():
        raise RuntimeError("Nonfinite control sequence")
    delta = np.diff(np.vstack([planner.prev,u]),axis=0)
    if (np.max(abs(delta))>cfg.slew*cfg.dt+.001 or np.max(abs(delta[:,0]-delta[:,1]))>cfg.diff_slew*cfg.dt+.001
            or np.min(u)<getattr(cfg,'thrust_min',0.)-.001 or np.max(u)>cfg.thrust_max+.001 or np.max(abs(u[:,0]-u[:,1]))>cfg.differential+.001):
        raise RuntimeError("Thrust/rate constraint failed")
    d,j = clearance_field(x,centers,radii,cfg)
    residual = density_rows(x,ref[-1,:2],d,j,cfg,'volume' if hasattr(cfg,'advance') else 'cdf')[3]
    planner.prev = u[0].copy()
    planner.cur_vel_array = np.vstack([u[1:],u[-1]]).T
    planner.info = dict(encounters=planner.guidance.diagnostics() if planner.guidance else {},
                        opt_state_list=[a[:,None] for a in x], ref_state_list=[a[:,None] for a in ref],
                        predicted_min=float(d.min()), transport_first=residual[0],reseeded=planner.reseeded,
                        arrive=np.linalg.norm(x[0,:2]-planner.route[-1])<=cfg.tolerance,**diagnostics)
    return planner.prev[:,None].copy(),planner.info

