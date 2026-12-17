"""Marine NeuPAN inference. Uses actual PAN point flow, DUNE, and NRMP neural regularizer."""
from pathlib import Path
import numpy as np
import cvxpy as cp
import torch
from neupan.neupan import neupan
from neupan import configuration
from neupan.robot import robot
from neupan.blocks import PAN, DUNE, NRMP
from density_utils.ship import rollout
from density_utils.seamanship import bind
from density_utils.ship_mpc import MarineCost, solve, initialize, prepare, finish, reset


class ShipNRMP(NRMP):
    def __init__(self,cfg,hull,mode,max_num):
        torch.nn.Module.__init__(self)
        self.T, self.dt, self.robot = cfg.horizon, cfg.dt, hull
        self.marine = MarineCost(cfg,mode)
        self.h = configuration.np_to_tensor(hull.h)
        self.max_num,self.no_obs,self.ro_obs = max_num,False,25.
        self.obstacle_points = None
        self.variable_definition()
        MarineCost.parameters(hull,cfg)
        hull.coefficient_parameter_define(False,max_num)
        self.para_eta = cp.Parameter(nonneg=True,value=self.marine.reward)
        if hasattr(cfg,'update_cost'):
            self.marine.eta_param=self.para_eta
        self.para_d_min = cp.Parameter(nonneg=True,value=cfg.d0)
        self.para_d_max = cp.Parameter(nonneg=True,value=cfg.dmax if self.marine.reward else cfg.d0)
        # Keep the original I_cost, distance bounds and C1 through construct_prob.
        # Only inference is needed. Solve the DPP directly, without CvxpyLayer.
        self.problem = self.construct_prob()

    def nav_cost_cons(self):
        h = self.robot
        cost,cons = self.marine.terms(h.indep_s,h.indep_u,h.para_s)
        return cost, cons+h.dynamics_constraint()+[h.indep_s[:,0]==h.para_s[:,0]]

    def forward(self,x,u,ref,prev,cloud,features):
        self.marine.update(self.robot,x,u,ref,prev,cloud,0.)
        mu,lam,points = features
        self.obstacle_points = points[0][:,:self.max_num] if points else None
        params = self.robot.para_gamma_c+self.robot.para_zeta_a
        vals = self.generate_coefficient_parameter_value(mu,lam,points)
        n = min(self.max_num,cloud.shape[1])
        for i,(p,v) in enumerate(zip(params,vals)):
            array = v.cpu().numpy().astype(float)
            if i>=self.T:
                array[n:] = -1e3  # make padding inactive
            p.value = array
        solve(self.problem)
        u = self.robot.indep_u.value.T
        return rollout(x[0],u,self.dt,self.marine.advance),u


class ShipPAN(PAN):
    def __init__(self,cfg,hull,checkpoint,mode):
        torch.nn.Module.__init__(self)
        self.robot, self.T,self.dt = hull,cfg.horizon,cfg.dt
        self.iter_num, self.no_obs = cfg.iterations,False
        self.printed = False
        self.dune_max_num, self.nrmp_max_num = 1024,8
        self.dune_layer = DUNE(self.T,str(checkpoint),hull,self.dune_max_num)
        self.nrmp_layer = ShipNRMP(cfg,hull,mode,self.nrmp_max_num)

    @torch.no_grad()
    def forward(self,x,u,ref,prev,points,velocity):
        if points.shape[1]>self.dune_max_num:
            raise ValueError("Point budget exceeded. Supply at most 1024 samples.")
        cloud = points.T+np.arange(self.T+1)[:,None,None]*self.dt*velocity.T
        for _ in range(self.iter_num):
            if points.size:
                flow = self.generate_point_flow(torch.Tensor(x[:,:3].T),torch.Tensor(points),torch.Tensor(velocity))
                features = self.dune_layer(*flow)
            else:
                features = [],[],[]
                self.dune_layer.min_distance = float('inf')
                self.dune_layer.obstacle_points = None
            x,u = self.nrmp_layer(x,u,ref,prev,cloud,features)
        return x,u,cloud


class ShipNeuPAN(neupan):
    def __init__(self,cfg,waypoints,checkpoint,mode):
        torch.nn.Module.__init__(self)
        initialize(self,cfg,waypoints,mode)
        configuration.device = torch.device('cpu')
        configuration.time_print = False
        self.robot = robot(self.T,self.dt,kinematics='ship',length=cfg.length,width=cfg.width)
        checkpoint = Path(checkpoint).resolve(strict=True)
        geometry = np.load(checkpoint.with_name('geometry.npy'),allow_pickle=False)
        if not np.allclose(geometry,np.c_[self.robot.G,self.robot.h]):
            raise ValueError("Retrain DUNE for this length and width using ship_study/train.py")
        self.pan = ShipPAN(cfg,self.robot,checkpoint,mode)

    def reset(self):
        reset(self)

    def forward(self,state,points,velocities=None,tracks=None):
        points = np.empty((2,0)) if points is None else np.asarray(points,dtype=float)
        vel = np.zeros_like(points) if velocities is None else np.asarray(velocities,dtype=float)
        if points.ndim!=2 or points.shape[0]!=2 or points.shape!=vel.shape:
            raise ValueError("Expected world-frame points and velocity arrays of shape (2,N)")
        bind(self,state,tracks,self.pan.nrmp_layer.marine)
        forecast = points.T+np.arange(self.T+1)[:,None,None]*self.dt*vel.T
        x,u,ref = prepare(self,state,forecast,0.)
        x,u,cloud = self.pan(x,u,ref,self.prev,points,vel)
        return finish(self,x,u,ref,cloud,0.,dune_gap=float(self.pan.min_distance))

