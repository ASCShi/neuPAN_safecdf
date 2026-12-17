"""IR-SIM internal-step plant, tracked observations and the receding local-frame adapter."""
import sys
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
import yaml

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE)]
import irsim
from irsim.lib.handler.kinematics_handler import KinematicsHandler, register_kinematics
from density_utils.vrx import VRXConfig, advance, trim
from density_utils.traffic import Contact, rot
from neupan import neupan
import torch
torch.set_num_threads(1)

CHECKPOINT=HERE/'checkpoint'/'ship.pth'
METHODS={'SafeCDF':'tc_rules'}
OVERRIDES={}
MODES=dict(METHODS)
SHIP=np.array([[2.,0.],[1.,.85],[-2.,.85],[-2.,-.85],[1.,-.85]])
CASES=('berth','slip','overtake','port_pass','head','cross','islands')
DOCK=('berth','slip')


@register_kinematics('twin_vrx')
class TwinVRX(KinematicsHandler):
    state_dim=min_state_dim=6
    action_dim=2
    vel_min=[-500.,-500.]
    vel_max=[1000.,1000.]
    show_arrow=False

    def step(self,state,velocity,step_time):
        return advance(state[:,0],velocity[:,0],step_time)[:,None]

    def velocity_to_xy(self,state,velocity):
        return rot(state[2,0])@state[3:5]

    def compute_max_speed(self,vel_max):
        return (-100+np.sqrt(100**2+4*150*sum(vel_max[:,0])))/300


def box(a,b):
    return np.array([[a,b],[-a,b],[-a,-b],[a,-b]])/2


def task(case,seed):
    """Initial state, shared polyline, convex obstacles in ENU, angles in radians."""
    p={0:0.,1:-.32,2:.0,3:.32,4:-.16,5:.16}[seed]
    cfg=VRXConfig(dock=case in DOCK)
    x=np.array([0.,0.,0.,cfg.speed,0.,0.])
    route=np.array([[0.,0.],[32.,0.]])
    def ship(cx,cy,vx,vy):
        return Contact('target',[cx,cy],[vx,vy],SHIP@rot(np.arctan2(vy,vx)).T,vessel=True)
    def solid(key,c,verts):
        return Contact(key,c,[0,0],verts)
    if case in DOCK:
        direction=-1 if case=='berth' else 1
        x[1]=p
        x[3]=1.15
        t=np.linspace(0.,1.,41)
        curve=np.c_[t*14.,direction*4*t*t*(3-2*t)]
        route=np.vstack([curve,[21.,direction*4]])
        if case=='berth':
            obs=[solid('quay',[17.,-7.5],box(18.,2.)),solid('end',[26.,-3.75],box(2.,5.5))]
        else:
            obs=[solid('pier1',[20.,7.5],box(12.,2.)),solid('pier2',[20.,.35],box(12.,1.7)),
                 solid('end',[26.5,4.],box(1.,5.))]
    elif case=='overtake':
        obs=[ship(9.,.62+p,.63,0.)]
    elif case=='port_pass':
        obs=[ship(9.,-.62+p,.63,0.)]
    elif case=='head':
        obs=[ship(24.,-.60+p,-.95,0.)]
    elif case=='cross':
        obs=[ship(16.,-11.5+p,0.,1.)]
    elif case=='islands':
        theta=np.arange(12)*np.pi/6
        obs=[solid('shoal',[10,1.8+p],np.c_[2.0*np.cos(theta),1.15*np.sin(theta)]@rot(-.25).T),
             solid('rock',[22,-2.1+p],np.array([[-1.6,-1.2],[1.6,-1.2],[.1,1.5]]))]
    else: raise ValueError(case)
    return cfg,x,route,obs


def write_world(folder,case,seed):
    cfg,x,route,contacts=task(case,seed)
    world=dict(width=48,height=42,offset=[-6,-20],step_time=cfg.dt,sample_time=cfg.dt,
               control_mode='auto',collision_mode='stop',step_mode='internal')
    robot=dict(name='usv',kinematics=dict(name='twin_vrx'),state=x.tolist(),state_dim=6,
               velocity=[float(trim(x[3]))]*2,goal=route[-1].tolist()+[0.],goal_threshold=.25,
               shape=dict(name='rectangle',length=cfg.length,width=cfg.width),color='#137D77',
               plot=dict(show_arrow=False,show_trajectory=True),
               sensors=[dict(name='lidar2d',range_min=0.,range_max=40.,angle_range=float(2*np.pi),
                             number=360,noise=False,has_velocity=True,offset=[0.,0.,0.])])
    blocks=[]
    for c in contacts:
        block=dict(name=c.id,shape=dict(name='polygon',vertices=c.offsets.tolist()),
                   state=c.center.tolist()+[0.],color='#C95836' if c.vessel else '#576B78')
        if c.vessel:
            block.update(kinematics=dict(name='omni'),velocity=c.velocity.tolist(),vel_min=[-4.,-4.],vel_max=[4.,4.])
        blocks.append(block)
    path=folder/f'{case}_{seed}.yaml'
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(yaml.safe_dump(dict(world=world,robot=[robot],obstacle=blocks),sort_keys=False),encoding='utf-8')
    return path


def environment(path,seed,live=False):
    env=irsim.make(str(path.resolve()),headless=not live,disable_all_plot=not live,
                   display=live,log_level='ERROR',seed=seed)
    assert env.step_mode=='internal' and isinstance(env.robot.kf,TwinVRX)
    return env


def observe(env):
    """Ground-truth footprints. Used for logs and clearance, not as the planner cloud."""
    out=[]
    for o in env.obstacle_list:
        p=o.state[:2,0].copy()
        v=np.zeros(2) if o.static else np.asarray(o.velocity_xy).reshape(2)
        out.append(Contact(str(o.name),p,v,np.array(o.geometry.exterior.coords[:-1])-p,vessel=not o.static))
    return out


def lidar_view(env,heading):
    """Body-frame hits from the onboard lidar. Hidden faces produce no points."""
    lidar=env.robot.lidar
    if lidar is None:
        raise RuntimeError('The ship has no lidar2d sensor')
    scan=lidar.get_scan()
    ranges=np.asarray(scan['ranges'],float)
    valid=np.asarray(scan['valid'],bool)
    angles=np.linspace(scan['angle_min'],scan['angle_max'],ranges.size)
    keep=valid & (ranges<scan['range_max']-0.02)
    if not np.any(keep):
        points=np.empty((2,0))
        velocity=np.empty((2,0))
    else:
        ang,rng=angles[keep],ranges[keep]
        points=np.vstack([rng*np.cos(ang),rng*np.sin(ang)])
        velocity=(np.asarray(scan['velocity'],float)[:,keep].T@rot(heading)).T
    seen={str(o.name) for o in env.robot.get_lidar_detected_objects()}
    return points,velocity,seen


def execute(env,a):
    actions=[a.reshape(2,1)]+[o.velocity.copy() if not o.static else None for o in env.obstacle_list]
    env.step(actions)


class Pilot:
    def __init__(self,method,cfg,x,route):
        self.method=method
        self.route=route
        mode=MODES[method]
        if method in OVERRIDES:
            cfg=replace(cfg,**OVERRIDES[method])
        self.ctrl=neupan.ship(cfg,route,CHECKPOINT,mode)
        self.ctrl.prev=np.full(2,trim(x[3]))
        self.ctrl.cur_vel_array=np.tile(self.ctrl.prev[:,None],(1,cfg.horizon))
        self.last=x[2]

    def __call__(self,x,obs,env):
        pilot=self.ctrl
        # Plan in a frame attached to the current pose. Rotate retained encounter
        # decisions as the local frame changes. Forces remain port and starboard.
        delta=self.last-x[2]
        for decision in pilot.memory.values():
            decision.axis=rot(delta)@decision.axis
            decision.normal=rot(delta)@decision.normal
            decision.initial_course+=delta
        self.last=x[2]
        axes=rot(x[2])
        pilot.route=(self.route-x[:2])@axes
        points,velocity,seen=lidar_view(env,x[2])
        tracks=[Contact(o.id,(o.center-x[:2])@axes,o.velocity@axes,o.offsets@axes,vessel=o.vessel)
                for o in obs if o.id in seen]
        local=np.r_[np.zeros(3),x[3:]]
        a,info=pilot(local,points,velocity,tracks=tracks)
        pred=np.column_stack(info['opt_state_list']).T.copy()
        pred[:,:2]=pred[:,:2]@axes.T+x[:2]
        pred[:,2]+=x[2]
        return a.ravel(),pred,info['encounters']

