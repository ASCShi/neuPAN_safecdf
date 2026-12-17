"""Run NeuPAN + Safe CDF inside the copied IR-SIM plant."""
import argparse,csv,json,os,hashlib
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import shapely
import cvxpy as cp
from engine import (np,VRXConfig,CASES,DOCK,METHODS,MODES,OVERRIDES,HERE,task,write_world,
                    environment,execute,observe,Pilot,advance,trim,asdict,irsim)
from density_utils.traffic import body_vertices

def wrap(a):
    return np.arctan2(np.sin(a),np.cos(a))


def dock_ok(z,goal):
    return (np.linalg.norm(z[:2]-goal)<=.4 and abs(wrap(z[2]))<=np.deg2rad(5)
            and np.linalg.norm(z[3:5])<=.12 and abs(z[5])<=.05)


def between(a,b,obs,cfg,n=10):
    # Interior samples of the discrete displacement (no extra dynamics sub-steps).
    ratio=np.arange(1,n+1)/n
    dz=b-a
    dz[2]=wrap(dz[2])
    q=a+ratio[:,None]*dz
    body=shapely.polygons(body_vertices(q,cfg))
    gaps=[shapely.distance(body,shapely.polygons(o.center+o.offsets+ratio[:,None,None]*cfg.dt*o.velocity))
          for o in obs]
    return np.min(gaps,axis=0)


def behavior(case,path,positions,gap):
    # Independent of the guidance's own state machine.
    if case in DOCK or case=='islands':return '',np.nan
    rel=path[:,:2]-positions[:,0]
    idx=np.flatnonzero((rel[:-1,0]<0)&(rel[1:,0]>=0))
    if not len(idx):return 0,np.nan
    i=idx[0]
    side=np.interp(0,rel[i:i+2,0],rel[i:i+2,1])
    if case in ('overtake','port_pass'):
        return int(rel[-1,0]>=5 and gap>=.5),side
    if case=='head':return int(side<0 and min(path[:i+1,2])<=-np.deg2rad(5)),side
    if case=='cross':return int(side<-2.),side
    raise KeyError(case)


def trial(job):
    case,seed,method,folder,live=job
    yaml=folder/'worlds'/f'{case}_{seed}.yaml'
    cfg,x,route,original=task(case,seed)
    env=environment(yaml,seed,live)
    control=Pilot(method,cfg,x,route)
    key=f'{method}_{case}_{seed}'
    z=env.robot.state.ravel().copy()
    np.testing.assert_allclose(z,x)
    poses=[z]
    targets=[np.array([c.center for c in observe(env)])]
    forces,ms,gaps,flags,events,predictions,plans=[],[],[],[],[],[],[]
    held=0
    status='timeout'
    reason=''
    try:
        for k in range(cfg.max_steps):
            contacts=observe(env)
            start=perf_counter()
            try:
                a,pred,decision=control(z,contacts,env)
            except (cp.error.SolverError, RuntimeError) as err:
                status,reason='solver_failure',str(err)
                break
            elapsed=(perf_counter()-start)*1000
            execute(env,a)
            if live:env.render()
            new=env.robot.state.ravel().copy()
            assert abs(env.time-(k+1)*cfg.dt)<1.e-6
            np.testing.assert_allclose(new,pred[1],atol=1.e-7,rtol=0.)
            np.testing.assert_allclose(env.robot.velocity.ravel(),a,atol=1.e-5,rtol=0.)
            actual=np.array([o.state[:2,0] for o in env.obstacle_list])
            np.testing.assert_allclose(actual,[o.center+env.time*o.velocity for o in original],atol=1e-7)
            g=between(z,new,contacts,cfg)
            env_gap=min(env.robot.geometry.distance(o.geometry) for o in env.obstacle_list)
            assert abs(g[-1]-env_gap)<1e-6,(env_gap,g[-1])
            poses.append(new);targets.append(actual)
            forces.append(a);ms.append(elapsed);gaps.append(g)
            flags.append(bool(env.robot.collision));events.append(decision);predictions.append(pred)
            plans.append(np.vstack([a,control.ctrl.cur_vel_array.T[:-1]]))
            z=new
            if env.robot.collision or g.min()<=1e-9:
                status='collision'
                break
            if cfg.dock:
                held=held+1 if dock_ok(z,route[-1]) else 0
                if held*cfg.dt<1.:continue
            elif np.linalg.norm(z[:2]-route[-1])>cfg.tolerance:continue
            status='success'
            break
    finally:
        env.close(0)
    path=np.array(poses)
    targets=np.array(targets)
    a=np.array(forces).reshape(-1,2)
    gap=np.min(gaps) if gaps else np.nan
    n=len(a)
    act,side=behavior(case,path,targets,gap)
    np.savez_compressed(folder/'logs'/(key+'.npz'),states=path,controls=a,targets=targets,
                        gap=gaps,ir_collision=flags,ms=ms,prediction=predictions,plans=plans,events=json.dumps(events),route=route)
    delta=np.diff(np.vstack([np.full(2,trim(x[3])),a]),axis=0)
    return dict(key=key,case=case,seed=seed,method=method,mode=MODES[method],status=status,reason=reason,
        ir_sim=irsim.__version__,world_hash=hashlib.sha256(yaml.read_bytes()).hexdigest(),
        time_s=n*cfg.dt,gap_m=gap,under_s=(np.asarray(gaps)<cfg.d0).sum()*cfg.dt/10,
        length_m=np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1).sum(),tv_N=abs(delta).sum(),
        impulse_Ns=abs(a).sum()*cfg.dt,error_m=np.linalg.norm(z[:2]-route[-1]),yaw_deg=np.degrees(abs(wrap(z[2]))),
        speed_mps=np.linalg.norm(z[3:5]),r_radps=abs(z[5]),hold_s=held*cfg.dt,
        pass_ok=act,side_m=side,first_ms=ms[0] if ms else np.nan,p95_ms=np.percentile(ms[1:],95) if n>1 else np.nan,
        warm_over_dt=sum(t>cfg.dt*1000 for t in ms[1:]),ir_contacts=sum(flags))


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',default='runs')
    parser.add_argument('--cases',nargs='+',default=list(CASES),choices=CASES)
    parser.add_argument('--methods',nargs='+',default=list(METHODS),choices=MODES)
    parser.add_argument('--seeds',nargs='+',type=int,default=[1,2,3,4,5],choices=range(1,6))
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    folder=HERE/args.folder
    (folder/'logs').mkdir(parents=True,exist_ok=True)
    jobs=[]
    for seed in args.seeds:
        for case in args.cases:
            write_world(folder/'worlds',case,seed)
            jobs.extend((case,seed,m,folder,args.live) for m in args.methods)
    (folder/'config.json').write_text(json.dumps(dict(args=vars(args),methods={m:MODES[m] for m in args.methods},
         irsim=irsim.__version__,plant=asdict(VRXConfig()),dock_cases=DOCK,
         overrides={m:OVERRIDES[m] for m in args.methods if m in OVERRIDES}),indent=2))
    for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[var]='1'
    with ProcessPoolExecutor(max_workers=args.workers) as pool,(folder/'trials.csv').open('w',newline='') as f:
        for i,row in enumerate(map(trial,jobs) if args.live or args.workers==1 else pool.map(trial,jobs)):
            if not i:
                writer=csv.DictWriter(f,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row);f.flush()
            print(i+1,row['key'],row['status'],*(round(row[k],3) for k in ('gap_m','time_s','error_m','yaw_deg','speed_mps')),row['pass_ok'],row['reason'],flush=True)

if __name__=='__main__':run()

