"""Draw the head-on lidar scan at four moments. Ground-truth hulls are outlines only."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
from matplotlib.patches import Polygon
import numpy as np
from engine import task, write_world, environment, observe, execute, Pilot, lidar_view, HERE, rot

def hull(x, cfg):
    c, s = np.cos(x[2]), np.sin(x[2])
    f, n = np.array([c, s]), np.array([-s, c])
    a, b = cfg.half
    return x[:2] + np.stack([f*a+n*b, -f*a+n*b, -f*a-n*b, f*a-n*b])

def world_hits(x, points):
    if points.size == 0:
        return np.empty((0, 2))
    return (rot(x[2]) @ points).T + x[:2]

def main():
    cfg, x0, route, _ = task('head', 1)
    folder = HERE / 'runs'
    path = write_world(folder / 'worlds', 'head', 1)
    env = environment(path, 1)
    control = Pilot('SafeCDF', cfg, x0, route)
    frames = []
    trail = [x0[:2].copy()]
    z = env.robot.state.ravel().copy()
    try:
        for k in range(cfg.max_steps):
            contacts = observe(env)
            points, _, seen = lidar_view(env, z[2])
            frames.append(dict(k=k, x=z.copy(), points=world_hits(z, points),
                               obs=[(c.center.copy(), c.offsets.copy()) for c in contacts], seen=seen))
            a, _, _ = control(z, contacts, env)
            execute(env, a)
            z = env.robot.state.ravel().copy()
            trail.append(z[:2].copy())
            if np.linalg.norm(z[:2] - route[-1]) <= cfg.tolerance:
                break
    finally:
        env.close(0)
    trail = np.asarray(trail)
    ranges = [np.linalg.norm(f['points'] - f['x'][:2], axis=1).min() if len(f['points']) else np.inf for f in frames]
    close = int(np.argmin(ranges))
    picks = sorted({0, close // 2, close, len(frames) - 1})
    fig, axes = plt.subplots(1, len(picks), figsize=(4.4 * len(picks), 4.8))
    if len(picks) == 1:
        axes = [axes]
    for ax, i in zip(axes, picks):
        f = frames[i]
        ax.plot(trail[:, 0], trail[:, 1], color='#137D77', lw=1.2, label='本船轨迹')
        ax.plot(route[:, 0], route[:, 1], color='#8AA0A8', lw=1, ls='--', label='航线')
        own = hull(f['x'], cfg)
        ax.add_patch(Polygon(own, closed=True, fc='#137D77', ec='#0E4F4B', alpha=0.9, label='本船'))
        for center, offsets in f['obs']:
            ax.add_patch(Polygon(center + offsets, closed=True, fc='#F4D2C6', ec='#C95836', lw=1.2, label='真实船形'))
        pts = f['points']
        if len(pts):
            for p in pts:
                ax.plot([f['x'][0], p[0]], [f['x'][1], p[1]], color='#E36A4A', lw=0.4, alpha=0.35)
            ax.scatter(pts[:, 0], pts[:, 1], s=12, c='#C95836', zorder=5, label='雷达命中点')
        focus = [own]
        focus += [center + offsets for center, offsets in f['obs']]
        if len(pts):
            focus.append(pts)
        blob = np.vstack(focus)
        pad = 4.
        ax.set_xlim(blob[:, 0].min() - pad, blob[:, 0].max() + pad)
        ax.set_ylim(blob[:, 1].min() - pad, blob[:, 1].max() + pad)
        ax.set_title(f't = {i * cfg.dt:.1f} s，命中 {len(pts)} 点')
        ax.set_aspect('equal')
        ax.set_xlabel('东向 / m')
        ax.grid(True, lw=0.3, alpha=0.4)
    axes[0].set_ylabel('北向 / m')
    handles, labels = axes[0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    fig.legend(uniq.values(), uniq.keys(), loc='lower center', ncol=5, frameon=False)
    fig.suptitle('对遇场景：雷达只打到可见表面，浅色轮廓是真实船形')
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    out = HERE / 'media' / 'lidar_head.png'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=140)
    print(out)
    print('frames', len(frames), 'closest', close, 'hits', [len(frames[i]['points']) for i in picks])

if __name__ == '__main__':
    main()
