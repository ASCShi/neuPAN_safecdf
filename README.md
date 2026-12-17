# NeuPAN + Safe CDF

这个文件夹是从 `D:\CDF` 里**复制**出来的 NeuPAN + Safe CDF 船舶避碰程序。原来的 `ir_ship`、`NeuPAN-main`、`safe_control_density-main`、`ir-sim-main` 和 `ship_study` 都没有移动或改动。

它只跑一种方法：`SafeCDF`。规划器是 NeuPAN 的滚动时域凸 MPC，代价里加上 Safe CDF 的密度运输、分阶段净距、转弯圆和会遇方向偏好。仿真船和预测船用同一个双推进器三自由度离散模型。本船带一台激光雷达，避碰点来自扫描，不再沿已知轮廓取样。

## 输入：雷达点云

DUNE 和 CDF 的障碍输入现在是本船激光雷达打回来的点，不再把仿真里已知的完整轮廓每 0.2 m 采样一遍。射线被挡住就停，所以对方船的背面、岛礁的背面不会变成点。

会遇规则不是从这些点里猜出来的。雷达打中哪个物体，规则才使用仿真里该物体的真实中心、真实速度和完整外形。没打中的物体不参与会遇。净距日志同样用真实轮廓，只用来统计实际间隙，不送进规划器。

### 雷达怎么装上

`engine.py` 的 `write_world()` 在每张 IR-SIM 地图的本船 `sensors` 里写入一台 `lidar2d`：

- 安装位置是船中心，`offset` 为 `[0, 0, 0]`，射线从船中心发出。本船自己的船体不参与相交，所以不会扫到自己。
- 水平一圈，`angle_range` 为 `2π`，`number` 为 360，大约每 1° 一条射线。
- `range_min` 为 0，`range_max` 为 40 m。
- `noise` 为 false，距离和角度都不加噪声。
- `has_velocity` 为 true。某条射线打中一个物体时，IR-SIM 把该物体的平面速度记在这条射线上。这个速度来自仿真里的物体，不是用前后两帧点云估计的。

`environment()` 创建场景时，IR-SIM 会先做一次扫描。之后每次 `env.step()` 积分完本船和障碍，再按新的位置重扫。

### 一帧扫描怎么变成规划器的点

每个控制周期，`Pilot` 调用 `lidar_view()`：

1. 读取 `env.robot.lidar.get_scan()`。里面有每条射线的距离 `ranges`、是否有效 `valid`，以及世界坐标系下的速度 `velocity`。
2. 丢掉无效射线，也丢掉距离不小于 `range_max - 0.02` m 的射线。没打中任何东西的射线停在 40 m，不会变成障碍点。
3. 用该射线的名义角度把距离变成船体系的点。船头为 x，左舷为 y：`x = r cos θ`，`y = r sin θ`。这些点已经在当前艏向的坐标系里，后面不再按艏向转一次。
4. 把该射线记录的世界速度乘以当前艏向的旋转矩阵，得到船体系速度。同一个物体上的点共用这个物体的速度。
5. `get_lidar_detected_objects()` 给出这一帧至少有一条射线打中的物体名字。只有这些名字会留下，作为会遇用的轨迹。

远处的小船在 1° 分辨率下可能只有几条射线打中正面。靠近以后，可见表面的点数会明显增加。点的总数不超过 360，低于 DUNE 的 1024 点上限。

### 点云和会遇分别进哪里

`Pilot` 把船体系下的状态写成位置和艏向都是 0、速度仍是 `u, v, r`。然后调用 `neupan.ship`：

- `points` 的形状是 `(2, N)`，`velocities` 的形状也是 `(2, N)`。DUNE 用它们做点流：未来第 `k` 步的点等于当前点加上 `k · dt · 速度`。CDF 的净距和密度也用这团外推后的点，每个点的半径按 0 计算。
- `tracks` 只含本帧雷达打中的物体。每个轨迹仍带着仿真中的中心、速度和完整凸多边形，并转到当前艏向的坐标系。转弯圆和会遇半平面读的是这些轨迹。船一转向，已经记住的会遇方向会跟着转过同一个角度。

因此一次求解里，躲开表面靠雷达点，从哪一侧让船靠被打中物体的真实船位和船形。求解器输出的仍是左右推力，不是点云。

### 图

`media/lidar_head.png` 是对遇场景的四个时刻。青色是本船和轨迹，浅色多边形是对方的真实船形，红点和细线是当时的雷达命中。重新生成：

```text
python plot_lidar.py
```

## 它是什么

一次控制周期做这些事：

1. IR-SIM 用 `twin_vrx` 积分本船。障碍物按当前速度匀速外推。
2. 规划在当前艏向的局部坐标系里进行。输出是左、右推力，单位牛顿。
3. 会遇逻辑把运动目标分成追越、对遇、让路、直航或被追越，并记住已经选定的一侧。
4. 读取本船激光雷达。命中点沿该束射线对应的物体速度铺成未来 25 步的点流。
5. DUNE 网络把每个点映成矩形船体的潜距离系数。
6. NRMP 在标称轨迹上把船模线性化，拼上跟踪代价和 Safe CDF 软约束，用 CLARABEL 求解。
7. 最优推力再用非线性船模积回状态。这个 PAN 循环做 2 次。
8. 只执行第一步推力。仿真步长 0.2 s，然后重新规划。

模式名是 `tc_rules`。在代价里它对应 guarded：打开密度运输和内层净距，同时打开转弯圆和会遇半平面。NeuPAN 原来的“把距离松弛尽量推大”的奖励 `eta` 在这个模式里是 0，距离松弛固定在 0.5 m。0.5 m 以外的让船由 CDF、内层密度、转弯圆和会遇项完成。

## 船舶模型

状态是 `X = (x, y, ψ, u, v, r)`，控制是 `U = (T_port, T_starboard)`。公开位姿用 ENU，角度逆时针为正。积分前把 `y, ψ, v, r` 变号，变到右舷为正、右转艏摇为正的机动坐标系。每个 0.2 s 步先更新速度，再更新艏向，再更新位置：

```text
u+ = u + dt/380 * (400*v*r - 100*u - 150*|u|*u + TL + TR)
v+ = v + dt/400 * (-380*u*r - 100*v - 150*|v|*v)
r+ = r + dt/1430 * (-20*u*v - 980*r - 950*|r|*r + 1.25*(TL - TR))
ψ+ = ψ + dt * r+
x+ = x + dt * (u+ cos ψ+ - v+ sin ψ+)
y+ = y + dt * (u+ sin ψ+ + v+ cos ψ+)
```

参数：`Mu = 380`，`Mv = 400`，`Mr = 1430`。推力范围 `[-500, 1000] N`。舵角不是控制量。船体在规划器和仿真里都是 `5 × 2.8 m` 矩形。初始前进速度 `1.6 m/s`，靠泊场景是 `1.15 m/s`。

预测用的线性模型是上面这个离散映射在当前 `(X, U)` 处的中心差分，每个规划周期重算。真正往前滚的轨迹始终用非线性欧拉式，仿真里的 `twin_vrx` 调用的是同一个 `advance()`。

时域 25 步，共 5 s。

## 求解器

凸问题用 CVXPY 写成，求解器是 **CLARABEL**：

- `warm_start=True`
- `tol_gap_rel=1e-6`，`tol_gap_abs=1e-6`，`tol_feas=1e-7`
- `max_iter=120`
- 状态不是 `optimal` 时这一步记为求解失败

这里没有使用原版 NeuPAN 的 `CvxpyLayer` / ECOS，也没有连接 `mpc_casadi.cpp` 或 ROS。

原版 NRMP 把同一个凸问题放进 `CvxpyLayer`，默认用 ECOS 求解。`diffcp` 可以对 ECOS 的解求梯度，训练时代价权重和 DUNE 输出才能穿过 MPC 反传。船用 `ShipNRMP` 只在每个控制周期求左右推力：DUNE 权重已经在 `checkpoint/ship.pth` 里，PAN 前向使用 `torch.no_grad()`，没有损失要送回求解器。因此 `construct_prob()` 之后直接调用 `problem.solve()`，不再包一层可微求解器。

船模也换了填参方式。状态是 6 维，控制是左右推力；`A, B, C`、船体净距和 CDF 系数每步用 NumPy 写进 CVXPY 参数。这些参数服务于当次推理。再接回 `CvxpyLayer` 只会恢复训练接口，不会改变求出来的推力。

ECOS 和 CLARABEL 都是内点法，解的仍是 NeuPAN 原来的 DPP 凸 MPC。ECOS 是 C 语言写的二阶锥求解器，配合 `CvxpyLayer` 用于边解边训练，热启动不稳定，问题病态时也更容易失败。CLARABEL 是 Rust 写的较新内点法，能处理的锥更多，数值上通常更稳，并且支持把上一次的解作为热启动。本目录用它做前向求解，容差见上面的列表。两边推力落在各自收敛容差内；差别是求解速度、失败率和能不能反传，不是船舶模型。

DUNE 本身是前向网络，不在 CLARABEL 里面训练。检查点 `checkpoint/ship.pth` 配合同目录的 `geometry.npy`。网络是逐点 MLP：输入船体坐标系中的障碍点（2 维），隐层宽 32，Linear、LayerNorm、Tanh 和 ReLU 交替，输出矩形四条边的非负对偶变量。加载时会核对几何是否仍是这艘 5 × 2.8 m 的船。

## Safe CDF 代价

跟踪项惩罚位置、艏向和速度相对参考航线的误差，以及相对配平推力、推力变化和左右推力差。靠泊末段会加大位置、艏向和停船的权重。

在此之上：

| 项 | 权重 | 含义 |
|---|---:|---|
| 软净距 | 180 | 船体间隙低于 0.5 m 时惩罚 |
| 内层密度 | 3 | 0.5 m 到 1.7 m 一带的 bump |
| CDF 运输残差 | 7 | 惩罚预测上密度上升 |
| 转弯圆 | 1.8 | 设计回转半径 `u / 0.4` 上的净距 |
| 会遇半平面 | 6 | 对遇偏右舷，交叉尽量过船尾，追越保持已选的一侧 |

密度是间隙 bump 除以到终点距离的 0.6 次势。运输残差是相邻两步密度之差，只惩罚变大的部分。这些都是软目标。

## 怎么启动

使用已经装好下列依赖的 Python 3.12。在 `D:\CDF\neupan_safecdf` 里执行：

```text
python -m pip install -r requirements.txt
python run.py --cases head --seeds 1 --workers 1
```

第一条命令只在当前环境还缺包装时需要。IR-SIM 2.12.1 的源码已经复制在本目录的 `irsim` 里，`engine.py` 会把它和 `neupan`、`density_utils` 放进 `sys.path`，不必再 `pip install` 这份仿真器。未安装 `ir-sim` 包时，复制来的 `irsim/version.py` 仍报告版本 `2.12.1`。

常用启动方式：

```text
python run.py
python run.py --cases berth slip overtake port_pass head cross islands --seeds 1 2 3 4 5 --workers 1
python run.py --cases overtake --seeds 1 --live
```

不加参数时，7 个场景、5 个横向偏移、只跑 `SafeCDF`，一共 35 组。`--workers 1` 在当前进程里顺序跑，便于看报错。大于 1 时用多进程。`--live` 打开 IR-SIM 窗口，这时请把 worker 设为 1。

场景：

| 名称 | 内容 |
|---|---|
| `berth` | 靠泊 |
| `slip` | 狭窄泊位 |
| `overtake` | 追越 |
| `port_pass` | 从左舷一侧通过 |
| `head` | 对遇 |
| `cross` | 交叉相遇 |
| `islands` | 多边形岛礁 |

默认种子 `1` 到 `5` 的横向偏移依次是 −0.32、0、+0.32、−0.16、+0.16 m。完成条件：航行场景 36 s 内到达终点 0.8 m 内；靠泊还要求位置、艏向和速度同时稳住 1 s。

终端每一行是一组结果：序号、名称、`success` / `collision` / `timeout` / `solver_failure`、最小净距、用时、终点误差、艏向误差、末速度。

输出写在 `runs/`：

- `runs/worlds/*.yaml`：当次生成的 IR-SIM 地图
- `runs/logs/SafeCDF_<场景>_<种子>.npz`：状态、推力、预测、净距
- `runs/trials.csv`：每组汇总
- `runs/config.json`：本次参数和船模配置

## 目录里有什么

这些都是复制件，给本文件夹单独运行用。

| 路径 | 来源 | 作用 |
|---|---|---|
| `run.py` | `ir_ship/benchmark.py` | 启动入口。生成带雷达的地图、调用规划器、写日志 |
| `engine.py` | `ir_ship/engine.py` | 注册 `twin_vrx`，把雷达命中点送给 `neupan.ship` |
| `plot_lidar.py` | 本目录 | 画出对遇过程中的雷达命中点 |
| `media/lidar_head.png` | `plot_lidar.py` | 对遇场景的雷达避碰图 |
| `neupan/` | `NeuPAN-main/neupan` | PAN、DUNE、NRMP，以及船舶版 `ship.py` |
| `density_utils/` | `safe_control_density-main/density_utils` | 船模、CDF 代价、会遇和障碍点云。只复制了这条链路用到的文件 |
| `irsim/` | `ir-sim-main/irsim` | IR-SIM 2.12.1 |
| `checkpoint/ship.pth` | `ship_study/ship.pth` | 5 × 2.8 m 船体的 DUNE 权重 |
| `checkpoint/geometry.npy` | `ship_study/geometry.npy` | 与权重对应的矩形 `G, h` |
| `licenses/` | 三个上游 LICENSE | GPL-3.0 与 MIT |

`engine.py` 和 `run.py` 相对原文件去掉了 RDA，检查点改到本目录 `checkpoint/`，默认结果目录是 `runs/`。规划时的障碍点改为船载 `lidar2d` 的命中点。船模和 CLARABEL 求解与原来的 SafeCDF 相同。

## 许可证

NeuPAN 与 Safe Control Density 的许可证在 `licenses/`。IR-SIM 是 MIT。使用这份复制代码时遵守对应许可证。
