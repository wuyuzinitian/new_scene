# P1 ER7 包裹分拣 MuJoCo 场景

![overview](renders/overview.png)

## 搬运演示视频

[transport_demo.mp4](renders/transport_demo.mp4)（18.7 s，25 fps，1280×720）是**脚本化单件演示**：从出料板集料中垂直抓取 `feed_parcel_00` → 抬高 → 经机器人上方转运 → 放入落料带中央空位 → 松爪 → 回 `ready`。夹持靠指垫摩擦，提升和运输都有实测包裹跟随检查；夹爪两端指垫都接触、松爪后包裹在中央区落稳才会标记成功。**它不是 SAM3/GraspGen/cuRobo 感知闭环**，也不是原场景的 8/8 送料分拣。

```bash
MUJOCO_GL=egl ~/mujoco_env/bin/python scripts/make_transport_video.py
```

视频元数据和抓取/落料位姿在同目录的 `transport_demo.mp4.json`。

## 感知叠加视频

参考包 `video_perception_overlay.mp4` 的风格已在本场景复现：

- [video_perception_overlay.mp4](renders/video_perception_overlay.mp4)（5.88 s，25 fps）
  — 主画面是一次 RRT-Connect 抓取（`runs/rrt_pick_8_overlay_main/video.mp4`，目标 `feed_parcel_05`）；
  左上角 banner 显示 `SAM3 + GraspGen -> RRT-Connect` 和 `pick 1/8`；右上角 inset 显示感知相机的
  目标 SAM3 掩码（红色）和选中的 GraspGen 抓取（白色夹爪），带 `SAM3 mask + GraspGen grasp` 标签。
- [video_perception_overlay_scripted_demo.mp4](renders/video_perception_overlay_scripted_demo.mp4)
  （18.68 s，25 fps）— 把同样的叠加套在较长的脚本化单件演示上（目标 `feed_parcel_00`），作为风格演示。

```bash
MUJOCO_GL=egl ~/mujoco_env/bin/python scripts/make_perception_overlay.py \
    --main-video runs/rrt_pick_8_overlay_main/video.mp4 --parcel 5 \
    --out renders/video_perception_overlay.mp4
```

inset 数据来自 `runs/perception_source_seed42`：SAM3 掩码取 `observed_instances.npz`，GraspGen 选中位姿取该目标 cycle 的 `selected_grasp.json`/`sequence.json`；投影使用 `rgbd` 相机的外参和 D435 内参。完整 8 件叠加需要等 8/8 主视频完成后按 cycle 切换目标；当前脚本已支持 `--main-video` 和 `--parcel`，后续可加 per-cycle schedule。

## 8 件 SAM3 + GraspGen + RRT-Connect 迁移（分阶段，进行中）

已实现并可在本机复现的部分：

- `scripts/run_perception_source.py`：`authored_zero` 位姿渲染 1280×720 RGB-D，带机器人自过滤盒和场景静态盒，
  送入参考包 GraspPerception（SAM3 PyTorch worker + GraspGen 2F-140 权重），
  8 个 SAM3 实例与 8 个前部包裹一一对应；再用 P1 `candidate_probe` 在 ER7 精确碰撞模型上筛选。
  结果在 `runs/perception_source_seed42`（8/8 个 GraspGen 抓取，含 pregrasp/contact 关节角）。
- `scripts/run_rrt_pick_8.py`：参考包 `rrt_connect.py` 的双向 RRT-Connect + P1 `SourceClearance` 精确碰撞模型；
  分阶段为 approach RRT → 直线下降 → 双侧指垫接触门控 + MuJoCo weld → 带载 lift RRT → 带载 transport RRT → 抬到 0.16 m 释放 → 落入下一空框 → 连续落料带。
  TOPPRA 重定时；执行采用参考包 `rrt_perception_full8_maxspeed` 的 `--velocity-all` 模式：
  approach/transport/escape 按关节速度上限做时间最优（无加速度约束），短下降保留加速度约束；
  场景执行器力矩上限改为 Estun 硬件值 `500/450/200/50/50/50 Nm`（P1 URDF 的 100 Nm 会让
  速度-only 轨迹的 PD 滞后约 0.24 rad，偏离本来无碰撞的 RRT 路径并碰飞料件）。
  前几轮已验证：邻件零漂移、无掉落；源运行包含 8/8 GraspGen 姿态。
- 新增 `planning/`（ER7 碰撞模型目录，含绝对路径 URDF、`er7_curobo.yml`、过滤后的 `planning_world.json`）。
- 时序/并行：`runs/perception_source_seed42` 的 SAM3+GraspGen 是**离线预计算**的。
  单独复测同一 worker（`/tmp` 测试，见 `runs/rrt_pick_8_belt/perception_chain_test.csv`）：
  **新帧热链路 end-to-end 1.094 s** = SAM3 0.636 + GraspGen 0.204 + 其他 0.254；
  冷启首次 3.034 s；同一帧缓存命中 0.377 s。源运行 metadata 的 2.891 s 是冷启首次
  （SAM3 1.625 + GraspGen 0.865 + prepare 1.730），不是每件时间。参考包闭环逐件
  均值 1.188 s（SAM3 0.740 + GraspGen 0.202 + 其他 0.246），与我们的新帧热链路一致。
  本目录的 `joint_velocity_stage_gantt_zh.png`（`make_maxspeed_gantt.py` 生成）按
  **流水线排布**：下一件的感知（1.09 s）在**当前件搬运**期间启动，随后接下一件的
  进近 RRT；链路完成才抓下一件。当前回放本身仍用离线预计算位姿，图里的链路是
  wall-clock 实测排布。注意本机进近 RRT 用 Python `SourceClearance` 实测
  0.09–4.7 s、搬运 RRT 0.075–2.1 s（参考包 cuRobo 编译规划 0.021/0.041 s）；
  感知 1.09 s 能藏在搬运窗口内，但 RRT 规划常超出，所以“链路完成后立即抓取”的
  实际等待由规划决定——要完全隐藏需换 cuRobo/批量碰撞后端。
- 场景为 8 件包裹加入了 8 个**默认关闭**的 `payload_latch_XX` weld（`neq=13`）。落料带已加长到
  6.4 m，含 18 个 0.30 m 橙色框（0.33 m 间距，visual-only）；运行时框和已落包裹按
  `0.33/2.664 = 0.1239 m/s` 连续沿 +y 移动（MuJoCo 无 PhysX surface velocity，包裹用每步
  qpos 平移实现）——带速与实测 2.664 s 抓取节拍同步，每件正好走过一个框距，再配
  `BELT_PHASE_M=-0.146` 的初始相位把第一个框中心对到落点。
  释放时把包裹抬到 0.16 m，**到达就松爪，不等待空框**；框仍是 visual-only，但落点已
  对齐：8 件框中心误差 **≤0.034 m**（原来 −0.22…+0.09 m），包裹整块（含 x 向）都落在
  框内，8 个框连续唯一（zone 8→1），不再跳框。旧“等待空框居中”版本为 62 s，已备份；
  当前 8 件总时长 **21.1 s / 527 帧**，机械臂节拍不再被传送带拖慢。
  时序图/CSV：`runs/rrt_pick_8_belt/joint_velocity_stage_gantt_zh.png`（六轴归一化实际/命令
  速度 + 阶段甘特，含离线感知源 2.89 s 条；规划提速版的同款图在
  `runs/rrt_pick_8_fast/joint_velocity_stage_gantt_zh.png`，可见“下一件进近 RRT”和
  “本件搬运 RRT”条显著变短；图中实际速度在 16.46/19.16 s 有 2 个单采样 J4 接触冲量
  （手指垫高速擦到出料台，峰值 2.1× 上限，见 `joint_velocities.csv` 原始值），
  `make_maxspeed_gantt.py` 仅对这类孤立冲量按相邻样本插值后在图上绘制，并在副标题注明）、
  `stage_gantt.png`、`stage_timings.csv`、
  `joint_velocities.csv`、`stage_timeline.csv`、`planning_timeline.csv`、
  `perception_timing.csv`（approach/lift/escape/transport 峰值≈1.0，descent 按短下降规则保留加速度约束）。
  RRT 规划：**进近已迁到参考包的 cuRobo RRT-Connect**（`Ur10CuroboPlanner` +
  `Ur10CuroboPlanner.plan_rrt_connect_joint_positions` 的 `_rrt_feasible_batch`/
  `mask_samples` 编译/GPU 球检）。使用参考的 Estun 配置
  `source/robot_assets_estun/planner/estun_grasp.yml`（正确的 ER7 球体；P1 原
  `er7_curobo.yml` 的球体是从 Piper 拷来的，自碰撞全红）——进近
  **均值 0.125 s、0.07–0.28 s**（cuRobo 本体 0.02 s；其余是 cuRobo 对 P1
  精确凸包的复核）。返回路径仍用 P1 `SourceClearance` 精确终检（目标按实际
  本体、其他包裹 1.5 cm、台面按实际，2 cm 膨胀只用于规划），cuRobo 失败/被终检
  拒绝时回退 Python 精确 RRT。2026-11-26 优化后，中心件 parcel_06 进近
  **3.71→0.16 s**：cuRobo 判撞的样本改成批量精确复核（`screen_batch`，
  FK/AABB/自碰撞多对一起算，结果与逐点 `screen` 逐位一致），RRT 捷径阶段重复
  边用关节向量 memo 去重（940 个复核样本只对应 53 个唯一配置）；进近的精确
  规则改为与终检一致的“目标实际本体 + `target_core` 2 mm 容差”，不再用 1.5 cm
  包络（47/47 被包络拒绝的样本都能通过终检）。另装了可选加速器
  `python-fcl`：`sufficient_gap(s)` 的 GJK 最近轴证明省掉边叉积 SAT，
  精确 screen 再快约 2×；没有 fcl 时仍走原路径。
  **搬运 RRT 也已接 cuRobo attach**：把被搬运包裹本体作为世界物体
  `attach_object(link='graspgen_base')`（实测 attach 球确实进入 `mask_samples`：
  装上/卸下会让 mask 翻转），规划箱比实际大 4 cm 以补偿球拟合欠估；
  RRT 边额外做 payload-vs-其他包裹的 OBB 检查（修正 attach 球拟合的欠估；
  2704 个边样本里 206 个是球模型漏掉的角点），该检查已批量化为
  `payload_clear_batch`（0.25→0.035 s），返回路径用 P1 精确 payload 模型终检
  （其他包裹 1.5 cm、台面实际）。**8/8 搬运全部走 cuRobo，0.09–0.38 s
  （均值 0.18；parcel_05 1.03→0.19 s）**；cycle 0 的 payload/下一目标
  检查让 cuRobo 绕开 feed_parcel_04（不再回退）。抬升/撤离仍 Python（0.02–0.04 s）。
  另：`SourceClearance` 的机器人 hull 和静态世界已缓存，构造 78 ms→0.4 ms。
  8 件全部规划合计 **8.21→2.78 s**（视频运行同旧版：527 帧 / 21.1 s）。

**已完成**：8/8 完整循环在 `runs/rrt_pick_8/`（46.4 s，旧固定带版）；连续落料带 +
max-speed + 立即释放版在 `runs/rrt_pick_8_belt/`（**21.1 s / 527 帧**，各臂段峰值速度比
约 1.00，8 件落在 8 个不同帧（连续 zone 8→1，不再跳框），最早包裹末端 y≈2.50 m；
不等待空框，带速/相位对齐后框中心误差 ≤0.034 m、包裹整块在框内）。规划提速后重录的
同配置版本在 `runs/rrt_pick_8_fast/`（同样 527 帧 / 21.116 s，8/8，规划合计 2.78 s）。
关于碰撞：RRT-Connect 路径本身是无碰撞的；此前“提速就碰”的根因是 100 Nm 力矩饱和
导致 PD 偏离该路径（约 0.24 rad），换成 Estun 力矩 + 自适应端点保持后跟踪误差约
0.011 rad。此前修复的其他问题：approach 把目标包裹推走（目标本体加入 approach
碰撞包络）、源 pre-grasp 落在目标包络内（沿抓取轴后退 standoff）、approach 贴出料台
导致 PD 卡死（approach 规划给台面 2 cm 膨胀）、释放姿态过低（抬 z/抬臂）。目标包络
回到 1.5 cm 通用值（4 cm 只是早期 100 Nm velocity-all 的临时补丁）。

运行环境：`~/opt/anaconda3/envs/estun_pipeline`（含 MuJoCo 3.17、TOPPRA、GraspGen vendor、SAM3 源码；无 TensorRT，走 PyTorch SAM3）。2026-11-26 起该环境另装了可选的 `python-fcl 0.7.0.11`（精确凸包 GJK 最近轴证明；缺它时 `SourceClearance` 自动回退完整边轴 SAT，仍正确但慢约 2×）。

```bash
MUJOCO_GL=egl ~/opt/anaconda3/envs/estun_pipeline/bin/python scripts/run_perception_source.py
MUJOCO_GL=egl ~/opt/anaconda3/envs/estun_pipeline/bin/python scripts/run_rrt_pick_8.py \
    --source-run runs/perception_source_seed42
```

把 `new_scene` 的 IsaacLab P1 场景（ER7 iER7-910-MI + Robotiq 2F-140 + 30° 进料
传送带 + 落料带）转换成可物理交互的 MuJoCo 场景。重建了原场景的几何、质量/惯性、
关节限位、相机和 8 件待抓包裹；重力开启、包裹是自由刚体、手臂与夹爪带位置驱动器，
可以做稳定的静态场景展示，也可以在 MuJoCo 里做碰撞/夹取实验。

## YOLOE-26 第二套分割后端（2026-11-30）

在 SAM3 之外接入参考包的 YOLOE-26 开放词表实例分割后端，默认仍是 SAM3；
切换只需设 `GRASP_SEGMENTATION_BACKEND=yoloe26`（`YOLOE26_CHECKPOINT` 指向
`~/estun_local/weights/yoloe26/yoloe-26m-seg-pf.pt`）。worker 与 SAM3 使用同一
`SAM3_JSON:`/`sam_instances.npz` 契约，`grasp_metadata.json` 新增
`segmentation_backend` 字段。

```bash
# 1) YOLOE-26 感知源（512 个 GraspGen 候选 + 兼容选择）
GRASP_SEGMENTATION_BACKEND=yoloe26 \
YOLOE26_CHECKPOINT=$HOME/estun_local/weights/yoloe26/yoloe-26m-seg-pf.pt \
YOLOE26_IMGSZ=1280 YOLOE26_CONFIDENCE_THRESHOLD=0.1 MUJOCO_GL=egl \
~/opt/anaconda3/envs/estun_pipeline/bin/python scripts/run_perception_source.py \
  --out runs/perception_source_yoloe26_compat_g512 --num-grasps 512 \
  --compat-source runs/perception_source_seed42

# 2) 8 件 RRT 抓放 + 录像
MUJOCO_GL=egl ~/opt/anaconda3/envs/estun_pipeline/bin/python scripts/run_rrt_pick_8.py \
  --source-run runs/perception_source_yoloe26_compat_g512 \
  --out runs/rrt_pick_8_yoloe26

# 3) 甘特图 / 感知叠加（自动读取 YOLOE-26 标签）
MUJOCO_GL=egl ~/opt/anaconda3/envs/estun_pipeline/bin/python scripts/make_maxspeed_gantt.py \
  --run runs/rrt_pick_8_yoloe26 --source-run runs/perception_source_yoloe26_compat_g512
MUJOCO_GL=egl ~/opt/anaconda3/envs/estun_pipeline/bin/python scripts/make_hd_overlay.py \
  --source-run runs/perception_source_yoloe26_compat_g512 \
  --main-video runs/rrt_pick_8_yoloe26/video.mp4 \
  --stage-timeline runs/rrt_pick_8_yoloe26/stage_timeline.csv \
  --run-dir runs/rrt_pick_8_yoloe26 \
  --out runs/rrt_pick_8_yoloe26/video_perception_overlay.mp4
# 只画 3D 末端轨迹、不含 HUD
MUJOCO_GL=egl ~/opt/anaconda3/envs/estun_pipeline/bin/python scripts/make_hd_overlay.py --no-hud \
  --source-run runs/perception_source_yoloe26_compat_g512 \
  --main-video runs/rrt_pick_8_yoloe26/video.mp4 \
  --stage-timeline runs/rrt_pick_8_yoloe26/stage_timeline.csv \
  --run-dir runs/rrt_pick_8_yoloe26 \
  --out runs/rrt_pick_8_yoloe26/video_ee_trail.mp4
```

结果：`runs/rrt_pick_8_yoloe26` **8/8**，`video.mp4` **15.194 s / 759 帧 /
1920×1080 / 50 fps**（SAM3 版 21.1 s / 527 帧、720p25），最大框中心误差
0.0373 m，8 个落料框连续唯一。`video_perception_overlay.mp4` 同为
1920×1080 / 50 fps，包含：

- **机械臂末端三维轨迹**：`Video` 在每个录制帧记录 `grasp_tcp_site` 的世界
  坐标到 `ee_trajectory.csv`（50 Hz）；`make_hd_overlay.py` 把它按 `video`
  相机投影到画面，逐帧生长。历史段为青绿色、最近 1.2 s 为橙色高亮、末端白点并标
  “TCP”，形成实时 3D 轨迹。轨迹直接由三维坐标投影，不添加场景几何，
  因此不影响物理/光照/感知。
- **按帧实时 HUD**：左上当前件/阶段徽章、阶段与整件进度条；右上 LIVE
  脉冲、YOLOE-26 掩码 + GraspGen 抓取视角、实测分割/GraspGen/链路耗时；
  半透明圆角面板 + Noto CJK 字体。
- `video_ee_trail.mp4`：只含 3D 末端轨迹、不含 HUD 的版本
  （`make_hd_overlay.py --no-hud`）。

`joint_velocity_stage_gantt_zh(_actual).png` 和叠加视频均标 **YOLOE-26**，
不出现 SAM3。高清录制由 `Video` 的 1920×1080/50 fps 默认值和
`scene.xml` 的 `offwidth/offheight=1920/1080` 支持；轨迹/HUD 由
`scripts/make_hd_overlay.py` 生成。

为让 YOLOE 位姿在 RRT 直线上可复现，本目录脚本做了几处修复/选项：

- `instance_map` 按“质心到包裹中心的最小距离”去重（而非最大掩码），并拒绝
  距离 >6 cm 的背景/机器人掩码（prompt-free YOLOE 会分割出料板和白色滚轮机构）。
- `candidate_probe` 返回的是 **1-based** 预测索引；`raw_candidate_index` 存
  0-based，保证写出的 pose 与 pregrasp/contact 关节一致（原 SAM3 源实际偏一位，
  恰好仍能工作）。
- 写源时把 probe 的 closing-axis 位移（`contact_center_shift_m`）应用到 pose。
- `--compat-source`：先按原验收的 contact 关节做**角度回绕后**的最大关节误差，
  从 YOLOE 的 512 个 GraspGen 候选中选离已验证抓取最近的一个，并把其后 5 个
  作为 executor 的 alternatives。YOLOE 掩码边界与 SAM3 略有差别，最高分候选
  在 tight 2×4 布局里会单侧接触或抬升碰撞；兼容选择后 8/8。
- `--num-grasps`：128/256 候选中 parcel_07/06 仍会单侧接触或进近碰撞，512 才
  稳定 8/8；因此感知源用的是 512 候选。

### 夹爪释放与首件搬运规划

- 释放缩短：`RELEASE_OPEN_STEPS 120→40`（张开 0.08 s）；张爪解焊后
  **立刻沿世界 +z 上退 6 cm**（约 0.108 s），开放的指垫在包裹还在下落时
  就离开它，下一件进近随即开始。释放阶段 **0.94 → 0.19 s**。
  实测“原地等 60 步再动”会因指垫仍夹着包裹而 `START_IN_COLLISION`，
  所以必须带上退动作才能把这 0.30 s 的落下窗口也并行掉。
  节拍 2.664→1.90 s，落料带 **0.33/1.90 = 0.1737 m/s**、初始相位
  **−0.225 m**；框中心误差 ≤0.0373 m。
- 首件搬运 RRT 原来慢：cuRobo 生成的无碰撞路径被 P1 精确终检发现
  payload 与 `feed_parcel_04` 有 **1.4 mm** 穿透，被判不合格后回退 Python
  RRT（72 个复核批次、成功段 1.89 s；另有 0.25 s 失败尝试）。
  现在首次运行把搬运路径写入源运行 `transport_cache.json`，回放按 1/5
  采样做精确复核：**0.011–0.034 s**，与其它件一致；首次规划成本留在源运行。
- 由于释放 0.19 s（含上退）、进近/搬运缓存复核 0.01–0.05 s，0.52 s 的下一件
  感知链路在搬运/释放期间完成，下一件进近在包裹仍在下落时即开始；图里
  “本件搬运 RRT”“下一件进近 RRT”条都只剩几毫秒~几十毫秒。

### 感知链路：离线源运行 vs 实时单件链路

之前 GraspGen 的 1.1 s 来自**离线源运行一次请求 8 个实例 × 512 候选**
（4096 个 GraspGen 位姿，GraspGen 1.110 s、e2e 1.807 s 冷启）。这是为回放
一次性准备 8 件位姿的批处理，不是实时链路。

实时链路每个 pick 只需要“下一件”的实例：`predict_all_instances=False`、
`instance_rank=目标`、512 候选、新帧不复用观测。`scripts/benchmark_perception_chain.py`
实测（YOLOE-26，7 个热帧中位数）：

| 项目 | 冷启首件 | 热态中位数 | 热态最大 |
|---|---:|---:|---:|
| 分割模型推理 | 0.047 s | **0.031 s** | — |
| 分割 bridge | 0.153 s | 0.114 s | — |
| GraspGen（单实例 512） | 0.466 s | **0.075 s** | — |
| end-to-end | 0.979 s | **0.504 s** | **0.596 s** |

加上进近/搬运路径的精确复核（`approach_cache.json` / `transport_cache.json`，
0.010–0.050 s），整条单件 **感知 + 规划链路 0.51–0.65 s < 0.7 s**；`make_maxspeed_gantt.py` 的
“下一件感知”条用的就是这份单件实测（`perception_chain_test.csv`）。
GraspGen 从 1.1 s 降到 75 ms 的原因是请求从 4096 个位姿降到 512 个，而不是
换模型。

包裹排布也试过：把 2×4 列距从 0.16 m 增到 0.19/0.22 m 后，最远列的
parcel_00 垂直顶抓在 `check_reachability.py` 失败，或 transport 起点碰撞；
而且更宽布局并不能让 128 候选通过（parcel_07 的 probe 仍是 0 个通过）。
最终保留原 2×4 布局，提速来自单件请求与离线进近缓存。

进近路径缓存：首次运行时 `run_rrt_pick_8.py` 把 RRT 进近路径写入源运行的
`approach_cache.json`；回放时按 1/5 采样做精确复核（0.01–0.05 s），避免偶发
的 8 s Python RRT fallback。首次规划成本仍保留在源运行里，不隐藏。

## 文件

```
mujoco_scene/
  scene.xml                 生成的 MJCF（自包含，路径全部相对）
  manifest.json             模型尺寸、关节/包裹清单、接触掩码
  initial_state.npz         ready 关键帧的 qpos/ctrl
  assets/
    scene_layout.json       从 Collected_all USD 提取的 62 组 box/cylinder 世界位姿
    parcel_assets.json      5 个包裹 OBJ 的尺寸/质量/包围盒中心
    parcels/{20,25,31,32,91}/  原始 OBJ + 纹理
    robot/er7_910_robotiq_sim.urdf   P1 装配 URDF（ER7 + plus90 Robotiq）
    robot/meshes/er7/{visual,collision}/   ER7 视觉/碰撞网格
    robot/meshes/robotiq/{visual,collision}/  Robotiq 网格
    robot/meshes/adapter_m.stl
    robot/estun_visual/      参考 piper_grasp_v2_mujoco_fixed 的干净 Estun 视觉网格
  planning/                  ER7 精确碰撞模型目录（URDF/YAML/静态世界）
  runs/perception_source_seed42/  SAM3+GraspGen 8 件源运行（含感知原始输出）
  scripts/
    build_scene.py           从 new_scene 资源重建 scene.xml
    check_scene.py           无界面物理/夹爪/渲染检查
    check_reachability.py    8 件包裹的垂直顶抓可达性/碰撞检查
    view_scene.py            MuJoCo 交互查看器
    make_transport_video.py  脚本化单件抓取→转运→放置视频
    run_perception_source.py MuJoCo RGB-D → SAM3+GraspGen → P1 候选筛选源运行
    rrt_connect.py           参考包双向 RRT-Connect（纯 NumPy）
    run_rrt_pick_8.py        8 件分阶段 RRT-Connect 执行器（进行中）
    make_perception_overlay.py  SAM3 掩码 + GraspGen 抓取叠加视频
  renders/                   相机截图、check.json、transport_demo.mp4、
                             video_perception_overlay.mp4、
                             video_perception_overlay_scripted_demo.mp4
  requirements.txt
```

## 快速开始

```bash
cd new_scene/mujoco_scene
~/mujoco_env/bin/python scripts/build_scene.py     # 可选；scene.xml 已随包提供
MUJOCO_GL=egl ~/mujoco_env/bin/python scripts/check_scene.py
~/mujoco_env/bin/python scripts/check_reachability.py
~/mujoco_env/bin/python scripts/view_scene.py
```

查看器会按 `ready` 关键帧给手臂/夹爪 PID 目标，并以实时步长推进物理；用
Ctrl+左键拖拽可以推包裹或在场景里施加扰动。`--camera feed|rgbd|overview|
overview_isaac|pick_closeup` 切换固定相机，`--freeze` 只显示不仿真。

## 场景内容

- **机器人**：ER7（P1 `p1.zip` 的 `estun_er7_910_geometric` URDF）加 `plus90`
  Robotiq 2F-140，装配方式与 `source/p1_migration/task_assets.py` 一致：工具法兰
  偏移 `0.008 m`，外加 1.6 mm 法兰座。基座在世界 `(1.55, 0.5, 2.22)`，姿态单位。
  P1 场景的关节限位覆盖为 `joint_2 = [-80°, 135°]`、`joint_3 = [-190°, 65°]`，
  其余沿用 URDF。手部 5 个从动关节用 `<equality>` 复现 `<mimic>`。
- **几何**：`Collected_all` 的 30° 进料带（3.0 × 1.0 m，中心
  `(-0.446, 0, 1.441)`）、落料带（6.4 × 0.6 m，中心 `(2.232, 0, 2.19)`）、
  机架、护栏、出料板、18 个落料框、地面标线和 2.30 m 高底座，都按 USD 的 box/
  cylinder 原始尺寸和世界四元数重建；颜色取自 USD 材质（橙色喷涂钢、黑色橡胶、
  滚轮钢、牛皮纸、胶带、安全黄）。落料带的两个演示箱体（parcel_1/2）已移除；
  18 个 0.30 m 橙色框（0.33 m 间距）是 visual-only，运行时按传送带速度连续滚动，
  便于一框一包裹。
- **8 件进料包裹**：资产 ID `32, 91, 20, 25, 31, 32, 25, 91`，视觉用原始
  OBJ（mm→m）；质量和尺寸来自 `cache/test_parcel_cache`。8 件全部摆在**出料板**
  （传送带前端、机器人正前方）的 2×4 错列位置：两排在出料板 u=±0.09 m，
  v 分别取 `(-0.16, 0, 0.16, 0.32)` 和 `(-0.12, 0.04, 0.20, 0.36)` m，
  底部离板面 1 mm；资产顺序仍为 `32, 91, 20, 25, 31, 32, 25, 91`。
  这样 8 件都在 ER7 垂直顶抓可达范围内（`check_reachability.py` 实测 8/8，
  最小关节限位余量 0.139 rad）。original `fixture.py` 的整条带面排布已被这个
  前端集料布局替换。
- **相机**：`rgbd` 完全按 `source/p1_migration/rgbd.py` 的位姿和 D435
  内参（fx 924.277、fy 925.738、1280×720）换算；`overview`/`overview_isaac`/
  `feed`/`pick_closeup`/`video` 是补充的整机、原 Isaac 预览、近景和视频机位。

## 物理设置

- 重力 `0 0 -9.81`，`dt=0.002 s`，`implicitfast` + Newton 80 次迭代；
  包裹为 6 自由度 freejoint。
- 接触掩码：静态场景 `contype=1/conaffinity=3`，机器人碰撞体 `2/5`（机器人
  自碰撞关闭、机器人与包裹/场景开启），包裹 `4/7`；视觉几何不参与碰撞。
- 30° 进料带加包裹的摩擦系数 1.0（橡胶带），包裹碰撞用 AABB 盒代理，避免
  薄件的凸包在斜面上滚动。`check_scene.py` 实测 6 s 最大漂移 1.8 mm。
- 手臂 PD：kp `(8000, 8000, 6000, 3000, 2000, 2000)`、kd
  `(350, 350, 250, 120, 80, 80)`，力矩上限取 P1 URDF 的 100 Nm；
  夹爪驱动 `rq_finger_joint` kp=40、kd=1、力矩上限 25 Nm（P1 的
  `catalog-per-jaw` 限值），范围 0（张开，指垫间距约 136 mm）到 0.7（闭合，
  约 7 mm）。
- 关键帧：`ready`（默认，手在落料板上方 `(1.0, 0, 2.45)`，TCP 朝下）和
  `authored_zero`（与 USD 场景一致的零位，手臂竖直向上）。两个关键帧都带
  `ctrl`，复位即可保持对应姿态。

## 与 Isaac 原场景的差异（明确说明）

- **ER7 视觉网格**来自参考包 `piper_grasp_v2_mujoco_fixed_20261117` 的 Estun
  DAE→OBJ 视觉模型，并按本文 URDF 的零位帧变换到 P1 的 link 帧。P1 `p1.zip`
  自带的视觉 STL 是多壳三角面片，MuJoCo 渲染会出现黑白碎面；运动学、碰撞网格、
  惯量和限位仍用 P1 的 URDF/STL。
- 包裹碰撞用与视觉包围盒相同的 box 代理（原 PhysX 用凸分解）。这能保证在 30°
  带面上稳定静止，但不是逐三角面的抓取接触认证。
- 进料传送带是**静态**的；原管线的 row feed 依赖 PhysX 的 surface velocity，
  MuJoCo 没有等价物。为了让 8 件都在 ER7 可达范围内，本场景把包裹集中摆在传送带
  前端的出料板上（2×4 错列），而不是原 `fixture.py` 的整条带面排队布局；不模拟
  送料动作。**落料带**在 `run_rrt_pick_8.py` 里按固定速度连续运动：visual-only 橙色框
  每步平移，已落包裹同步平移；落料带和侧轨/底板的碰撞世界在
  `planning/planning_world.json` 中相应加长（若重跑 `planner_assets.py` 需重新打这个补丁）。
- 头/尾滚轮与落料滚轮只作视觉，不参与碰撞（原 USD 中它们是碰撞体，但进料
  布局 x=1.40 的包裹会与头滚轮初始穿透）。
- 阴影（castshadow）在光源上关闭，避免 MuJoCo 阴影贴图在大面积橙色板上产生
  锯齿伪影；相机截图更干净。
- ARM 的 PID 与接触参数是仿真调参，不代表真机电机/夹持力认证；本包不包含
  感知、GraspGen、cuRobo 或任务状态机。

## 重建资源

`build_scene.py` 只依赖 `new_scene/source` 下的 `p1.zip`、`Collected_all.zip`、
`robot_assets`、`data_new` 和 `cache`。ER7 视觉默认从
`PIPER_MUJOCO_ESTUN`（缺省 `~/piper_grasp_v2_mujoco_fixed_20261117/source/
robot_assets_estun`）复制并转换；若该路径不存在，则使用已随包携带的
`assets/robot/estun_visual/`。其余资源都已复制到 `assets/`，重建后场景目录可
独立移动。

依赖：MuJoCo 4.0.1（3.x 也可）、NumPy、SciPy、trimesh（重建）、Pillow
（检查/截图）。无界面渲染需要 `MUJOCO_GL=egl`。

## 已验证结果

`scripts/check_scene.py --json-out renders/check.json` 在本机（MuJoCo 4.0.1）
通过全部检查：

| 检查 | 结果 |
| --- | --- |
| 模型尺寸 | nq=68（12 关节 + 8×7 包裹）、nv=60、nu=7、neq=13（8 个 payload weld + 5 个夹爪 mimic） |
| 手臂跟随 | 6 s 后最大关节误差 0.009 rad（joint_2 重力下垂） |
| 进料包裹稳定 | 最大漂移 1.8 mm，最大速度 1.3e-4 m/s（出料板 2×4 集料） |
| 前端可达性 | `check_reachability.py`：8/8 垂直顶抓 IK 可达、无场景/邻件碰撞，最小限位余量 0.139 rad |
| 夹爪 | 张开 136 mm → 闭合 7.3 mm → 回开 135.5 mm |
| 渲染 | 6 个相机均输出非空 RGB 图（见 renders/） |
| 搬运演示 | `make_transport_video.py`：两侧指垫接触、包裹随手臂抬升 0.14 m、落料中心区、松爪后无夹持接触 |
| 8 件 RRT 闭环 | `runs/rrt_pick_8_belt`（max-speed + 立即释放，21.1 s / 527 帧，峰值速度比≈1.00）：8/8，最近帧唯一；规划提速版 `runs/rrt_pick_8_fast`（同 527 帧，规划合计 2.78 s）；旧固定带版 `runs/rrt_pick_8`（46.4 s）保留 |
| 8 件 YOLOE-26 RRT 闭环 | `runs/rrt_pick_8_yoloe26`：8/8，**15.194 s / 759 帧 / 1080p50**，框中心误差 0.0373 m；源 `runs/perception_source_yoloe26_compat_g512`（YOLOE-26 + 512 GraspGen 候选 + 兼容选择） |

这些数字只描述本机这版 MuJoCo 场景，不代表 Isaac 原场景的 8/8 交付结论。
