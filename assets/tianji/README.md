# Tianji M6 右臂和 REVO3 右手

来源为本地 tianji_RAG_usd_urdf 仓库 TianjiRevo3 分支的 d134663514835ea755611667b1a7bdc72e7b17ef。原始资产和纹理的授权信息见上游 hand/README.md 和 hand/upstream/manifest.json。

- Isaac Lab 加载 [TianjiRevo3Right.usdc](usd/TianjiRevo3Right.usdc)。由 robot/optimized/usd/TianjiRevo3.usda 选择 Physics=physx、Inspection=mx_tips 后展开，删除左侧刚体、关节和材质，并按刚体整理显示网格。保留底座、中央支架、右臂、转接件和右手。运行时不需要挂载源仓库。
- 右手的 144 个优化碰撞体参与物理计算。140 个 MX 标记球仅表示表面采样点，保留局部坐标和 grasp:normal。拇指 56 点，其余每指 21 点。指尖观测和距离奖励采用各指的采样点质心。
- 场景将底座放在 (0, 0.65, 0.082) m，使脚轮落地。从上方看底盘绕自身竖轴顺时针旋转 90°，支架前方（局部 +X）沿世界 −Y 指向桌面中心。任务开启自碰撞，保留每个关节对相邻刚体的碰撞排除，沿用项目的机器人重力补偿。支架最高点离地 1.263 m，右臂肩部安装中心离地 1.203 m。默认掌心高 1.00 m，抬高模式为 1.06 m。
- 控制顺序见 [tianji.py](../../simtoolreal_shared/tianji.py)。重新生成工作空间时，从上游仓库的优化版 URDF 读取右臂运动链和关节限位。

## 默认工作范围

- 桌面中心在 (0, 0.08, 0.80) m。桌体厚 0.30 m，根节点高 0.65 m。训练时桌高随机变化 ±0.01 m。
- 默认训练从 [workspace.npz](workspace.npz) 查表采样。按右臂 7 轴完整关节限位生成 1,048,576 组 Sobol 样本，使用优化版 MuJoCo 碰撞几何、参考闭合手型、支架、地面和覆盖桌高扰动的桌体检查。去除自碰撞和场景碰撞后剩 128,841 组，在 2 cm 网格中占 94,751 格。没有额外限制手腕角度或抓取方向。
- 桌上起点要求工具平放。在 Z = 0.835 m 求抓取中心逆解，工具长轴水平，偏航及绕长轴的转角自由。每个工具按实际碰撞体外接框、桌边余量和可连接的抬升目标筛选起点。默认 1,200 个生成工具的起点并集约为 X −0.208 至 0.209 m、Y −0.110 至 0.263 m。释放高度为桌面上方 0.060 ± 0.005 m，实际落稳高度取决于物体形状。逆解只用于筛选，不会写入训练时的机械臂关节。
- 训练目标按工具中心限制在桌面正上方。X 为 −0.2375 至 0.2375 m，Y 为 −0.12 至 0.28 m，离地高度为 0.87 至 1.50 m。首个抬升目标至少高 0.99 m。高度和水平边界只约束目标中心，工具末端可以超出此范围。起点仍要求工具平放在桌内。
- 持物目标采用沿工具长轴的 0.51 × 0.16 × 0.16 m 包围盒，检查工具与手臂、支架、桌体和地面的碰撞，允许工具接触手指和手掌。桌面上方共 36,324 组候选关节角，4,359 组通过机器人碰撞检查，3,403 组通过持物检查。重新连接后保留最大连通分量的 3,399 个目标，实测离地 0.901 至 1.500 m。默认在线采样在同一回合保持工具相对手掌的参考旋转。
- 默认增量模式有 9,211 条双向连接。相邻目标中心距离至少 22.9 cm，大于初始成功容差的两倍。每轴位移最多 40 cm，单关节变化小于 1.5 rad。对关节线性插值的 25%、50%、75% 检查持物碰撞。起点到首目标的抬升段在这三处仅检查机器人碰撞和抓取中心高度，避免包围盒将正常桌面接触误判为穿透。绝对采样模式仅筛选目标端点。
- 内置 1,000 条训练轨迹在加载时确定性地映射到图中的路径，起点与路径单独抽取，完成第 10 个目标后结束。外部固定位姿和自定义目标文件保持原值。Isaac Sim 中 DexToolBench 评测桌中心为 (0, 0.14, 0.80) m。录制轨迹随桌子整体平移，保留原始动作和旋转。
- 以上是默认桌子和参考手型的离散近似。更换工具尺寸范围、桌子或机器人几何后应重新计算。采样检查不能保证任意手型都能稳定抓住工具，也无法证明整段连续运动无碰撞。

## 重新生成

从项目根目录执行以下命令。只读挂载上游仓库，覆盖本目录下的派生文件。

```bash
docker run --rm --pull=never --user "$(id -u):$(id -g)" -w /work \
  -v "$PWD:/work" -v "$PWD/../tianji_RAG_usd_urdf:/source:ro" -e HOME=/tmp \
  --entrypoint /bin/bash revolab3:snapshot /work/docker/lab3-entrypoint.sh \
  python scripts/build_tianji.py /source
```

单独重新计算工作空间，使用 CPU 即可。

```bash
docker run --rm --pull=never --network=none --cpus=2 --user "$(id -u):$(id -g)" -w /work \
  -v "$PWD:/work:ro" -v "$PWD/assets/tianji:/out" -v "$PWD/../tianji_RAG_usd_urdf:/source:ro" \
  -e HOME=/tmp -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  --entrypoint /bin/bash revolab3:snapshot /work/docker/lab3-entrypoint.sh \
  python -B scripts/build_tianji_workspace.py /source --out /out/workspace.npz
```
