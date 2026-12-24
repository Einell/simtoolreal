# Isaac Lab 3.0 + Isaac Sim 6.2 复现指南

本项目的 Isaac Sim 后端使用 Kit PhysX。当前验证环境为本机已有的
`revolab3:snapshot` 镜像，镜像内的 `/workspace/isaaclab/VERSION` 是
`3.0.0`，`/isaac-sim/VERSION` 是 `6.2.0-rc.14`，Python 3.12，
PyTorch 2.11.0+cu130。这里的 Isaac Sim 是候选版。
旧版 Isaac Gym 保持独立，见 [Isaac Gym 安装说明](isaacgym_installation.md)。

## 1. 复用本地镜像

在仓库根目录执行。宿主机需要 Docker、NVIDIA CDI、Python 3.12 和 uv。
`--setup` 只安装镜像缺少的运行依赖到 `.lab3/python`。
项目和定制的 rl_games 直接从挂载目录导入。根目录的 Python 依赖仍用于旧版 Isaac Gym，
请勿在这个镜像中执行 `pip install -e .`。

```bash
docker image inspect revolab3:snapshot --format '{{.Id}}'
scripts/lab3.sh --setup
scripts/lab3.sh python -c 'import torch, rl_games; print(torch.__version__, torch.cuda.get_device_name()); print(rl_games.__file__)'
```

阅读并接受 NVIDIA 的许可协议后，在每个新终端设置以下变量。

```bash
export ACCEPT_EULA=Y
```

启动器通过 `docker run --rm --pull=never` 复用本地镜像，每次运行创建独立容器。
容器工作目录 `/work` 对应当前仓库，Kit 缓存和日志保存在 `.lab3/`。
原有 RevoLab 容器和它的工作目录不参与运行。使用其他同布局的本地镜像时设置
`SIMTOOLREAL_IMAGE`。脚本依赖镜像内的 `/opt/isaaclab-venv`、
`/isaac-sim`、Kit OpenUSD 和 `isaaclab` 用户。它不会拉取或构建镜像。

## 2. 机器人与策略接口

当前任务使用 [Tianji M6 右臂与 REVO3 右手](../assets/tianji/README.md)，
策略观测 137 维、Critic 观测 159 维、动作 28 维。优化版 USD 包含 33 个刚体、
170 个碰撞体和 140 个 MX 指尖采样点。机器人开启自碰撞。
Lab 3 和策略使用 XYZW。已有的 `fixed_start_pose`、`fixed_goal_pose`
和轨迹文件中的 `quat_wxyz` 仍按 WXYZ 输入，环境重置时转换。
URDF 导入器移除了圆柱转胶囊参数，项目在生成 USD 时将物体的圆柱碰撞体转换为胶囊。

## 3. 本地小规模 SAPG 训练

这条命令用于验证训练、重置、日志和保存检查点。它将每个目标的时间上限缩短到
0.2 秒，仅训练两个 epoch，所得权重不能用于评价策略能力。

```bash
scripts/lab3.sh python isaacsimenvs/train.py \
  --task Isaacsimenvs-SimToolReal-Direct-v0 \
  --agent rl_games_sapg_cfg_entry_point --headless \
  env.scene.num_envs=12 env.assets.num_assets_per_type=1 \
  env.episode_length_s=0.2 \
  agent.params.config.expl_coef_block_size=2 \
  agent.params.config.minibatch_size=96 \
  agent.params.config.central_value_config.minibatch_size=96 \
  agent.params.config.max_epochs=2
```

结果保存在 `outputs/<日期>/<时间>/`。将同一次运行的 `policy_config.yaml`
和 `0_simtoolreal_sapg/nn/*.pth` 分别传给评测脚本的 `--config_path` 与
`--checkpoint_path`。

使用 W&B 时先在宿主机设置 `WANDB_API_KEY`，并在训练命令里加上
`--wandb_activate --wandb_entity ... --wandb_project ...`。

正式训练请移除测试用的时间、资产数量和轮数覆盖。默认 24576 个环境规模较大，
请按显存和主机内存逐步扩容。SAPG 保持 6 个分组，要求
`num_envs / expl_coef_block_size = 6`。Actor 和 Critic 的 minibatch 大小都要整除
`num_envs × horizon_length`，默认 horizon 为 16。每次运行都会重新转换 URDF，
启动时间随资产数量增加。

### 保存和续训

PPO 和 SAPG 在第 1 轮完成后、之后每隔约 15 分钟以及正常结束时更新运行目录下的
`<实验名>/last/model.pth`。写完临时文件后再原子替换，上一份保留为 `model.pth.old`。
`agent.params.config.save_interval_seconds=900` 控制定时保存间隔。
`save_frequency` 控制 `nn/` 的归档间隔，默认 3000 轮。
训练循环收到 SIGINT、SIGTERM 或 SIGHUP 后会在当前轮完成时保存退出。强制终止无法触发保存。

在原训练命令中加上 `--checkpoint "$CHECKPOINT" --checkpoint_load_mode resume`。
保留原来的算法、分组和训练设置。新运行恢复模型、优化器、学习率、轮数、步数和成功容差课程，
并从新仿真回合开始。旧检查点中缺失的状态沿用初始化值。
只想加载网络权重时使用 `--checkpoint_load_mode weights`。

## 4. Tianji 策略与 DexToolBench

原版 pretrained_policy 适配 29 轴 KUKA / SHARPA，不能直接加载到 28 轴 Tianji。
评测时指定同一次 Tianji 训练生成的配置文件和检查点。以下示例假设已设置
CONFIG 和 CHECKPOINT 两个环境变量，路径均以仓库根目录为基准。

```bash
scripts/lab3.sh python dextoolbench/eval_isaacsim.py \
  --object_category hammer --object_name claw_hammer \
  --task_name swing_down --num_episodes 1 \
  --config_path "$CONFIG" --checkpoint_path "$CHECKPOINT" \
  --output_dir evals_isaacsim/hammer_tianji
cat evals_isaacsim/hammer_tianji/eval.json
```

单项和批量评测都支持 `--sapg-block`，编号从 0 开始。六组 SAPG 默认使用第 5 组，
对应训练日志的最后一组，传 `--sapg-block 0` 可复现旧评测的分组选择。
单项结果的 `sapg_block` 记录实际分组。PPO 不传该选项，直接输入 137 维策略观测。

仓库含 24 条轨迹和对应工具模型，仿真评测无需另行下载 RGB-D 原始数据。
批量评测使用 --policy-dir 指定
包含 config.yaml 和 model.pth 的新目录，保留原版文件。

```bash
scripts/lab3.sh python dextoolbench/run_all_evals_isaacsim.py --policy-dir outputs/tianji_policy
```
