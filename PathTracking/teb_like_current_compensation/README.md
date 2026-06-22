# LSTM + A* + TEB-like 隐藏海流轨迹补偿实验

本目录用于验证以下实验链路：

```text
已知 costmap
    ↓
A* 生成全局路径
    ↓
TEB-like 生成局部可执行轨迹
    ↓
LSTM 根据最近 20 帧运动状态预测未来位置
    ↓
预测位置 - 理想位置 = 海流引起的未来偏移
    ↓
TEB-like 提前反向补偿偏移并避障
    ↓
机器人在隐藏海流中执行控制
```

当前实现是二维仿真实验，不是 ROS Navigation/TEB 的完整实现。它保留了 TEB 的局部轨迹平滑、参考轨迹约束和障碍物排斥思想，适合先验证 LSTM 补偿机制是否有效。

## 目录说明

```text
teb_like_current_compensation/
├── teb_like_current_compensation_demo.py   # A*、海流、TEB-like、车辆执行主逻辑
├── lstm_offset_predictor.py                # LSTM 网络结构、模型加载与偏移预测
├── run_lstm_astar_teb_experiment.py        # 全流程运行、指标统计和自动出图
└── README.md                               # 本说明
```

测试文件位于：

```text
tests/test_teb_like_current_compensation.py
```

## 三组对比实验

全流程脚本会依次运行三组完全相同起点、终点和障碍物地图的实验：

1. `no_current`：无海流、无 LSTM，用作理想轨迹基准。
2. `current_without_lstm`：隐藏海流 + 弱 TEB-like，不使用 LSTM。
3. `current_with_lstm`：隐藏海流 + LSTM 偏移预测 + TEB-like 补偿。

这样可以区分海流造成的退化，以及 LSTM 补偿带来的改善或恶化。

## 服务器环境准备

推荐 Ubuntu 22.04、Python 3.10 或 3.11。只有 CPU 时可创建独立 Conda 环境：

```bash
conda create -n lstm_teb python=3.11 -y
conda activate lstm_teb

pip install numpy matplotlib pytest
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

如果服务器有 NVIDIA GPU，应根据服务器 CUDA 版本从 PyTorch 官方安装对应版本。当前推理代码默认使用 CPU，模型文件通过 `map_location="cpu"` 加载，因此 CPU 服务器可以直接运行。

进入仓库根目录后确认依赖：

```bash
cd /path/to/LSTM_TEB
python -c "import numpy, matplotlib, torch; print(torch.__version__)"
```

## 准备 LSTM 模型

模型 checkpoint 不应写死为某台电脑的绝对路径。建议在服务器仓库根目录创建：

```text
models/auv_pure_lstm_phy_nodelay_seq6_model.pt
```

模型应由原训练脚本 `train_pure_lstm_physics_nodelay_seq6.py` 生成，并至少包含：

```python
{
    "model_state_dict": ...,
    "input_dim": 5,
    "hidden_dim": 128,
    "num_layers": 2,
    "dropout": 0.2,
    "window_size": 20,
    "feature_order": ["x", "y", "v", "a", "theta"],
}
```

LSTM 输入顺序必须是 `[x, y, v, a, theta]`，输出必须是未来绝对位置 `[x, y]`。推理端用“预测位置减去 A*/局部理想位置”得到海流偏移量。

也可以通过环境变量指定任意模型位置：

```bash
export LSTM_TEB_MODEL_PATH=/data/checkpoints/my_lstm_model.pt
```

## 一条命令运行并出图

必须从仓库根目录运行：

```bash
python -m PathTracking.teb_like_current_compensation.run_lstm_astar_teb_experiment \
  --model-path models/auv_pure_lstm_phy_nodelay_seq6_model.pt \
  --current-kind mixed_hard \
  --current-scale 0.8 \
  --max-steps 320 \
  --output-dir outputs/lstm_astar_teb
```

服务器没有桌面环境也可以直接运行。脚本默认使用 Matplotlib 的 `Agg` 后端，只保存图片，不弹出窗口。

如果已经设置 `LSTM_TEB_MODEL_PATH`，命令可以简化为：

```bash
python -m PathTracking.teb_like_current_compensation.run_lstm_astar_teb_experiment
```

## 输出文件

默认输出目录为 `outputs/lstm_astar_teb/`：

```text
outputs/lstm_astar_teb/
├── trajectory_comparison.png   # 三组轨迹叠加对比图
├── trajectory_comparison.pdf   # 适合论文使用的矢量图
├── metrics.json                # 实验配置与定量指标
└── trajectories.npz            # A* 路径和三组原始轨迹数组
```

图中曲线含义：

- 黑色虚线：A* 全局路径。
- 蓝色：无海流理想执行轨迹。
- 紫色：有海流、无 LSTM 的退化轨迹。
- 绿色：有海流、LSTM + TEB-like 补偿轨迹。
- 青色箭头：仿真初始时刻的海流方向和相对强度。

`metrics.json` 主要指标：

- `reached_goal`：是否在步数上限内到达终点。
- `collision`：是否与 costmap 障碍物发生碰撞。
- `path_length`：机器人实际执行轨迹长度。
- `final_goal_distance`：仿真结束时距离终点的距离。
- `mean_global_path_deviation`：实际轨迹到 A* 路径的平均最近距离。
- `max_global_path_deviation`：实际轨迹到 A* 路径的最大最近距离。

`comparison` 中的变化量采用“有 LSTM 减去无 LSTM”。因此偏差变化量小于 0 通常表示 LSTM 改善了路径跟踪，大于 0 表示当前模型或补偿参数还需要重新训练、标定。

## 常用实验参数

调整海流类型和强度：

```bash
python -m PathTracking.teb_like_current_compensation.run_lstm_astar_teb_experiment \
  --model-path /data/model.pt \
  --current-kind mixed_hard \
  --current-scale 1.2 \
  --output-dir outputs/mixed_hard_scale_1_2
```

可用海流类型包括：

```text
constant, spatial, vortex, time_varying, mixed, mixed_hard
```

每组参数应使用不同输出目录，避免覆盖前一次结果。

## 在新海流数据上重新训练

如果 LSTM 对当前 `mixed_hard` 海流改善不明显，最常见原因不是 TEB 没有使用预测，而是训练数据分布与当前仿真海流不一致。建议按以下流程重新训练：

1. 使用与本仿真相同的海流类型、强度、采样周期和坐标尺度生成轨迹数据。
2. 每一帧保存 `[x, y, v, a, theta]`，监督标签保存未来真实位置 `[x_future, y_future]`。
3. 保持训练和推理的单位、归一化方式、窗口长度完全一致。
4. 使用原训练脚本训练并保存上述 checkpoint 字段。
5. 用新的 `--model-path` 重新运行三组对比实验。
6. 比较 `mean_global_path_deviation`、碰撞率、到达率和轨迹长度，而不只观察单张轨迹图。

如果训练阶段对输入或输出做了标准化，还必须把均值、标准差保存在 checkpoint 中，并在 `lstm_offset_predictor.py` 推理时执行同样的标准化和反标准化。当前推理代码假设模型直接使用原始物理量。

## 修改地图和算法参数

- 地图障碍物：修改 `create_static_obstacles()`。
- 起点和终点：修改 `run_simulation()` 及全流程脚本中的 `start_xy`、`goal_xy`。
- 海流模型：修改 `ocean_current()` 或 `HiddenCurrentField`。
- TEB-like 权重：修改 `OPT_SMOOTH_WEIGHT`、`OPT_REF_WEIGHT`、`OPT_OBS_WEIGHT`。
- LSTM 补偿强度：修改 `LSTM_OFFSET_GAIN`、`LSTM_OFFSET_MAX_NORM` 和 `LSTM_OFFSET_DECAY_END`。

修改参数时建议一次只改变一个因素，并保存独立输出目录，便于做消融实验。

## 测试

从仓库根目录执行：

```bash
MPLBACKEND=Agg PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
pytest -q tests/test_teb_like_current_compensation.py
```

该测试使用无海流、无 LSTM 场景，验证 A* + TEB-like 基础链路能够无碰撞到达终点。

## 当前实验边界

- 当前海流函数对控制器是隐藏的，但仿真器本身知道海流，用于更新真实机器人位置。
- LSTM 目前预测未来绝对位置，再转换为相对理想轨迹的偏移量。
- 当前局部优化器是 TEB-like 数值迭代，不包含 ROS TEB 的时间弹性、速度约束和完整图优化。
- 单次轨迹改善不能证明模型泛化能力。正式实验应在多张地图、多种海流强度和多个随机种子上统计成功率与偏差。
