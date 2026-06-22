"""Main-plot demo for A* + TEB-like optimization + LSTM current compensation."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

import sys
import pathlib

sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))

from PathPlanning.AStar import a_star as a_star_module
from PathPlanning.AStar.a_star import AStarPlanner
from PathTracking.pure_pursuit import pure_pursuit as pp
from PathTracking.teb_like_current_compensation.lstm_offset_predictor import (
    LSTMOffsetPredictor,
)
from utils.angle import angle_mod


show_animation = True

DEFAULT_MODEL_PATH = "/home/evawang/T-GCN/data/auv_pure_lstm_phy_nodelay_seq6_model.pt"
GRID_SIZE = 1.0
ROBOT_RADIUS = 1.0
TARGET_SPEED = 3.0
GOAL_THRESHOLD = 1.5
LOCAL_HORIZON = 28
OPT_ITERATIONS = 7
OPT_SMOOTH_WEIGHT = 0.14
OPT_REF_WEIGHT = 0.13
OPT_OBS_WEIGHT = 0.12
OBS_INFLUENCE_RADIUS = 4.0
CURRENT_SCALE = 0.80
CURRENT_KIND = "mixed_hard"
CURRENT_COORD_SCALE = 20.0
LSTM_OFFSET_GAIN = 0.25
LSTM_OFFSET_MAX_NORM = 0.60
LSTM_OFFSET_DECAY_END = 0.35
DT = pp.dt


@dataclass
class SimulationResult:
    reached_goal: bool
    collision: bool
    steps: int
    robot_path: np.ndarray


def ocean_current(x_pos: float, y_pos: float, time_value: float,
                  kind: str = "none", strength: float = 0.25) -> tuple[float, float]:
    if kind == "none":
        return 0.0, 0.0

    if kind == "constant":
        return strength, 0.4 * strength

    if kind == "spatial":
        cx = strength * math.sin(0.025 * y_pos)
        cy = strength * math.cos(0.025 * x_pos)
        return cx, cy

    if kind == "vortex":
        xc, yc = 500.0, 500.0
        dx_value, dy_value = x_pos - xc, y_pos - yc
        r2_value = dx_value * dx_value + dy_value * dy_value
        radius = 350.0
        alpha = strength / 160.0
        decay = math.exp(-r2_value / (radius * radius))
        cx = -alpha * dy_value * decay
        cy = alpha * dx_value * decay
        return cx, cy

    if kind == "time_varying":
        base_x = strength * math.sin(0.02 * y_pos + 0.01 * time_value)
        base_y = strength * math.cos(0.02 * x_pos - 0.01 * time_value)
        return base_x, base_y

    if kind == "mixed":
        c1x, c1y = ocean_current(x_pos, y_pos, time_value, "spatial", strength * 0.55)
        c2x, c2y = ocean_current(x_pos, y_pos, time_value, "vortex", strength * 0.75)
        c3x = 0.08 * strength * math.sin(0.04 * time_value)
        c3y = 0.08 * strength * math.cos(0.03 * time_value)
        return c1x + c2x + c3x, c1y + c2y + c3y

    if kind == "mixed_hard":
        c1x = 0.42 * strength * math.sin(0.014 * y_pos + 0.004 * time_value)
        c1y = 0.38 * strength * math.cos(0.017 * x_pos - 0.003 * time_value)

        dx1, dy1 = x_pos - 320.0, y_pos - 420.0
        r1_value = dx1 * dx1 + dy1 * dy1
        swirl1 = math.exp(-r1_value / (230.0 * 230.0))
        c2x = -0.55 * strength * dy1 / 120.0 * swirl1
        c2y = 0.55 * strength * dx1 / 120.0 * swirl1

        dx2, dy2 = x_pos - 760.0, y_pos - 720.0
        r2_value = dx2 * dx2 + dy2 * dy2
        swirl2 = math.exp(-r2_value / (180.0 * 180.0))
        c3x = 0.42 * strength * dy2 / 100.0 * swirl2
        c3y = -0.42 * strength * dx2 / 100.0 * swirl2

        shear_x = 0.28 * strength * math.tanh((y_pos - 520.0) / 120.0)
        shear_y = -0.22 * strength * math.tanh((x_pos - 470.0) / 150.0)

        regime = math.floor(time_value / 8.0)
        jump_x = 0.35 * strength * math.sin(1.7 * regime + 0.3)
        jump_y = 0.35 * strength * math.cos(1.3 * regime - 0.5)

        pulse_phase = (time_value % 18.0) - 9.0
        burst = math.exp(-(pulse_phase * pulse_phase) / 7.0)
        burst_x = 0.22 * strength * math.sin(0.06 * x_pos + 0.09 * time_value) * burst
        burst_y = 0.22 * strength * math.cos(0.05 * y_pos - 0.07 * time_value) * burst

        return (
            c1x + c2x + c3x + shear_x + jump_x + burst_x,
            c1y + c2y + c3y + shear_y + jump_y + burst_y,
        )

    raise ValueError(f"Unknown current kind: {kind}")


class HiddenCurrentField:
    def __init__(self, scale: float = CURRENT_SCALE, kind: str = CURRENT_KIND,
                 coord_scale: float = CURRENT_COORD_SCALE):
        self.scale = scale
        self.kind = kind
        self.coord_scale = coord_scale

    def vector(self, x_pos: float, y_pos: float, time_value: float) -> np.ndarray:
        scaled_x = x_pos * self.coord_scale
        scaled_y = y_pos * self.coord_scale
        u_value, v_value = ocean_current(
            scaled_x, scaled_y, time_value, self.kind, self.scale
        )
        return np.array([u_value, v_value], dtype=float)

    def step(self, state: pp.State, accel: float, steer: float, time_value: float):
        steer = float(np.clip(steer, -pp.MAX_STEER, pp.MAX_STEER))
        current_vec = self.vector(state.x, state.y, time_value)

        state.x += (state.v * math.cos(state.yaw) + current_vec[0]) * DT
        state.y += (state.v * math.sin(state.yaw) + current_vec[1]) * DT
        state.yaw += state.direction * state.v / pp.WB * math.tan(steer) * DT
        state.yaw = angle_mod(state.yaw)
        state.v += accel * DT
        state.rear_x = state.x - state.direction * ((pp.WB / 2) * math.cos(state.yaw))
        state.rear_y = state.y - state.direction * ((pp.WB / 2) * math.sin(state.yaw))
        return current_vec


def create_static_obstacles():
    ox, oy = [], []
    xmin, xmax = -5, 55
    ymin, ymax = -5, 55

    for i_value in range(xmin, xmax + 1):
        ox.extend([i_value, i_value])
        oy.extend([ymin, ymax])
    for i_value in range(ymin, ymax + 1):
        ox.extend([xmin, xmax])
        oy.extend([i_value, i_value])

    for y_value in range(2, 34):
        ox.append(16)
        oy.append(y_value)
    for x_value in range(16, 34):
        ox.append(x_value)
        oy.append(34)
    for y_value in range(18, 46):
        ox.append(34)
        oy.append(y_value)
    for x_value in range(8, 25):
        ox.append(x_value)
        oy.append(18)
    for y_value in range(32, 45):
        ox.append(44)
        oy.append(y_value)

    obstacle_points = np.column_stack((ox, oy))
    return ox, oy, obstacle_points


def plan_global_path(start_xy, goal_xy, ox, oy):
    a_star_module.show_animation = show_animation
    planner = AStarPlanner(ox, oy, GRID_SIZE, ROBOT_RADIUS)
    rx, ry = planner.planning(start_xy[0], start_xy[1], goal_xy[0], goal_xy[1])
    path = np.column_stack((rx[::-1], ry[::-1]))
    return densify_path(path, 0.5)


def densify_path(path_xy: np.ndarray, spacing: float) -> np.ndarray:
    if len(path_xy) <= 1:
        return path_xy.copy()

    dense_points = [path_xy[0]]
    for idx in range(1, len(path_xy)):
        start = path_xy[idx - 1]
        end = path_xy[idx]
        segment = end - start
        seg_len = np.linalg.norm(segment)
        if seg_len < 1e-6:
            continue
        samples = max(int(math.floor(seg_len / spacing)), 1)
        for step in range(1, samples + 1):
            ratio = min(step * spacing / seg_len, 1.0)
            dense_points.append(start + ratio * segment)
    return np.asarray(dense_points, dtype=float)


def nearest_path_index(position_xy: np.ndarray, path_xy: np.ndarray) -> int:
    distances = np.linalg.norm(path_xy - position_xy[None, :], axis=1)
    return int(np.argmin(distances))


def build_local_nominal_traj(state: pp.State, global_path_xy: np.ndarray,
                             horizon: int = LOCAL_HORIZON) -> np.ndarray:
    nearest = nearest_path_index(np.array([state.x, state.y]), global_path_xy)
    stop = min(nearest + horizon, len(global_path_xy))
    local = global_path_xy[nearest:stop].copy()
    if len(local) < horizon:
        pad = np.repeat(local[-1][None, :], horizon - len(local), axis=0)
        local = np.vstack((local, pad))
    local[0] = np.array([state.x, state.y], dtype=float)
    return local


def obstacle_repulsion(point_xy: np.ndarray, obstacle_points: np.ndarray) -> np.ndarray:
    repulsion = np.zeros(2, dtype=float)
    for obstacle in obstacle_points:
        delta = point_xy - obstacle
        distance = np.linalg.norm(delta)
        if distance < 1e-6 or distance > OBS_INFLUENCE_RADIUS:
            continue
        strength = (OBS_INFLUENCE_RADIUS - distance) / OBS_INFLUENCE_RADIUS
        repulsion += strength * delta / distance
    return repulsion


def optimize_local_traj(robot_state: pp.State, nominal_traj: np.ndarray,
                        predicted_offsets: np.ndarray,
                        obstacle_points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    compensated = nominal_traj - predicted_offsets
    optimized = compensated.copy()
    optimized[0] = np.array([robot_state.x, robot_state.y], dtype=float)

    for _ in range(OPT_ITERATIONS):
        prev = optimized.copy()
        for idx in range(1, len(optimized) - 1):
            smooth_term = prev[idx - 1] + prev[idx + 1] - 2.0 * prev[idx]
            ref_term = compensated[idx] - prev[idx]
            obs_term = obstacle_repulsion(prev[idx], obstacle_points)
            optimized[idx] = (
                prev[idx]
                + OPT_SMOOTH_WEIGHT * smooth_term
                + OPT_REF_WEIGHT * ref_term
                + OPT_OBS_WEIGHT * obs_term
            )
        optimized[0] = np.array([robot_state.x, robot_state.y], dtype=float)
        optimized[-1] = 0.6 * optimized[-1] + 0.4 * compensated[-1]

    return compensated, optimized


def postprocess_lstm_offsets(predicted_offsets: np.ndarray) -> np.ndarray:
    if len(predicted_offsets) == 0:
        return predicted_offsets

    shaped_offsets = np.asarray(predicted_offsets, dtype=float).copy()
    decay = np.linspace(1.0, LSTM_OFFSET_DECAY_END, len(shaped_offsets))[:, None]
    shaped_offsets *= LSTM_OFFSET_GAIN * decay

    norms = np.linalg.norm(shaped_offsets, axis=1, keepdims=True)
    scale = np.minimum(1.0, LSTM_OFFSET_MAX_NORM / np.maximum(norms, 1e-6))
    shaped_offsets *= scale
    return shaped_offsets


def local_pure_pursuit_steer_control(state: pp.State, local_traj_xy: np.ndarray) -> float:
    lookahead = max(pp.k * state.v + pp.Lfc, 2.0)
    target = local_traj_xy[-1]

    for point_xy in local_traj_xy[1:]:
        distance = np.hypot(point_xy[0] - state.rear_x, point_xy[1] - state.rear_y)
        if distance >= lookahead:
            target = point_xy
            break

    alpha = math.atan2(target[1] - state.rear_y, target[0] - state.rear_x) - state.yaw
    delta = state.direction * math.atan2(2.0 * pp.WB * math.sin(alpha) / lookahead, 1.0)
    return float(np.clip(delta, -pp.MAX_STEER, pp.MAX_STEER))


def state_to_feature(state: pp.State, accel: float) -> np.ndarray:
    return np.array([state.x, state.y, state.v, accel, state.yaw], dtype=float)


def check_collision(state: pp.State, obstacle_points: np.ndarray) -> bool:
    distances = np.linalg.norm(obstacle_points - np.array([state.x, state.y]), axis=1)
    return bool(np.any(distances <= ROBOT_RADIUS))


def draw_main_plot(ax, obstacle_points: np.ndarray, global_path: np.ndarray,
                   local_nominal: np.ndarray, compensated: np.ndarray,
                   optimized: np.ndarray, robot_trace: np.ndarray,
                   state: pp.State, steer: float, current_field: HiddenCurrentField,
                   time_value: float, start_xy: np.ndarray, goal_xy: np.ndarray):
    ax.cla()
    ax.plot(obstacle_points[:, 0], obstacle_points[:, 1], ".k", markersize=3,
            label="costmap obstacles")
    ax.plot(global_path[:, 0], global_path[:, 1], "--", color="black",
            linewidth=1.2, label="A* global path")
    ax.plot(local_nominal[:, 0], local_nominal[:, 1], "--", color="tab:blue",
            linewidth=1.6, label="nominal local traj")
    ax.plot(compensated[:, 0], compensated[:, 1], "--", color="tab:orange",
            linewidth=1.6, label="LSTM compensated traj")
    ax.plot(optimized[:, 0], optimized[:, 1], "-", color="tab:red",
            linewidth=2.0, label="TEB-like optimized traj")
    if len(robot_trace) > 1:
        ax.plot(robot_trace[:, 0], robot_trace[:, 1], "-", color="tab:green",
                linewidth=2.2, label="executed traj")
    ax.plot(start_xy[0], start_xy[1], "og", markersize=8, label="start")
    ax.plot(goal_xy[0], goal_xy[1], "*r", markersize=12, label="goal")

    grid_x, grid_y = np.meshgrid(np.arange(0, 51, 8), np.arange(0, 51, 8))
    u_field = np.zeros_like(grid_x, dtype=float)
    v_field = np.zeros_like(grid_y, dtype=float)
    for row in range(grid_x.shape[0]):
        for col in range(grid_x.shape[1]):
            vec = current_field.vector(float(grid_x[row, col]),
                                       float(grid_y[row, col]), time_value)
            u_field[row, col] = vec[0]
            v_field[row, col] = vec[1]
    ax.quiver(grid_x, grid_y, u_field, v_field, color="tab:cyan",
              alpha=0.75, label="hidden current")

    pp.plot_vehicle(state.x, state.y, state.yaw, steer=steer, color="tab:green")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-2, 52)
    ax.set_ylim(-2, 52)
    ax.grid(True)
    ax.set_title("A* + TEB-like + LSTM current compensation")
    ax.legend(loc="upper left", fontsize=8)


def run_simulation(model_path: Optional[str] = DEFAULT_MODEL_PATH,
                   use_lstm: bool = True,
                   current_scale: float = CURRENT_SCALE,
                   current_kind: str = CURRENT_KIND,
                   max_steps: int = 320) -> SimulationResult:
    start_xy = np.array([4.0, 4.0], dtype=float)
    goal_xy = np.array([48.0, 48.0], dtype=float)
    ox, oy, obstacle_points = create_static_obstacles()
    global_path = plan_global_path(start_xy, goal_xy, ox, oy)

    checkpoint_path = (
        model_path
        if use_lstm and model_path is not None and Path(model_path).exists()
        else None
    )
    predictor = LSTMOffsetPredictor(checkpoint_path)
    current_field = HiddenCurrentField(scale=current_scale, kind=current_kind)
    state = pp.State(x=float(start_xy[0]), y=float(start_xy[1]), yaw=0.0, v=0.0)

    history_buffer = deque(maxlen=predictor.window_size if predictor.enabled else 20)
    initial_feature = state_to_feature(state, 0.0)
    for _ in range(history_buffer.maxlen):
        history_buffer.append(initial_feature.copy())

    robot_trace = [np.array([state.x, state.y], dtype=float)]
    time_value = 0.0
    steer = 0.0
    reached_goal = False
    collision = False

    if show_animation:  # pragma: no cover
        fig, ax = plt.subplots(figsize=(9, 8))
    else:
        ax = None

    for step in range(max_steps):
        local_nominal = build_local_nominal_traj(state, global_path)
        raw_pred_offsets = predictor.predict_offsets(
            np.asarray(history_buffer, dtype=float),
            local_nominal,
            DT,
        )
        pred_offsets = postprocess_lstm_offsets(raw_pred_offsets)
        compensated, optimized = optimize_local_traj(
            state, local_nominal, pred_offsets, obstacle_points
        )

        steer = local_pure_pursuit_steer_control(state, optimized)
        accel = pp.proportional_control(TARGET_SPEED, state.v)
        current_field.step(state, accel, steer, time_value)

        robot_trace.append(np.array([state.x, state.y], dtype=float))
        history_buffer.append(state_to_feature(state, accel))
        time_value += DT

        distance_to_goal = np.hypot(state.x - goal_xy[0], state.y - goal_xy[1])
        collision = check_collision(state, obstacle_points)
        reached_goal = distance_to_goal <= GOAL_THRESHOLD

        if show_animation:  # pragma: no cover
            draw_main_plot(
                ax,
                obstacle_points,
                global_path,
                local_nominal,
                compensated,
                optimized,
                np.asarray(robot_trace),
                state,
                steer,
                current_field,
                time_value,
                start_xy,
                goal_xy,
            )
            plt.pause(0.001)

        if collision or reached_goal:
            break

    if show_animation:  # pragma: no cover
        plt.show()

    return SimulationResult(
        reached_goal=reached_goal,
        collision=collision,
        steps=step + 1,
        robot_path=np.asarray(robot_trace),
    )


def main(model_path: Optional[str] = DEFAULT_MODEL_PATH,
         use_lstm: bool = True,
         current_scale: float = CURRENT_SCALE,
         current_kind: str = CURRENT_KIND,
         max_steps: int = 320):
    result = run_simulation(
        model_path=model_path,
        use_lstm=use_lstm,
        current_scale=current_scale,
        current_kind=current_kind,
        max_steps=max_steps,
    )
    print(
        f"Reached goal: {result.reached_goal}, "
        f"Collision: {result.collision}, Steps: {result.steps}"
    )
    return result


if __name__ == "__main__":
    main()
