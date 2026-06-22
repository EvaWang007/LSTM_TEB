"""Run and visualize the complete LSTM + A* + TEB-like experiment."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np

from PathTracking.teb_like_current_compensation import (
    teb_like_current_compensation_demo as demo,
)


CURRENT_KINDS = (
    "constant",
    "spatial",
    "vortex",
    "time_varying",
    "mixed",
    "mixed_hard",
)


def parse_args() -> argparse.Namespace:
    default_model = os.environ.get(
        "LSTM_TEB_MODEL_PATH",
        "models/auv_pure_lstm_phy_nodelay_seq6_model.pt",
    )
    parser = argparse.ArgumentParser(
        description="Run no-current, no-LSTM, and LSTM compensation simulations."
    )
    parser.add_argument(
        "--model-path",
        default=default_model,
        help="LSTM checkpoint path; may also be set with LSTM_TEB_MODEL_PATH.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/lstm_astar_teb",
        help="Directory for plots, metrics, and trajectory arrays.",
    )
    parser.add_argument(
        "--current-kind",
        choices=CURRENT_KINDS,
        default=demo.CURRENT_KIND,
        help="Hidden-current field used by the two disturbed simulations.",
    )
    parser.add_argument(
        "--current-scale",
        type=float,
        default=demo.CURRENT_SCALE,
        help="Hidden-current strength.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=320,
        help="Maximum simulation steps per scenario.",
    )
    parser.add_argument("--dpi", type=int, default=180, help="PNG resolution.")
    return parser.parse_args()


def path_length(path_xy: np.ndarray) -> float:
    if len(path_xy) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(path_xy, axis=0), axis=1).sum())


def global_path_deviation(
    robot_path: np.ndarray, global_path: np.ndarray
) -> tuple[float, float]:
    distances = np.linalg.norm(
        robot_path[:, None, :] - global_path[None, :, :], axis=2
    )
    nearest = distances.min(axis=1)
    return float(nearest.mean()), float(nearest.max())


def summarize_result(
    result: demo.SimulationResult,
    global_path: np.ndarray,
    goal_xy: np.ndarray,
) -> dict[str, float | int | bool | list[float]]:
    mean_deviation, max_deviation = global_path_deviation(
        result.robot_path, global_path
    )
    final_position = result.robot_path[-1]
    return {
        "reached_goal": bool(result.reached_goal),
        "collision": bool(result.collision),
        "steps": int(result.steps),
        "path_length": path_length(result.robot_path),
        "final_goal_distance": float(np.linalg.norm(final_position - goal_xy)),
        "mean_global_path_deviation": mean_deviation,
        "max_global_path_deviation": max_deviation,
        "final_position": final_position.tolist(),
    }


def run_scenarios(
    model_path: Path,
    current_kind: str,
    current_scale: float,
    max_steps: int,
) -> dict[str, demo.SimulationResult]:
    demo.show_animation = False
    scenarios = {}
    print("[1/3] Running no-current baseline...")
    scenarios["no_current"] = demo.run_simulation(
        model_path=None,
        use_lstm=False,
        current_scale=0.0,
        current_kind=current_kind,
        max_steps=max_steps,
    )
    print("[2/3] Running current disturbance without LSTM...")
    scenarios["current_without_lstm"] = demo.run_simulation(
        model_path=None,
        use_lstm=False,
        current_scale=current_scale,
        current_kind=current_kind,
        max_steps=max_steps,
    )
    print("[3/3] Running current disturbance with LSTM compensation...")
    scenarios["current_with_lstm"] = demo.run_simulation(
        model_path=str(model_path),
        use_lstm=True,
        current_scale=current_scale,
        current_kind=current_kind,
        max_steps=max_steps,
    )
    return scenarios


def draw_comparison(
    output_path: Path,
    results: dict[str, demo.SimulationResult],
    obstacle_points: np.ndarray,
    global_path: np.ndarray,
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    current_kind: str,
    current_scale: float,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.plot(
        obstacle_points[:, 0],
        obstacle_points[:, 1],
        ".k",
        markersize=3,
        label="Costmap obstacles",
    )
    ax.plot(
        global_path[:, 0],
        global_path[:, 1],
        "--",
        color="black",
        linewidth=1.4,
        label="A* global path",
    )

    styles = {
        "no_current": ("tab:blue", "No current"),
        "current_without_lstm": ("tab:purple", "Current + TEB, no LSTM"),
        "current_with_lstm": ("tab:green", "Current + LSTM + TEB"),
    }
    for name, result in results.items():
        color, label = styles[name]
        ax.plot(
            result.robot_path[:, 0],
            result.robot_path[:, 1],
            color=color,
            linewidth=2.2,
            label=label,
        )

    current_field = demo.HiddenCurrentField(
        scale=current_scale, kind=current_kind
    )
    grid_x, grid_y = np.meshgrid(np.arange(0, 51, 7), np.arange(0, 51, 7))
    u_field = np.zeros_like(grid_x, dtype=float)
    v_field = np.zeros_like(grid_y, dtype=float)
    for row in range(grid_x.shape[0]):
        for column in range(grid_x.shape[1]):
            vector = current_field.vector(
                float(grid_x[row, column]), float(grid_y[row, column]), 0.0
            )
            u_field[row, column], v_field[row, column] = vector
    ax.quiver(
        grid_x,
        grid_y,
        u_field,
        v_field,
        color="tab:cyan",
        alpha=0.55,
        label="Current field at t=0",
    )

    ax.plot(start_xy[0], start_xy[1], "og", markersize=8, label="Start")
    ax.plot(goal_xy[0], goal_xy[1], "*r", markersize=13, label="Goal")
    ax.set_title(
        f"LSTM + A* + TEB-like comparison ({current_kind}, scale={current_scale:g})"
    )
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_xlim(-2, 52)
    ax.set_ylim(-2, 52)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    model_path = Path(args.model_path).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"LSTM checkpoint not found: {model_path}. "
            "Pass --model-path or set LSTM_TEB_MODEL_PATH."
        )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    demo.show_animation = False
    start_xy = np.array([4.0, 4.0], dtype=float)
    goal_xy = np.array([48.0, 48.0], dtype=float)
    ox, oy, obstacle_points = demo.create_static_obstacles()
    global_path = demo.plan_global_path(start_xy, goal_xy, ox, oy)
    results = run_scenarios(
        model_path=model_path,
        current_kind=args.current_kind,
        current_scale=args.current_scale,
        max_steps=args.max_steps,
    )

    metrics = {
        "configuration": {
            "model_path": str(model_path),
            "current_kind": args.current_kind,
            "current_scale": args.current_scale,
            "max_steps": args.max_steps,
            "dt": demo.DT,
        },
        "scenarios": {
            name: summarize_result(result, global_path, goal_xy)
            for name, result in results.items()
        },
    }
    metrics["comparison"] = {
        "lstm_path_length_change_vs_no_lstm": (
            metrics["scenarios"]["current_with_lstm"]["path_length"]
            - metrics["scenarios"]["current_without_lstm"]["path_length"]
        ),
        "lstm_mean_deviation_change_vs_no_lstm": (
            metrics["scenarios"]["current_with_lstm"][
                "mean_global_path_deviation"
            ]
            - metrics["scenarios"]["current_without_lstm"][
                "mean_global_path_deviation"
            ]
        ),
    }

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(
        output_dir / "trajectories.npz",
        global_path=global_path,
        no_current=results["no_current"].robot_path,
        current_without_lstm=results["current_without_lstm"].robot_path,
        current_with_lstm=results["current_with_lstm"].robot_path,
    )
    figure_path = output_dir / "trajectory_comparison.png"
    draw_comparison(
        figure_path,
        results,
        obstacle_points,
        global_path,
        start_xy,
        goal_xy,
        args.current_kind,
        args.current_scale,
        args.dpi,
    )

    print(f"Experiment finished. Results: {output_dir}")
    for name, values in metrics["scenarios"].items():
        print(
            f"{name}: reached_goal={values['reached_goal']}, "
            f"collision={values['collision']}, steps={values['steps']}, "
            f"mean_deviation={values['mean_global_path_deviation']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
