import conftest

from PathTracking.teb_like_current_compensation import (
    teb_like_current_compensation_demo as m,
)


def test_main_plot_demo_without_lstm():
    m.show_animation = False
    result = m.main(use_lstm=False, current_scale=0.0, max_steps=320)
    assert result.reached_goal
    assert not result.collision


if __name__ == "__main__":
    conftest.run_this_test(__file__)
