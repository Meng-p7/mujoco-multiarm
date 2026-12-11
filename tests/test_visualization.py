import numpy as np
import pytest

from mujoco_multiarm.runners import make_env
from mujoco_multiarm.runners.cli import PolicyCompatibilityError
from mujoco_multiarm.visualization import ConsoleSession, rgb_to_ppm


def test_console_session_controls_and_cameras() -> None:
    session = ConsoleSession("piper", "peg_insert", policy="random", max_steps=2)
    try:
        assert not session.running
        assert session.camera_names() == ["overhead_cam", "piper_wrist_cam"]
        session.start()
        assert session.running
        assert session.step()
        session.pause()
        assert not session.running
        assert session.step_count == 1
        assert len(session.tcp_trajectory["piper"]) == 2
        assert session.render_camera("piper_wrist_cam").shape == (240, 320, 3)
        assert session.render_camera("piper_wrist_cam", 60, 80).shape == (60, 80, 3)
        state = session.robot_state()[0]
        assert state["joint_names"] == list(session.env.robots["piper"].spec.joints)
        model = session.env.model
        policy = session.policy
        session.reset()
        assert session.env.model is model
        assert session.policy is policy
        assert session.step_count == 0
        assert not session.running
    finally:
        session.close()


def test_console_session_blocks_steps_after_episode_end() -> None:
    session = ConsoleSession("piper", "peg_insert", policy="random", max_steps=1)
    try:
        assert session.step() is False
        assert session.episode_done
        with pytest.raises(RuntimeError, match="reset"):
            session.step()
        with pytest.raises(RuntimeError, match="reset"):
            session.start()
        with pytest.raises(RuntimeError, match="reset"):
            session.toggle()

        session.reset()
        assert not session.episode_done
        assert session.step() is False
    finally:
        session.close()


def test_console_policy_compatibility_does_not_block_random_multiarm() -> None:
    with pytest.raises(PolicyCompatibilityError, match="single-robot"):
        ConsoleSession(["yam", "piper"], "peg_insert", policy="expert", max_steps=1)

    session = ConsoleSession(
        ["yam", "piper"], "peg_insert", policy="random", max_steps=1
    )
    try:
        assert len(session.env.robots) == 2
        assert session.step() is False
    finally:
        session.close()


@pytest.mark.parametrize("robot", ["yam", "piper", "franka"])
def test_wrist_camera_images_are_not_black(robot: str) -> None:
    env = make_env(robot, "pick_place")
    try:
        env.reset(seed=0)
        camera = next(name for name in env.camera_names() if "wrist" in name)
        image = env.render_camera(camera, 60, 80)
        assert image.shape == (60, 80, 3)
        assert float(image.mean()) > 20.0
        assert float(image.std()) > 15.0
    finally:
        env.close()


def test_rgb_to_ppm_encodes_dimensions_and_pixels() -> None:
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    image[0, 0] = [255, 0, 0]
    blob = rgb_to_ppm(image)
    assert blob.startswith(b"P6\n3 2\n255\n")
    assert blob.endswith(image.tobytes())


def test_console_controls_scale_and_fit(monkeypatch) -> None:
    tk = pytest.importorskip("tkinter")
    from tkinter import font as tkfont
    from tkinter import ttk

    from mujoco_multiarm.visualization import ConsoleApp

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    monkeypatch.setattr(root, "winfo_screenwidth", lambda: 1280)
    monkeypatch.setattr(root, "winfo_screenheight", lambda: 1024)
    app = None
    try:
        app = ConsoleApp(root)
        root.update_idletasks()
        style = ttk.Style(root)

        def font_size(style_name: str) -> int:
            font = tkfont.Font(root=root, font=style.lookup(style_name, "font"))
            return int(font.cget("size"))

        initial_size = font_size("Accent.TButton")
        assert initial_size >= 14
        assert font_size("Title.TLabel") >= 24
        assert font_size("MetricValue.TLabel") >= 16
        assert app.sidebar.winfo_width() >= 460

        def assert_controls_fit() -> None:
            root.update_idletasks()
            root_right = root.winfo_rootx() + root.winfo_width()
            for button in app.control_buttons:
                assert button.winfo_height() >= 44
                assert button.winfo_rootx() + button.winfo_width() <= root_right

        assert_controls_fit()
        monkeypatch.setattr(root, "winfo_screenwidth", lambda: 1920)
        root.geometry("1920x1080")
        root.update_idletasks()
        app._update_ui_scale()
        assert app._ui_scale > 1.0
        assert font_size("Accent.TButton") > initial_size
        assert_controls_fit()
    finally:
        if app is not None:
            app.close()
        else:
            root.destroy()
