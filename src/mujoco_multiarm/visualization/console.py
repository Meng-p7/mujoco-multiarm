"""Tkinter visual console for the multi-arm simulation platform."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from .session import ConsoleSession


def rgb_to_ppm(image: np.ndarray) -> bytes:
    """Encode an RGB uint8 image as a PPM blob supported by Tk PhotoImage."""

    image = np.asarray(image, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("RGB image must have shape (height, width, 3)")
    height, width, _ = image.shape
    return f"P6\n{width} {height}\n255\n".encode("ascii") + image.tobytes()


class ConsoleApp:
    """Small, dependency-light control surface for beginners."""

    ROBOTS = {
        "yam": "yam",
        "piper": "piper",
        "franka": "franka",
        "yam+piper": ["yam", "piper"],
    }
    TASKS = ("peg_insert", "pick_place", "handoff")
    POLICIES = ("expert", "random")

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("MuJoCo Multiarm Console")
        self.root.geometry("1180x760")
        self.root.minsize(900, 650)
        self.session: ConsoleSession | None = None
        self.camera_labels: dict[str, ttk.Label] = {}
        self.camera_photos: dict[str, tk.PhotoImage] = {}
        self._after_id: str | None = None
        self._build_controls()
        self._build_views()
        self._build_status()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.apply_session()
        self.tick()

    def _build_controls(self) -> None:
        bar = ttk.Frame(self.root, padding=8)
        bar.pack(side="top", fill="x")
        self.robot_var = tk.StringVar(value="piper")
        self.task_var = tk.StringVar(value="pick_place")
        self.policy_var = tk.StringVar(value="expert")
        for column, (label, variable, values) in enumerate(
            (
                ("Robot", self.robot_var, tuple(self.ROBOTS)),
                ("Task", self.task_var, self.TASKS),
                ("Policy", self.policy_var, self.POLICIES),
            )
        ):
            ttk.Label(bar, text=label).grid(row=0, column=column * 2, padx=(0, 4))
            combo = ttk.Combobox(
                bar, textvariable=variable, values=values, state="readonly", width=14
            )
            combo.grid(row=0, column=column * 2 + 1, padx=(0, 12))
        ttk.Button(bar, text="Apply", command=self.apply_session).grid(
            row=0, column=6, padx=2
        )
        self.toggle_button = ttk.Button(bar, text="Start", command=self.toggle)
        self.toggle_button.grid(row=0, column=7, padx=2)
        ttk.Button(bar, text="Step", command=self.single_step).grid(
            row=0, column=8, padx=2
        )
        ttk.Button(bar, text="Reset", command=self.reset).grid(
            row=0, column=9, padx=2
        )
        ttk.Button(bar, text="Quit", command=self.close).grid(
            row=0, column=10, padx=2
        )

    def _build_views(self) -> None:
        panes = ttk.PanedWindow(self.root, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=8, pady=8)
        camera_frame = ttk.LabelFrame(panes, text="Cameras", padding=6)
        state_frame = ttk.LabelFrame(
            panes, text="Robot state and TCP trajectory", padding=6
        )
        panes.add(camera_frame, weight=3)
        panes.add(state_frame, weight=2)
        self.camera_notebook = ttk.Notebook(camera_frame)
        self.camera_notebook.pack(fill="both", expand=True)
        self.state_text = tk.Text(
            state_frame, width=42, height=24, font=("TkFixedFont", 10)
        )
        self.state_text.pack(fill="both", expand=True)
        ttk.Label(state_frame, text="TCP position (XY)").pack(anchor="w", pady=(6, 0))
        self.trajectory_canvas = tk.Canvas(
            state_frame, height=220, background="#f7f9fc", highlightthickness=0
        )
        self.trajectory_canvas.pack(fill="x", expand=False)

    def _build_status(self) -> None:
        self.status_var = tk.StringVar(value="Ready")
        status = ttk.Label(
            self.root, textvariable=self.status_var, anchor="w", padding=8
        )
        status.pack(side="bottom", fill="x")

    def apply_session(self) -> None:
        robot = self.ROBOTS[self.robot_var.get()]
        task = self.task_var.get()
        if task == "handoff" and robot != ["yam", "piper"]:
            messagebox.showerror("Invalid combination", "Handoff requires yam+piper.")
            return
        try:
            new_session = ConsoleSession(
                robot,
                task,
                policy=self.policy_var.get(),
                seed=0,
                image_size=(240, 320),
            )
        except Exception as exc:
            messagebox.showerror("Could not create environment", str(exc))
            return
        previous = self.session
        self.session = new_session
        if previous is not None:
            previous.close()
        self._rebuild_cameras()
        self.status_var.set(f"Loaded {self.robot_var.get()} / {task}")
        self.update_views()

    def _rebuild_cameras(self) -> None:
        for tab in self.camera_notebook.tabs():
            self.camera_notebook.forget(tab)
        self.camera_labels.clear()
        self.camera_photos.clear()
        assert self.session is not None
        for name in self.session.camera_names():
            tab = ttk.Frame(self.camera_notebook)
            self.camera_notebook.add(tab, text=name)
            label = ttk.Label(tab)
            label.pack(fill="both", expand=True)
            self.camera_labels[name] = label

    def toggle(self) -> None:
        if self.session is None:
            return
        self.session.toggle()
        self.toggle_button.configure(text="Pause" if self.session.running else "Start")
        self.status_var.set("Running" if self.session.running else "Paused")

    def single_step(self) -> None:
        if self.session is None:
            return
        self.session.pause()
        self.toggle_button.configure(text="Start")
        self.session.step()
        self.status_var.set("Single step")
        self.update_views()

    def reset(self) -> None:
        if self.session is None:
            return
        self.session.reset()
        self.toggle_button.configure(text="Start")
        self.status_var.set("Reset")
        self.update_views()

    def update_views(self) -> None:
        if self.session is None:
            return
        for name, label in self.camera_labels.items():
            image = self.session.render_camera(name)
            photo = tk.PhotoImage(data=rgb_to_ppm(image), format="PPM")
            self.camera_photos[name] = photo
            label.configure(image=photo)
        states = self.session.robot_state()
        lines = [f"step: {self.session.step_count}", ""]
        for state in states:
            lines.extend(
                [
                    f"[{state['name']}]",
                    "qpos: " + np.array2string(state["qpos"], precision=3),
                    "qvel: " + np.array2string(state["qvel"], precision=3),
                    "tcp:  " + np.array2string(state["tcp_position"], precision=3),
                    f"gripper opening: {state['gripper_opening']:.3f}",
                    "",
                ]
            )
        lines.append("info: " + repr(self.session.last_info))
        self.state_text.configure(state="normal")
        self.state_text.delete("1.0", "end")
        self.state_text.insert("1.0", "\n".join(lines))
        self.state_text.configure(state="disabled")
        self._draw_trajectory()

    def _draw_trajectory(self) -> None:
        assert self.session is not None
        canvas = self.trajectory_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 300)
        height = max(canvas.winfo_height(), 180)
        all_points = [
            point
            for points in self.session.tcp_trajectory.values()
            for point in points
        ]
        if not all_points:
            return
        points = np.asarray(all_points)
        minimum = points[:, :2].min(axis=0) - 0.03
        maximum = points[:, :2].max(axis=0) + 0.03
        span = np.maximum(maximum - minimum, 0.05)
        colors = ("#d62728", "#1f77b4", "#2ca02c")
        for index, (name, trajectory) in enumerate(
            self.session.tcp_trajectory.items()
        ):
            if not trajectory:
                continue
            array = np.asarray(trajectory)[:, :2]
            xy = (array - minimum) / span
            screen = np.column_stack(
                [20 + xy[:, 0] * (width - 40), height - 20 - xy[:, 1] * (height - 40)]
            )
            color = colors[index % len(colors)]
            if len(screen) > 1:
                canvas.create_line(
                    *screen.reshape(-1).tolist(), fill=color, width=2
                )
            x, y = screen[-1]
            canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill=color)

    def tick(self) -> None:
        if self.session is not None and self.session.running:
            alive = self.session.step()
            self.update_views()
            if not alive:
                self.toggle_button.configure(text="Start")
                self.status_var.set("Episode finished")
        self._after_id = self.root.after(33, self.tick)

    def close(self) -> None:
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
        if self.session is not None:
            self.session.close()
        self.root.destroy()


def launch() -> None:
    root = tk.Tk()
    ConsoleApp(root)
    root.mainloop()
