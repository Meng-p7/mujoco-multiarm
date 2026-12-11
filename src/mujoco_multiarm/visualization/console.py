"""Tkinter visual console for the multi-arm simulation platform."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from ..runners.cli import PolicyCompatibilityError
from .session import ConsoleSession

_BACKGROUND = "#f3f5f7"
_CARD = "#ffffff"
_TEXT = "#1f2937"
_MUTED = "#6b7280"
_BORDER = "#d7dce2"
_ACCENT = "#2563eb"
_ACCENT_DARK = "#1d4ed8"
_SUCCESS = "#15803d"
_WARNING = "#b45309"
_CAMERA_BACKGROUND = "#0f172a"
_ROBOT_COLORS = ("#dc2626", "#2563eb", "#16a34a")


def rgb_to_ppm(image: np.ndarray) -> bytes:
    """Encode an RGB uint8 image as a PPM blob supported by Tk PhotoImage."""

    image = np.asarray(image, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("RGB image must have shape (height, width, 3)")
    height, width, _ = image.shape
    return f"P6\n{width} {height}\n255\n".encode("ascii") + image.tobytes()


def _robot_display_name(name: str) -> str:
    return {
        "i2rt_yam": "YAM",
        "piper": "Piper",
        "franka_panda": "Franka",
    }.get(name, name)


def _camera_display_name(name: str) -> str:
    if "overhead" in name:
        return "Overhead"
    base = name.removesuffix("_wrist_cam")
    return f"{_robot_display_name(base)} wrist"


def _format_number(value: float) -> str:
    value = float(value)
    if abs(value) < 0.0005:
        value = 0.0
    return f"{value:.3f}"


def _fit_camera_size(width: int, height: int, overhead: bool) -> tuple[int, int]:
    """Return a 4:3 render size that fits the available panel area."""

    max_width, max_height = (760, 570) if overhead else (520, 390)
    available_width = max(160, min(width - 24, max_width))
    available_height = max(120, min(height - 52, max_height))
    render_width = available_width
    render_height = int(render_width * 3 / 4)
    if render_height > available_height:
        render_height = available_height
        render_width = int(render_height * 4 / 3)
    return render_height, render_width


class ConsoleApp:
    """Dependency-light control surface for beginners."""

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
        self.root.geometry("1480x920")
        self.root.minsize(1180, 760)
        self.root.configure(background=_BACKGROUND)
        self.session: ConsoleSession | None = None
        self.camera_labels: dict[str, tk.Label] = {}
        self.camera_photos: dict[str, tk.PhotoImage] = {}
        self.camera_panels: dict[str, ttk.LabelFrame] = {}
        self.robot_views: dict[str, dict] = {}
        self._after_id: str | None = None
        self._resize_after_id: str | None = None
        self._configure_style()
        self._build_header()
        self._build_controls()
        self._build_views()
        self._build_status()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.apply_session()
        self.camera_container.bind("<Configure>", self._on_camera_resize)
        self.tick()

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=_BACKGROUND)
        style.configure("Card.TFrame", background=_CARD, borderwidth=1, relief="solid")
        style.configure(
            "TLabel",
            background=_BACKGROUND,
            foreground=_TEXT,
            font=("TkDefaultFont", 11),
        )
        style.configure(
            "Card.TLabel",
            background=_CARD,
            foreground=_TEXT,
            font=("TkDefaultFont", 11),
        )
        style.configure(
            "Muted.TLabel",
            background=_CARD,
            foreground=_MUTED,
            font=("TkDefaultFont", 10),
        )
        style.configure(
            "Title.TLabel",
            background=_BACKGROUND,
            foreground=_TEXT,
            font=("TkDefaultFont", 21, "bold"),
        )
        style.configure(
            "Section.TLabel",
            background=_CARD,
            foreground=_TEXT,
            font=("TkDefaultFont", 12, "bold"),
        )
        style.configure(
            "Control.TLabel",
            background=_CARD,
            foreground=_MUTED,
            font=("TkDefaultFont", 10, "bold"),
        )
        style.configure(
            "Status.TLabel",
            background=_BACKGROUND,
            foreground=_ACCENT,
            font=("TkDefaultFont", 12, "bold"),
        )
        style.configure(
            "TaskStatus.TLabel",
            background=_CARD,
            foreground=_ACCENT,
            font=("TkDefaultFont", 18, "bold"),
        )
        style.configure(
            "MetricValue.TLabel",
            background=_CARD,
            foreground=_TEXT,
            font=("TkDefaultFont", 13, "bold"),
        )
        style.configure("Toolbar.TCombobox", font=("TkDefaultFont", 11), padding=5)
        style.configure("Toolbar.TButton", font=("TkDefaultFont", 11), padding=(13, 8))
        style.configure(
            "Accent.TButton",
            font=("TkDefaultFont", 11, "bold"),
            padding=(16, 8),
            background=_ACCENT,
            foreground="white",
        )
        style.configure(
            "Card.TLabelframe",
            background=_CARD,
            bordercolor=_BORDER,
            relief="solid",
            borderwidth=1,
            font=("TkDefaultFont", 12, "bold"),
        )
        style.configure(
            "Card.TLabelframe.Label",
            background=_CARD,
            foreground=_TEXT,
            font=("TkDefaultFont", 12, "bold"),
        )
        style.configure(
            "Treeview",
            background=_CARD,
            fieldbackground=_CARD,
            foreground=_TEXT,
            font=("TkDefaultFont", 10),
            rowheight=25,
        )
        style.configure(
            "Treeview.Heading",
            background="#eef2f6",
            foreground=_TEXT,
            font=("TkDefaultFont", 10, "bold"),
        )
        style.configure("TNotebook", background=_CARD, borderwidth=0)
        style.configure(
            "TNotebook.Tab", font=("TkDefaultFont", 11, "bold"), padding=(14, 7)
        )
        style.map(
            "Accent.TButton",
            background=[("active", _ACCENT_DARK), ("pressed", _ACCENT_DARK)],
            foreground=[("active", "white"), ("pressed", "white")],
        )

    def _build_header(self) -> None:
        header = ttk.Frame(self.root, padding=(18, 12, 18, 4))
        header.pack(side="top", fill="x")
        ttk.Label(header, text="MuJoCo Multiarm", style="Title.TLabel").pack(
            side="left"
        )
        self.run_state_var = tk.StringVar(value="Ready")
        ttk.Label(header, textvariable=self.run_state_var, style="Status.TLabel").pack(
            side="right"
        )

    def _build_controls(self) -> None:
        bar = ttk.Frame(self.root, style="Card.TFrame", padding=12)
        bar.pack(side="top", fill="x", padx=16, pady=(0, 12))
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
            control_column = column * 2
            ttk.Label(bar, text=label, style="Control.TLabel").grid(
                row=0, column=control_column, sticky="w", padx=(0, 6)
            )
            combo = ttk.Combobox(
                bar,
                textvariable=variable,
                values=values,
                state="readonly",
                width=17,
                style="Toolbar.TCombobox",
            )
            combo.grid(row=0, column=control_column + 1, sticky="ew", padx=(0, 18))
        ttk.Button(
            bar, text="Apply", command=self.apply_session, style="Toolbar.TButton"
        ).grid(row=0, column=6, padx=2)
        self.toggle_button = ttk.Button(
            bar, text="Start", command=self.toggle, style="Accent.TButton", width=10
        )
        self.toggle_button.grid(row=0, column=7, padx=2)
        ttk.Button(
            bar, text="Step", command=self.single_step, style="Toolbar.TButton"
        ).grid(row=0, column=8, padx=2)
        ttk.Button(bar, text="Reset", command=self.reset, style="Toolbar.TButton").grid(
            row=0, column=9, padx=2
        )
        ttk.Button(bar, text="Quit", command=self.close, style="Toolbar.TButton").grid(
            row=0, column=10, padx=2
        )

    def _build_views(self) -> None:
        main = ttk.Frame(self.root, padding=(0, 0, 16, 12))
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=4)
        main.columnconfigure(1, weight=0, minsize=390)
        main.rowconfigure(0, weight=1)

        camera_frame = ttk.LabelFrame(
            main, text="Camera views", style="Card.TLabelframe", padding=10
        )
        camera_frame.grid(row=0, column=0, sticky="nsew", padx=(16, 12))
        self.camera_container = ttk.Frame(camera_frame)
        self.camera_container.pack(fill="both", expand=True)
        self.camera_container.pack_propagate(False)

        sidebar = ttk.Frame(main, style="Card.TFrame", padding=12, width=390)
        sidebar.grid(row=0, column=1, sticky="nsew")
        sidebar.pack_propagate(False)
        self._build_task_card(sidebar)
        self._build_robot_card(sidebar)
        self._build_trajectory_card(sidebar)

    def _build_task_card(self, parent: ttk.Frame) -> None:
        card = ttk.LabelFrame(parent, text="Task", style="Card.TLabelframe", padding=12)
        card.pack(fill="x", pady=(0, 10))
        self.task_status_var = tk.StringVar(value="Ready")
        self.task_step_var = tk.StringVar(value="0")
        self.task_success_var = tk.StringVar(value="—")
        self.task_metric_var = tk.StringVar(value="—")
        self.task_status_label = ttk.Label(
            card, textvariable=self.task_status_var, style="TaskStatus.TLabel"
        )
        self.task_status_label.pack(anchor="w")
        metrics = ttk.Frame(card, style="Card.TFrame")
        metrics.pack(fill="x", pady=(10, 0))
        for column, (label, variable) in enumerate(
            (
                ("Step", self.task_step_var),
                ("Success", self.task_success_var),
                ("Distance", self.task_metric_var),
            )
        ):
            ttk.Label(metrics, text=label, style="Muted.TLabel").grid(
                row=0, column=column, sticky="w", padx=(0, 18)
            )
            ttk.Label(metrics, textvariable=variable, style="MetricValue.TLabel").grid(
                row=1, column=column, sticky="w", padx=(0, 18)
            )

    def _build_robot_card(self, parent: ttk.Frame) -> None:
        card = ttk.LabelFrame(
            parent, text="Robots", style="Card.TLabelframe", padding=8
        )
        card.pack(fill="both", expand=True, pady=(0, 10))
        self.robot_notebook = ttk.Notebook(card)
        self.robot_notebook.pack(fill="both", expand=True)

    def _build_trajectory_card(self, parent: ttk.Frame) -> None:
        card = ttk.LabelFrame(
            parent, text="TCP trajectory", style="Card.TLabelframe", padding=8
        )
        card.pack(fill="x")
        self.trajectory_canvas = tk.Canvas(
            card,
            height=170,
            background=_CARD,
            highlightthickness=0,
            borderwidth=0,
        )
        self.trajectory_canvas.pack(fill="x", expand=True)

    def _build_status(self) -> None:
        self.status_var = tk.StringVar(value="Ready")
        status = ttk.Label(
            self.root,
            textvariable=self.status_var,
            anchor="w",
            style="Muted.TLabel",
            padding=(18, 6),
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
                image_size=(360, 480),
            )
        except PolicyCompatibilityError as exc:
            messagebox.showerror(
                "Incompatible expert policy",
                f"{exc}\n\nChoose the random policy for this combination.",
            )
            return
        except Exception as exc:
            messagebox.showerror("Could not create environment", str(exc))
            return
        previous = self.session
        self.session = new_session
        if previous is not None:
            previous.close()
        self._rebuild_cameras()
        self._rebuild_robot_views()
        self.run_state_var.set("Ready")
        self.status_var.set(f"Loaded {self.robot_var.get()} / {task}")
        self.update_views()

    def _rebuild_cameras(self) -> None:
        for child in self.camera_container.winfo_children():
            child.destroy()
        self.camera_labels.clear()
        self.camera_photos.clear()
        self.camera_panels.clear()
        for index in range(12):
            self.camera_container.rowconfigure(index, weight=0)
            self.camera_container.columnconfigure(index, weight=0)
        assert self.session is not None
        names = self.session.camera_names()
        if not names:
            return
        overhead = [name for name in names if "overhead" in name]
        ordered = overhead + [name for name in names if name not in overhead]
        if len(ordered) == 2:
            positions = {ordered[0]: (0, 0, 1, 1), ordered[1]: (0, 1, 1, 1)}
            self.camera_container.rowconfigure(0, weight=1)
            self.camera_container.columnconfigure(0, weight=1)
            self.camera_container.columnconfigure(1, weight=1)
        elif len(ordered) >= 3:
            positions = {ordered[0]: (0, 0, 2, 1)}
            for index, name in enumerate(ordered[1:]):
                positions[name] = (index, 1, 1, 1)
            self.camera_container.rowconfigure(0, weight=1)
            self.camera_container.rowconfigure(1, weight=1)
            self.camera_container.columnconfigure(0, weight=3)
            self.camera_container.columnconfigure(1, weight=2)
        else:
            positions = {ordered[0]: (0, 0, 1, 1)}
            self.camera_container.rowconfigure(0, weight=1)
            self.camera_container.columnconfigure(0, weight=1)
        for name, (row, column, rowspan, columnspan) in positions.items():
            panel = ttk.LabelFrame(
                self.camera_container,
                text=_camera_display_name(name),
                style="Card.TLabelframe",
                padding=6,
            )
            panel.grid(
                row=row,
                column=column,
                rowspan=rowspan,
                columnspan=columnspan,
                sticky="nsew",
                padx=4,
                pady=4,
            )
            panel.pack_propagate(False)
            label = tk.Label(
                panel,
                background=_CAMERA_BACKGROUND,
                borderwidth=0,
                highlightthickness=0,
            )
            label.pack(fill="both", expand=True)
            self.camera_panels[name] = panel
            self.camera_labels[name] = label

    def _rebuild_robot_views(self) -> None:
        for child in self.robot_notebook.winfo_children():
            child.destroy()
        self.robot_views.clear()
        assert self.session is not None
        for name, robot in self.session.env.robots.items():
            tab = ttk.Frame(self.robot_notebook, padding=10)
            self.robot_notebook.add(tab, text=_robot_display_name(name))
            ttk.Label(tab, text="End effector", style="Section.TLabel").grid(
                row=0, column=0, columnspan=3, sticky="w", pady=(0, 6)
            )
            tcp_vars = []
            for column, axis in enumerate("XYZ"):
                ttk.Label(tab, text=axis, style="Muted.TLabel").grid(
                    row=1, column=column, sticky="w", padx=(0, 8)
                )
                variable = tk.StringVar(value="0.000")
                ttk.Label(tab, textvariable=variable, style="MetricValue.TLabel").grid(
                    row=2, column=column, sticky="w", padx=(0, 8)
                )
                tcp_vars.append(variable)
            ttk.Label(tab, text="Gripper", style="Muted.TLabel").grid(
                row=3, column=0, sticky="w", pady=(12, 4)
            )
            gripper_var = tk.StringVar(value="100%")
            ttk.Label(tab, textvariable=gripper_var, style="MetricValue.TLabel").grid(
                row=3, column=2, sticky="e"
            )
            gripper_bar = ttk.Progressbar(tab, maximum=100, mode="determinate")
            gripper_bar.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(0, 10))
            ttk.Label(tab, text="Joints", style="Section.TLabel").grid(
                row=5, column=0, columnspan=3, sticky="w", pady=(4, 6)
            )
            table_frame = ttk.Frame(tab, style="Card.TFrame")
            table_frame.grid(row=6, column=0, columnspan=3, sticky="nsew")
            table_frame.rowconfigure(0, weight=1)
            table_frame.columnconfigure(0, weight=1)
            table = ttk.Treeview(
                table_frame,
                columns=("joint", "position"),
                show="headings",
                height=7,
            )
            table.heading("joint", text="Joint")
            table.heading("position", text="Position")
            table.column("joint", width=104, anchor="w")
            table.column("position", width=128, anchor="e")
            table.grid(row=0, column=0, sticky="nsew")
            tab.rowconfigure(6, weight=1)
            self.robot_views[name] = {
                "table": table,
                "tcp_vars": tcp_vars,
                "gripper_var": gripper_var,
                "gripper_bar": gripper_bar,
                "joint_names": list(robot.spec.joints),
            }

    def _on_camera_resize(self, _event: tk.Event) -> None:
        if self._resize_after_id is not None:
            self.root.after_cancel(self._resize_after_id)
        self._resize_after_id = self.root.after(80, self.update_views)

    def toggle(self) -> None:
        if self.session is None:
            return
        if self.session.episode_done:
            messagebox.showinfo(
                "Episode finished", "Reset before starting a new episode."
            )
            return
        self.session.toggle()
        self.toggle_button.configure(text="Pause" if self.session.running else "Start")
        self.run_state_var.set("Running" if self.session.running else "Paused")
        self.status_var.set("Running" if self.session.running else "Paused")

    def single_step(self) -> None:
        if self.session is None:
            return
        self.session.pause()
        self.toggle_button.configure(text="Start")
        try:
            alive = self.session.step()
        except RuntimeError as exc:
            messagebox.showinfo("Reset required", str(exc))
            self.run_state_var.set("Finished")
            self.status_var.set("Reset required")
            self.update_views()
            return
        self.run_state_var.set("Running" if alive else "Finished")
        self.status_var.set("Single step")
        self.update_views()

    def reset(self) -> None:
        if self.session is None:
            return
        self.session.reset()
        self.toggle_button.configure(text="Start")
        self.run_state_var.set("Ready")
        self.status_var.set("Reset")
        self.update_views()

    def update_views(self) -> None:
        if self.session is None:
            return
        for name, label in self.camera_labels.items():
            panel = self.camera_panels[name]
            height, width = _fit_camera_size(
                panel.winfo_width(),
                panel.winfo_height(),
                overhead="overhead" in name,
            )
            image = self.session.render_camera(name, height, width)
            photo = tk.PhotoImage(data=rgb_to_ppm(image), format="PPM")
            self.camera_photos[name] = photo
            label.configure(image=photo)
        self._update_task_card()
        self._update_robot_cards()
        self._draw_trajectory()

    def _update_task_card(self) -> None:
        assert self.session is not None
        info = self.session.last_info
        if info.get("success"):
            status, color = "Success", _SUCCESS
        elif self.session.running:
            status, color = "Running", _ACCENT
        elif self.session.episode_done:
            status, color = "Finished", _WARNING
        elif self.session.step_count == 0:
            status, color = "Ready", _ACCENT
        else:
            status, color = "Paused", _WARNING
        self.task_status_var.set(status)
        self.task_status_label.configure(foreground=color)
        self.task_step_var.set(str(self.session.step_count))
        self.task_success_var.set("Yes" if info.get("success") else "No")
        distance = info.get("object_target_distance")
        if distance is None:
            distance = info.get("object_target_xy_distance")
        if distance is None:
            distance = info.get("tip_to_socket_dist")
        self.task_metric_var.set(
            "—" if distance is None else f"{float(distance):.3f} m"
        )

    def _update_robot_cards(self) -> None:
        assert self.session is not None
        for state in self.session.robot_state():
            view = self.robot_views[state["name"]]
            table = view["table"]
            table.delete(*table.get_children())
            for index, (joint, position, velocity) in enumerate(
                zip(
                    view["joint_names"],
                    state["qpos"],
                    state["qvel"],
                    strict=True,
                )
            ):
                table.insert(
                    "",
                    "end",
                    values=(joint, _format_number(position)),
                )
            for variable, value in zip(
                view["tcp_vars"], state["tcp_position"], strict=True
            ):
                variable.set(f"{float(value): .3f}")
            opening = float(state["gripper_opening"])
            view["gripper_var"].set(f"{opening * 100:3.0f}%")
            view["gripper_bar"]["value"] = opening * 100

    def _draw_trajectory(self) -> None:
        assert self.session is not None
        canvas = self.trajectory_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 320)
        height = max(canvas.winfo_height(), 150)
        for index in range(5):
            x = 20 + index * (width - 40) / 4
            y = 20 + index * (height - 40) / 4
            canvas.create_line(x, 20, x, height - 20, fill="#e5e7eb")
            canvas.create_line(20, y, width - 20, y, fill="#e5e7eb")
        all_points = [
            point for points in self.session.tcp_trajectory.values() for point in points
        ]
        if not all_points:
            return
        points = np.asarray(all_points)[:, :2]
        minimum = points.min(axis=0)
        maximum = points.max(axis=0)
        center = (minimum + maximum) / 2
        span = max(float(np.max(maximum - minimum)), 0.05) * 1.15
        xmin, xmax = center[0] - span / 2, center[0] + span / 2
        ymin, ymax = center[1] - span / 2, center[1] + span / 2
        legend_x = 24
        for index, (name, trajectory) in enumerate(self.session.tcp_trajectory.items()):
            color = _ROBOT_COLORS[index % len(_ROBOT_COLORS)]
            canvas.create_line(
                legend_x,
                12,
                legend_x + 18,
                12,
                fill=color,
                width=3,
            )
            canvas.create_text(
                legend_x + 24,
                12,
                text=_robot_display_name(name),
                anchor="w",
                fill=_TEXT,
                font=("TkDefaultFont", 9),
            )
            legend_x += 110
            if not trajectory:
                continue
            array = np.asarray(trajectory)[:, :2]
            x = 20 + (array[:, 0] - xmin) / (xmax - xmin) * (width - 40)
            y = height - 20 - (array[:, 1] - ymin) / (ymax - ymin) * (height - 40)
            screen = np.column_stack([x, y])
            if len(screen) > 1:
                canvas.create_line(
                    *screen.reshape(-1).tolist(),
                    fill=color,
                    width=3,
                )
            px, py = screen[-1]
            canvas.create_oval(
                px - 5,
                py - 5,
                px + 5,
                py + 5,
                fill=color,
                outline=_CARD,
                width=1,
            )
        canvas.create_text(
            width - 22,
            height - 22,
            text="X / Y",
            anchor="se",
            fill=_MUTED,
            font=("TkDefaultFont", 9),
        )

    def tick(self) -> None:
        if self.session is not None and self.session.running:
            alive = self.session.step()
            self.update_views()
            if not alive:
                self.toggle_button.configure(text="Start")
                self.run_state_var.set("Finished")
                self.status_var.set("Episode finished")
        self._after_id = self.root.after(40, self.tick)

    def close(self) -> None:
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
        if self._resize_after_id is not None:
            self.root.after_cancel(self._resize_after_id)
        if self.session is not None:
            self.session.close()
        self.root.destroy()


def launch() -> None:
    root = tk.Tk()
    ConsoleApp(root)
    root.mainloop()
