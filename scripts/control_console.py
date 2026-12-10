#!/usr/bin/env python3
"""Launch the visual multi-arm control console."""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

from mujoco_multiarm.visualization import ConsoleApp, launch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.smoke_test:
        import tkinter as tk

        root = tk.Tk()
        app = ConsoleApp(root)
        app.single_step()
        assert app.session is not None
        assert app.session.step_count == 1
        assert app.camera_labels
        root.update_idletasks()
        root.destroy()
        print("console smoke test passed")
        return
    launch()


if __name__ == "__main__":
    main()
