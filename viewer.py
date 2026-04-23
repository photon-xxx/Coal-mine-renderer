"""
Interactive CoalMineRenderer viewer.

Spawns `CoalMineRenderer.exe --server` once and drives it over stdin/stdout.
Provides an orbit camera with mouse-drag rotation, wheel zoom, and
middle/right-click pan. The CUDA context persists for the whole session, so
typical per-frame latency is just the preview kernel (< 100 ms).

Usage
-----
    python viewer.py                               # defaults to scene m7 (with fog)
    python viewer.py --scene m6                    # alternate scene, no volumetric fog
    python viewer.py --width 640 --height 480
    python viewer.py --exe ./CoalMineRenderer.exe

Dependencies: Python 3 stdlib only. tkinter's PhotoImage reads PPM natively,
so no pip install is required.
"""

from __future__ import annotations

import argparse
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from tkinter import simpledialog, messagebox


# --------------------------------------------------------------------------
# Orbit camera — spherical coordinates around a look-at point.
# --------------------------------------------------------------------------
@dataclass
class OrbitCam:
    tx: float = -0.5
    ty: float = 0.9
    tz: float = -4.0
    radius: float = 5.5
    # theta: azimuth around +Y (0 = +Z).
    # phi: elevation above XZ-plane (0 = level, +pi/2 = straight down-looking).
    theta: float = math.radians(165.0)
    phi: float = math.radians(8.0)
    fov: float = 65.0

    def position(self) -> tuple[float, float, float]:
        ct, st = math.cos(self.theta), math.sin(self.theta)
        cp, sp = math.cos(self.phi), math.sin(self.phi)
        x = self.tx + self.radius * cp * st
        y = self.ty + self.radius * sp
        z = self.tz + self.radius * cp * ct
        return x, y, z

    def lookat(self) -> tuple[float, float, float]:
        return self.tx, self.ty, self.tz

    def right_up(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Camera right/up vectors in world space (for screen-space panning)."""
        px, py, pz = self.position()
        fx, fy, fz = self.tx - px, self.ty - py, self.tz - pz
        fl = math.sqrt(fx * fx + fy * fy + fz * fz) or 1.0
        fx, fy, fz = fx / fl, fy / fl, fz / fl
        # right = up_world x forward
        rx = 1.0 * fz - 0.0 * fy
        ry = 0.0 * fx - 0.0 * fz
        rz = 0.0 * fy - 1.0 * fx
        rl = math.sqrt(rx * rx + ry * ry + rz * rz) or 1.0
        rx, ry, rz = rx / rl, ry / rl, rz / rl
        # up = forward x right
        upx = fy * rz - fz * ry
        upy = fz * rx - fx * rz
        upz = fx * ry - fy * rx
        return (rx, ry, rz), (upx, upy, upz)


# --------------------------------------------------------------------------
# Render server wrapper — talks line protocol with CoalMineRenderer --server.
# --------------------------------------------------------------------------
class RenderServer:
    def __init__(self, exe: str, scene: str, config: str | None, texdir: str,
                 ready_timeout: float = 300.0,
                 preview_spp: int = 4, preview_depth: int = 2):
        cmd = [exe, "--server", "--scene", scene, "--texdir", texdir,
               "--preview-spp", str(preview_spp),
               "--preview-depth", str(preview_depth)]
        if config:
            cmd += ["--config", config]
        self.cmd = cmd
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._drain_stderr()
        self._await_ready(ready_timeout)

    def _drain_stderr(self) -> None:
        def worker():
            assert self.proc.stderr is not None
            for ln in self.proc.stderr:
                sys.stderr.write(f"[renderer] {ln}")
        threading.Thread(target=worker, daemon=True).start()

    def _await_ready(self, timeout: float) -> None:
        assert self.proc.stdout is not None
        t0 = time.time()
        deadline = t0 + timeout
        # stdout.readline() blocks; we drop into it as long as the child is
        # alive. When getline() returns "" the child has exited.
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"renderer exited (code {self.proc.returncode}) before READY. "
                    f"See [renderer] lines above for details."
                )
            ln = self.proc.stdout.readline()
            if not ln:
                raise RuntimeError("renderer exited before READY")
            ln = ln.strip()
            if ln == "READY":
                sys.stderr.write(f"[viewer] renderer ready in {time.time() - t0:.1f}s\n")
                return
            sys.stderr.write(f"[renderer] {ln}\n")
        raise RuntimeError(
            f"renderer did not become READY within {timeout:.0f}s. "
            f"Check [renderer] stderr lines: the scene build or BVH may be slow. "
            f"You can raise the limit with `python viewer.py --ready-timeout 600`."
        )

    def render(self, w: int, h: int, cam: OrbitCam, out_path: str) -> tuple[bool, str]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        px, py, pz = cam.position()
        lx, ly, lz = cam.lookat()
        line = (
            f"render {w} {h} "
            f"{px:.4f} {py:.4f} {pz:.4f} "
            f"{lx:.4f} {ly:.4f} {lz:.4f} "
            f"{cam.fov:.3f} {out_path}\n"
        )
        try:
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            return False, f"pipe closed: {e}"

        resp = self.proc.stdout.readline().strip()
        if resp.startswith("OK "):
            return True, resp
        return False, resp or "no response"

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


# --------------------------------------------------------------------------
# Tkinter viewer window.
# --------------------------------------------------------------------------
class ViewerApp:
    def __init__(self, args):
        self.args = args
        self.cam = OrbitCam(fov=args.fov)

        self.tmpdir = tempfile.mkdtemp(prefix="coalmine_viewer_")
        # Double-buffer to avoid tkinter reading a half-written file mid-swap.
        self.frame_paths = [
            os.path.join(self.tmpdir, "frame_a.ppm").replace("\\", "/"),
            os.path.join(self.tmpdir, "frame_b.ppm").replace("\\", "/"),
        ]
        self._ping = 0

        self.server = RenderServer(
            args.exe, args.scene, args.config, args.texdir,
            ready_timeout=args.ready_timeout,
            preview_spp=args.preview_spp,
            preview_depth=args.preview_depth,
        )

        self.root = tk.Tk()
        self.root.title(
            f"CoalMineRenderer — {args.scene}  "
            f"(drag=orbit · wheel=zoom · mid/right=pan · WASD/QE=fly · Shift=fast · Alt=slow)"
        )
        self.root.configure(bg="#101010")

        self.status_var = tk.StringVar(value="initializing…")
        self.canvas = tk.Canvas(
            self.root, width=args.width, height=args.height,
            bg="#000000", highlightthickness=0, cursor="fleur"
        )
        self.canvas.pack()

        # Toolbar with action buttons.
        toolbar = tk.Frame(self.root, bg="#101010")
        toolbar.pack(fill="x")
        def _btn(parent, text, cmd):
            return tk.Button(
                parent, text=text, command=cmd,
                bg="#202020", fg="#e8e8e8", activebackground="#303030",
                activeforeground="#ffffff", relief="flat", padx=10, pady=2,
            )

        _btn(toolbar, "Save Render… (F2)", self.save_render).pack(side="left", padx=4, pady=4)
        _btn(toolbar, "HQ 1080p (F5)", lambda: self.save_render_preset(1920, 1080, 1024)).pack(side="left", padx=2, pady=4)
        _btn(toolbar, "HQ 2K (F6)",    lambda: self.save_render_preset(2560, 1440, 1536)).pack(side="left", padx=2, pady=4)
        _btn(toolbar, "HQ 4K (F7)",    lambda: self.save_render_preset(3840, 2160, 2048)).pack(side="left", padx=2, pady=4)
        tk.Frame(toolbar, width=16, bg="#101010").pack(side="left")
        _btn(toolbar, "Set as Default Cam (F3)", self.set_default_cam).pack(side="left", padx=4, pady=4)
        _btn(toolbar, "Print Cam (Enter)", self.print_cam).pack(side="left", padx=4, pady=4)
        _btn(toolbar, "Reset (R)", self.reset_cam).pack(side="left", padx=4, pady=4)

        status = tk.Label(
            self.root, textvariable=self.status_var,
            bg="#101010", fg="#cccccc", anchor="w", padx=8, font=("Consolas", 9)
        )
        status.pack(fill="x")

        self.photo: tk.PhotoImage | None = None
        self.image_id = self.canvas.create_image(
            args.width // 2, args.height // 2, anchor="center"
        )

        self.canvas.bind("<ButtonPress-1>", self.on_drag_start)
        self.canvas.bind("<B1-Motion>", self.on_lmb_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<ButtonPress-2>", self.on_drag_start)
        self.canvas.bind("<B2-Motion>", self.on_pan_drag)
        self.canvas.bind("<ButtonRelease-2>", self.on_release)
        self.canvas.bind("<ButtonPress-3>", self.on_drag_start)
        self.canvas.bind("<B3-Motion>", self.on_pan_drag)
        self.canvas.bind("<ButtonRelease-3>", self.on_release)
        self.canvas.bind("<MouseWheel>", self.on_wheel)                    # Windows/Mac
        self.canvas.bind("<Button-4>", lambda e: self._zoom(0.9))          # Linux up
        self.canvas.bind("<Button-5>", lambda e: self._zoom(1.1))          # Linux down

        # --- keyboard: discrete actions vs held-keys fly controls --------
        # KeyPress calls on_key for one-shot actions (S/D/R/Enter/+/-), and
        # separately adds motion keys to held_keys; the _tick loop integrates
        # motion every ~30 ms so holding W glides smoothly.
        self.held_keys: set[str] = set()
        self._motion_keys = {"w", "a", "s", "d", "q", "e",
                             "Up", "Down", "Left", "Right"}
        self.root.bind("<KeyPress>", self.on_key_press)
        self.root.bind("<KeyRelease>", self.on_key_release)
        self.root.bind("<Control-s>", lambda e: self.save_render())
        self.root.bind("<Control-S>", lambda e: self.save_render())
        self.root.bind("<Control-d>", lambda e: self.set_default_cam())
        self.root.bind("<Control-D>", lambda e: self.set_default_cam())
        self.canvas.focus_set()

        # Worker thread serializes render requests so bursty mouse events
        # don't saturate the renderer's stdin. The queue holds at most one
        # pending request and is overwritten on the fly.
        self.q: queue.Queue = queue.Queue(maxsize=1)
        self.worker_alive = True
        threading.Thread(target=self._render_worker, daemon=True).start()

        self.drag_last = (0, 0)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Fly-cam tick: 30 ms (~33 Hz) motion integration.
        self.root.after(30, self._tick)

        self.request_render()

    # ---------- input handlers ----------
    def on_drag_start(self, e): self.drag_last = (e.x, e.y)

    def on_lmb_drag(self, e):
        dx, dy = e.x - self.drag_last[0], e.y - self.drag_last[1]
        self.drag_last = (e.x, e.y)
        self.cam.theta -= dx * 0.008
        self.cam.phi = max(-math.radians(85),
                           min(math.radians(85), self.cam.phi + dy * 0.008))
        self.request_render(live=True)

    def on_pan_drag(self, e):
        dx, dy = e.x - self.drag_last[0], e.y - self.drag_last[1]
        self.drag_last = (e.x, e.y)
        (rx, ry, rz), (ux, uy, uz) = self.cam.right_up()
        k = self.cam.radius * 0.0025
        self.cam.tx += (-rx * dx + ux * dy) * k
        self.cam.ty += (-ry * dx + uy * dy) * k
        self.cam.tz += (-rz * dx + uz * dy) * k
        self.request_render(live=True)

    def on_wheel(self, e):
        self._zoom(0.9 if e.delta > 0 else 1.1)

    def _zoom(self, factor: float):
        self.cam.radius = max(0.3, min(80.0, self.cam.radius * factor))
        self.request_render(live=True)

    def on_release(self, _e):
        self.request_render()

    def on_key_press(self, e):
        k = e.keysym
        # Normalize letters so Shift+W still moves (Tk reports "W" then).
        tag = k.lower() if len(k) == 1 and k.isalpha() else k
        if tag in self._motion_keys:
            self.held_keys.add(tag)
            return
        if k in ("Shift_L", "Shift_R"):
            self.held_keys.add("shift"); return
        if k in ("Alt_L", "Alt_R"):
            self.held_keys.add("alt"); return
        # One-shot actions — S/D are now movement keys, so use F2/F3 and
        # Ctrl+S / Ctrl+D for the save / default-cam shortcuts.
        if tag == "r":
            self.reset_cam()
        elif k in ("plus", "equal"):
            self.cam.fov = max(20.0, self.cam.fov - 3.0); self.request_render()
        elif k == "minus":
            self.cam.fov = min(110.0, self.cam.fov + 3.0); self.request_render()
        elif k == "Return":
            self.print_cam()
        elif k == "F2":
            self.save_render()
        elif k == "F3":
            self.set_default_cam()
        elif k == "F5":
            self.save_render_preset(1920, 1080, 1024)
        elif k == "F6":
            self.save_render_preset(2560, 1440, 1536)
        elif k == "F7":
            self.save_render_preset(3840, 2160, 2048)

    def on_key_release(self, e):
        k = e.keysym
        tag = k.lower() if len(k) == 1 and k.isalpha() else k
        self.held_keys.discard(tag)
        if k in ("Shift_L", "Shift_R"): self.held_keys.discard("shift")
        if k in ("Alt_L", "Alt_R"):     self.held_keys.discard("alt")

    # ---------- fly-cam integrator --------------------------------------
    def _tick(self):
        """Runs ~33 Hz. Translates the orbit pivot (tx,ty,tz) in camera
        space for held WASD/QE/arrow keys, then requests a live re-render
        if anything moved."""
        if not self.worker_alive:
            return
        try:
            moved = self._apply_fly_motion()
            if moved:
                self.request_render(live=True)
        finally:
            # Reschedule regardless of errors so the UI stays responsive.
            try:
                self.root.after(30, self._tick)
            except RuntimeError:
                pass

    def _apply_fly_motion(self) -> bool:
        held = self.held_keys
        if not held:
            return False

        # Horizontal forward/right derived from azimuth only: avoids the
        # vertical sliding you'd get from using the pitched forward vector.
        st, ct = math.sin(self.cam.theta), math.cos(self.cam.theta)
        fwd_x, fwd_z = -st, -ct          # horizontal forward (toward look-at)
        rgt_x, rgt_z =  ct, -st          # right = world_up × fwd

        # Base speed scales with orbit radius so movement feels consistent
        # whether you're zoomed in on a drum tooth or pulled way back.
        speed = 0.04 * max(0.5, self.cam.radius / 4.0)
        if "shift" in held: speed *= 3.5
        if "alt"   in held: speed *= 0.3

        dx = dy = dz = 0.0
        # Forward/back.
        if "w" in held or "Up"    in held: dx += fwd_x * speed; dz += fwd_z * speed
        if "s" in held or "Down"  in held: dx -= fwd_x * speed; dz -= fwd_z * speed
        # Strafe.
        if "d" in held or "Right" in held: dx += rgt_x * speed; dz += rgt_z * speed
        if "a" in held or "Left"  in held: dx -= rgt_x * speed; dz -= rgt_z * speed
        # Vertical.
        if "e" in held: dy += speed
        if "q" in held: dy -= speed

        if dx == 0.0 and dy == 0.0 and dz == 0.0:
            return False
        self.cam.tx += dx
        self.cam.ty += dy
        self.cam.tz += dz
        return True

    def reset_cam(self):
        self.cam = OrbitCam(fov=self.args.fov)
        self.request_render()

    def print_cam(self):
        px, py, pz = self.cam.position()
        lx, ly, lz = self.cam.lookat()
        msg = (
            f"cam_pos    {px:.3f} {py:.3f} {pz:.3f}\n"
            f"cam_lookat {lx:.3f} {ly:.3f} {lz:.3f}\n"
            f"cam_fov    {self.cam.fov:.1f}"
        )
        sys.stdout.write(msg + "\n")
        sys.stdout.flush()
        self.status_var.set("cam printed to stdout — " + msg.replace("\n", " | "))

    # ---------- persist current camera to scene config ----------
    def set_default_cam(self):
        """Rewrite the cam_pos / cam_lookat / cam_fov lines in the scene
        config so the next offline render uses the viewer's current camera.
        If the config has no such lines yet, they are appended near the top."""
        cfg_path = self.args.config or "config/mine_scene.cfg"
        if not os.path.exists(cfg_path):
            messagebox.showerror("Config not found", f"Cannot find: {cfg_path}")
            return

        px, py, pz = self.cam.position()
        lx, ly, lz = self.cam.lookat()
        new_lines = {
            "cam_pos":    f"cam_pos          {px:.4f}  {py:.4f}  {pz:.4f}",
            "cam_lookat": f"cam_lookat       {lx:.4f}  {ly:.4f}  {lz:.4f}",
            "cam_fov":    f"cam_fov          {self.cam.fov:.3f}",
        }

        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                src = f.read()
        except OSError as e:
            messagebox.showerror("Read failed", str(e))
            return

        lines = src.splitlines()
        replaced = {k: False for k in new_lines}
        for i, ln in enumerate(lines):
            s = ln.lstrip()
            if s.startswith("#") or not s:
                continue
            key = s.split(None, 1)[0]
            if key in new_lines and not replaced[key]:
                lines[i] = new_lines[key]
                replaced[key] = True

        missing = [k for k, ok in replaced.items() if not ok]
        if missing:
            insert_idx = 0
            for i, ln in enumerate(lines):
                s = ln.lstrip()
                if s and not s.startswith("#"):
                    insert_idx = i
                    break
            for k in reversed(missing):
                lines.insert(insert_idx, new_lines[k])

        try:
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError as e:
            messagebox.showerror("Write failed", str(e))
            return

        self.status_var.set(
            f"default cam saved → {cfg_path}  |  "
            f"pos=({px:.2f},{py:.2f},{pz:.2f}) "
            f"look=({lx:.2f},{ly:.2f},{lz:.2f}) fov={self.cam.fov:.1f}"
        )

    # ---------- offline high-quality render ----------
    def save_render_preset(self, w: int, h: int, spp: int):
        """One-click preset: skip the dialog, render at (w, h, spp) from the
        viewer's current camera. Status-bar feedback + background process."""
        if getattr(self, "_save_in_flight", False):
            messagebox.showinfo("Render in progress",
                                "A high-quality render is already running.")
            return
        self._launch_offline_render(w, h, spp)

    def save_render(self):
        """Spawn a fresh CoalMineRenderer process in offline (full PT) mode
        with the viewer's current camera baked in via --cam-* CLI args."""
        if getattr(self, "_save_in_flight", False):
            messagebox.showinfo("Render in progress",
                                "A high-quality render is already running.")
            return

        # Quick parameter dialog (single line: WxH SPP filename).
        defaults = f"{self.args.save_width}x{self.args.save_height}  {self.args.save_spp}"
        params = simpledialog.askstring(
            "Save Render",
            "Format:  WIDTHxHEIGHT  SPP   (e.g.  1920x1080  512)\n"
            "Output goes to: output/snap_<timestamp>.png",
            initialvalue=defaults, parent=self.root,
        )
        if not params:
            return
        try:
            res, spp_s = params.strip().split()
            w_s, h_s = res.lower().split("x")
            w, h, spp = int(w_s), int(h_s), int(spp_s)
            if w <= 0 or h <= 0 or spp <= 0:
                raise ValueError("must be positive")
        except Exception as e:
            messagebox.showerror("Bad input", f"Could not parse: {params!r}\n{e}")
            return

        self._launch_offline_render(w, h, spp)

    def _launch_offline_render(self, w: int, h: int, spp: int):
        """Spawn the C++ renderer in offline (full PT) mode with the
        viewer's current camera baked in via --cam-* CLI args. Shared by
        the free-form Save Render dialog and the HQ preset buttons."""
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join("output", f"snap_{self.args.scene}_{ts}.png")
        os.makedirs("output", exist_ok=True)

        px, py, pz = self.cam.position()
        lx, ly, lz = self.cam.lookat()
        cmd = [
            self.args.exe,
            "--scene", self.args.scene,
            "--width", str(w), "--height", str(h),
            "--spp", str(spp),
            "--texdir", self.args.texdir,
            "--cam-pos", f"{px:.4f}", f"{py:.4f}", f"{pz:.4f}",
            "--cam-lookat", f"{lx:.4f}", f"{ly:.4f}", f"{lz:.4f}",
            "--cam-fov", f"{self.cam.fov:.3f}",
            "--output", out_path,
        ]
        if self.args.config:
            cmd += ["--config", self.args.config]

        self._save_in_flight = True
        self.status_var.set(f"rendering → {out_path}  ({w}x{h}, spp={spp})…")
        threading.Thread(
            target=self._save_render_worker, args=(cmd, out_path), daemon=True
        ).start()

    def _save_render_worker(self, cmd: list[str], out_path: str):
        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, check=False
            )
            dt = time.time() - t0
            if proc.returncode == 0 and os.path.exists(out_path):
                msg = f"saved {out_path}  ({dt:.1f}s)"
            else:
                tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
                msg = f"render FAILED (exit {proc.returncode}): " + " | ".join(tail)
        except Exception as e:
            msg = f"render exception: {e}"
        finally:
            self._save_in_flight = False
        try:
            self.root.after(0, self.status_var.set, msg)
        except RuntimeError:
            pass

    # ---------- render pipeline ----------
    def request_render(self, live: bool = False):
        try:
            self.q.put_nowait(live)
        except queue.Full:
            # Replace pending so we always render the latest state.
            try: self.q.get_nowait()
            except queue.Empty: pass
            try: self.q.put_nowait(live)
            except queue.Full: pass

    def _render_worker(self):
        while self.worker_alive:
            try:
                live = self.q.get(timeout=0.25)
            except queue.Empty:
                continue

            w, h = self.args.width, self.args.height
            cam_snap = OrbitCam(**self.cam.__dict__)
            self._ping ^= 1
            out = self.frame_paths[self._ping]
            ok, resp = self.server.render(w, h, cam_snap, out)
            if not ok:
                try:
                    self.root.after(0, self.status_var.set, f"render err: {resp}")
                except RuntimeError:
                    break
                continue

            try:
                self.root.after(0, self._display_frame, resp, live, out)
            except RuntimeError:
                break

    def _display_frame(self, resp: str, live: bool, path: str):
        try:
            new_photo = tk.PhotoImage(file=path)
        except tk.TclError as e:
            self.status_var.set(f"image load err: {e}")
            return
        self.photo = new_photo
        self.canvas.itemconfigure(self.image_id, image=self.photo)
        parts = resp.split()
        ms = parts[-1] if len(parts) >= 3 else "?"
        tag = "live" if live else "idle"
        self.status_var.set(
            f"[{tag}] {ms}ms | "
            f"tgt=({self.cam.tx:+.2f},{self.cam.ty:+.2f},{self.cam.tz:+.2f}) "
            f"θ={math.degrees(self.cam.theta):+.1f}° "
            f"φ={math.degrees(self.cam.phi):+.1f}° "
            f"r={self.cam.radius:.2f} fov={self.cam.fov:.1f}  | "
            f"WASD/QE=fly  Shift=fast  Alt=slow  drag=orbit  wheel=zoom  "
            f"F2=save  F5/F6/F7=HQ 1080p/2K/4K  R=reset"
        )

    # ---------- lifecycle ----------
    def on_close(self):
        if not self.worker_alive:
            return
        self.worker_alive = False
        try: self.server.close()
        except Exception: pass
        try: self.root.destroy()
        except Exception: pass

    def run(self):
        self.root.mainloop()


def main():
    ap = argparse.ArgumentParser(description="CoalMineRenderer interactive viewer")
    ap.add_argument("--exe",
                    default=os.environ.get("COALMINE_EXE", "CoalMineRenderer.exe"),
                    help="path to the CoalMineRenderer executable")
    ap.add_argument("--scene", default="m7",
                    help="scene id (m7 is the main mine scene with volumetric "
                         "fog/Tyndall; m6/m8/m9 are alternates)")
    ap.add_argument("--config", default="",
                    help="explicit scene config; empty = let renderer auto-load for m6-m9")
    ap.add_argument("--texdir", default="textures/")
    ap.add_argument("--width", type=int, default=480,
                    help="preview canvas width (live viewer)")
    ap.add_argument("--height", type=int, default=360,
                    help="preview canvas height (live viewer)")
    ap.add_argument("--fov", type=float, default=65.0)
    ap.add_argument("--save-width", type=int, default=1280,
                    help="default width prefilled in the Save Render dialog")
    ap.add_argument("--save-height", type=int, default=720,
                    help="default height prefilled in the Save Render dialog")
    ap.add_argument("--save-spp", type=int, default=512,
                    help="default SPP prefilled in the Save Render dialog")
    ap.add_argument("--ready-timeout", type=float, default=300.0,
                    help="seconds to wait for the renderer server to finish "
                         "loading textures + building BVH before giving up "
                         "(default 300s; raise this if you see timeouts)")
    ap.add_argument("--preview-spp", type=int, default=4,
                    help="SPP for interactive preview; 0 = fast geometry-only "
                         "headlight (no fog), >=1 = real path tracing with the "
                         "scene's volumetric fog (default 4).")
    ap.add_argument("--preview-depth", type=int, default=2,
                    help="max bounces for PT preview (default 2; raise to 3-4 "
                         "for better indirect / fog quality, at ~linear cost)")
    args = ap.parse_args()

    if args.config and not os.path.exists(args.config):
        sys.stderr.write(f"[viewer] config not found, ignoring: {args.config}\n")
        args.config = ""
    if not args.config:
        # Same auto-load rule the C++ renderer uses for m6-m9 scenes so
        # "Set as Default Cam" knows which file to rewrite.
        auto = "config/mine_scene.cfg"
        args.config = auto if (args.scene in ("m6", "m7", "m8", "m9")
                                and os.path.exists(auto)) else None

    app = ViewerApp(args)
    try:
        app.run()
    finally:
        app.on_close()


if __name__ == "__main__":
    main()
