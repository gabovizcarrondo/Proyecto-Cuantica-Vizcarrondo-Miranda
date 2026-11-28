# Interfaz grafica - Simulacion del orbital 2s del atomo de Hidrogeno
# Ejecutar: python app.py
# Gabriel Vizcarrondo & Miranda

from __future__ import annotations

import math
import queue
import random
import threading
import time
import tkinter as tk
from collections.abc import Sequence
from pathlib import Path
from tkinter import filedialog, messagebox

import matplotlib

matplotlib.use("TkAgg")

import numpy as np
import ttkbootstrap as ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

this_dir = Path(__file__).parent


# Misma tabla que PROB_RADIUS en SimOrbital2s.py
# y que RadiusProbabilities() en src/HydrogenOrbital.qs.
PROB_RADIUS = [
    0.000, 0.050, 0.000, 0.065, 0.150, 0.200, 0.180, 0.144,
    0.104, 0.064, 0.030, 0.007, 0.003, 0.002, 0.001, 0.000,
]

RADIUS_VERIFY_SHOTS = 10000
ORBPOS_VERIFY_SHOTS = 36000
ORBPOS_BIN_WIDTH = 10
BATCH_SIZE = 500  # llamadas a Q# por lote

# Valores criticos de chi-cuadrado al 5% de significancia.
CHI2_CRIT_RADIUS = 21.026  # 12 grados de libertad (13 radios con p > 0)
CHI2_CRIT_ORBPOS = 49.802  # 35 grados de libertad (36 bines de 10 grados)
POINT_MIN = 100
POINT_MAX = 50000
POINT_DEFAULT = 5000

CLOUD_FACE = "black"
PLOT_FACE = "#2b3e50"
POINT_COLOR = "cyan"
EXPECTED_COLOR = "#f0ad4e"
OBTAINED_COLOR = "#5bc0de"

EMPTY_MESSAGE = "Aún no hay datos. Pulsa 'Generar simulación'."
VERIFY_OFF_MESSAGE = (
    "Las verificaciones están desactivadas.\n"
    "Activa 'Mostrar verificaciones' y vuelve a generar."
)


class OrbitalApp:
    def __init__(self) -> None:
        self.root = ttk.Window(
            title="Simulación Orbital 2s — Átomo de Hidrógeno",
            themename="superhero",
            size=(1200, 800),
            minsize=(960, 640),
            resizable=(True, True),
        )
        self._apply_styles()

        self.points_var = tk.StringVar(value=str(POINT_DEFAULT))
        self.jitter_var = tk.BooleanVar(value=True)
        self.verify_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Listo")

        self._queue: queue.Queue[dict] = queue.Queue()
        self._running = False
        self._last_report = 0.0
        self._canvases: list[FigureCanvasTkAgg] = []
        self.cloud_fig: Figure | None = None
        self.radius_fig: Figure | None = None
        self.orbpos_fig: Figure | None = None

        self._build_sidebar()
        self._build_content()
        self._show_placeholder(self.tab_cloud, EMPTY_MESSAGE)
        self._show_placeholder(self.tab_radius, EMPTY_MESSAGE)
        self._show_placeholder(self.tab_orbpos, EMPTY_MESSAGE)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.place_window_center()

    def _apply_styles(self) -> None:
        style = ttk.Style()
        style.configure("primary.TButton", font=("Segoe UI", 11, "bold"), padding=(8, 10))
        style.configure("secondary.TButton", font=("Segoe UI", 10), padding=(8, 8))
        style.configure("Treeview", font=("Segoe UI", 10), rowheight=24)
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))

    def _build_sidebar(self) -> None:
        sidebar = ttk.Frame(self.root, width=300)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        bottom = ttk.Frame(sidebar, padding=(16, 0, 16, 16))
        bottom.pack(side="bottom", fill="x")

        self.progress = ttk.Progressbar(
            bottom,
            mode="determinate",
            maximum=100,
            bootstyle="info-striped",
        )
        self.status_label = ttk.Label(
            bottom,
            textvariable=self.status_var,
            font=("Segoe UI", 10),
            bootstyle="light",
            wraplength=268,
            justify="left",
            anchor="w",
        )
        self.status_label.pack(side="bottom", fill="x")

        body = ttk.Frame(sidebar, padding=(16, 18, 16, 8))
        body.pack(side="top", fill="x")

        ttk.Label(
            body,
            text="⚛️ Orbital 2s",
            font=("Segoe UI", 18, "bold"),
            anchor="w",
            wraplength=260,
        ).pack(fill="x")
        ttk.Label(
            body,
            text="Vizcarrondo & Miranda · Computación Cuántica",
            font=("Segoe UI", 9),
            bootstyle="secondary",
            wraplength=268,
            justify="left",
        ).pack(fill="x", pady=(2, 12))

        ttk.Separator(body, orient="horizontal").pack(fill="x", pady=(0, 14))

        ttk.Label(body, text="Cantidad de puntos", font=("Segoe UI", 11)).pack(
            anchor="w"
        )
        validate = (self.root.register(self._validate_points), "%P")
        self.points_spin = ttk.Spinbox(
            body,
            from_=POINT_MIN,
            to=POINT_MAX,
            increment=100,
            textvariable=self.points_var,
            validate="key",
            validatecommand=validate,
            bootstyle="info",
            font=("Segoe UI", 12),
            width=8,
        )
        self.points_spin.pack(fill="x", pady=(4, 12))
        self.points_spin.bind("<FocusIn>", self._select_points)
        self.points_spin.bind("<Return>", lambda _event: self.start_simulation())

        self.jitter_check = ttk.Checkbutton(
            body,
            text="Aplicar jitter radial",
            variable=self.jitter_var,
            bootstyle="primary-round-toggle",
        )
        self.jitter_check.pack(anchor="w", pady=4, fill="x")

        self.verify_check = ttk.Checkbutton(
            body,
            text="Mostrar verificaciones",
            variable=self.verify_var,
            bootstyle="primary-round-toggle",
        )
        self.verify_check.pack(anchor="w", pady=(4, 16), fill="x")

        self.generate_btn = ttk.Button(
            body,
            text="🚀 Generar simulación",
            bootstyle="primary",
            command=self.start_simulation,
        )
        self.generate_btn.pack(fill="x", pady=(4, 8), ipady=4)

        self.save_btn = ttk.Button(
            body,
            text="💾 Guardar PNG",
            bootstyle="secondary",
            command=self.save_png,
            state="disabled",
        )
        self.save_btn.pack(fill="x")

        ttk.Separator(self.root, orient="vertical").pack(side="left", fill="y")

    def _build_content(self) -> None:
        content = ttk.Frame(self.root, padding=12)
        content.pack(side="left", fill="both", expand=True)

        self.notebook = ttk.Notebook(content)
        self.notebook.pack(fill="both", expand=True)
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        self.tab_cloud = ttk.Frame(self.notebook)
        self.tab_radius = ttk.Frame(self.notebook)
        self.tab_orbpos = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_cloud, text="Nube 2s")
        self.notebook.add(self.tab_radius, text="Verificación Radius")
        self.notebook.add(self.tab_orbpos, text="Verificación Orbpos")

    def _validate_points(self, proposed: str) -> bool:
        return proposed == "" or (proposed.isdigit() and len(proposed) <= 5)

    def _select_points(self, _event: tk.Event) -> None:
        self.points_spin.selection_range(0, "end")
        self.points_spin.icursor("end")

    def _read_point_count(self) -> int | None:
        raw = self.points_var.get().strip()
        if not raw.isdigit():
            value = None
        else:
            value = int(raw)
        if value is None or value < POINT_MIN or value > POINT_MAX:
            messagebox.showerror(
                "Cantidad no válida",
                "Ingresa un entero entre 100 y 50000.",
                parent=self.root,
            )
            return None
        return value

    def start_simulation(self) -> None:
        if self._running:
            return
        n_points = self._read_point_count()
        if n_points is None:
            return

        apply_jitter = bool(self.jitter_var.get())
        run_verification = bool(self.verify_var.get())
        self._set_busy(True)
        self.progress.configure(value=0)
        self.status_var.set("Preparando simulación...")
        self._last_report = 0.0

        worker = threading.Thread(
            target=self._run_simulation,
            args=(n_points, apply_jitter, run_verification),
            daemon=True,
            name="orbital-2s",
        )
        worker.start()
        self.root.after(100, self._poll_queue)

    def _set_busy(self, busy: bool) -> None:
        self._running = busy
        state = "disabled" if busy else "normal"
        self.generate_btn.configure(state=state)
        self.points_spin.configure(state=state)
        self.jitter_check.configure(state=state)
        self.verify_check.configure(state=state)
        if busy:
            self.save_btn.configure(state="disabled")
            if not self.progress.winfo_ismapped():
                self.progress.pack(side="top", fill="x", pady=(0, 8))
            self.root.configure(cursor="watch")
        else:
            if self.progress.winfo_ismapped():
                self.progress.pack_forget()
            self.root.configure(cursor="")
            self.save_btn.configure(
                state="normal" if self.cloud_fig is not None else "disabled"
            )

    def _publish(self, done_ops: int, total_ops: int, status: str, force: bool = False) -> None:
        now = time.perf_counter()
        if not force and (now - self._last_report) < 0.1:
            return
        self._last_report = now
        if not status.endswith("..."):
            status = f"{status}..."
        self._queue.put(
            {
                "kind": "progress",
                "value": 100.0 * done_ops / total_ops,
                "status": status,
            }
        )

    def _run_simulation(self, n_points: int, apply_jitter: bool, run_verification: bool) -> None:
        total_ops = n_points * 2
        if run_verification:
            total_ops += RADIUS_VERIFY_SHOTS + ORBPOS_VERIFY_SHOTS
        done_ops = 0

        try:
            self._queue.put(
                {
                    "kind": "progress",
                    "value": 0,
                    "status": "Inicializando Q#...",
                }
            )
            import qsharp
            from pathlib import Path

            qsharp.init(project_root=str(Path(__file__).parent))
            from qsharp.code import HydrogenOrbital  # pyright: ignore[reportMissingImports]

            started = time.perf_counter()
            radius_payload = None
            orbpos_payload = None

            if run_verification:
                radii: list[int] = []
                while len(radii) < RADIUS_VERIFY_SHOTS:
                    if not self._running:
                        return
                    size = min(BATCH_SIZE, RADIUS_VERIFY_SHOTS - len(radii))
                    radii.extend(int(v) for v in HydrogenOrbital.RadiusBatch(size))
                    done_ops += size
                    self._publish(
                        done_ops,
                        total_ops,
                        f"Verificando Radius {len(radii)}/{RADIUS_VERIFY_SHOTS}",
                        force=len(radii) == RADIUS_VERIFY_SHOTS,
                    )
                if min(radii) < 0 or max(radii) > 15:
                    raise RuntimeError("Radius devolvió un valor fuera de 0..15.")
                counts = np.bincount(radii, minlength=16)
                probs = np.asarray(PROB_RADIUS, dtype=float)
                possible = probs > 0
                expected_counts = RADIUS_VERIFY_SHOTS * probs[possible]
                chi2_radius = float(
                    (((counts[possible] - expected_counts) ** 2) / expected_counts).sum()
                )
                impossible = int(counts[~possible].sum())
                radius_payload = {
                    "obtained": [int(c) / RADIUS_VERIFY_SHOTS for c in counts],
                    "shots": RADIUS_VERIFY_SHOTS,
                    "chi2": chi2_radius,
                    "crit": CHI2_CRIT_RADIUS,
                    "ok": impossible == 0 and chi2_radius <= CHI2_CRIT_RADIUS,
                }

                angles: list[int] = []
                while len(angles) < ORBPOS_VERIFY_SHOTS:
                    if not self._running:
                        return
                    size = min(BATCH_SIZE, ORBPOS_VERIFY_SHOTS - len(angles))
                    angles.extend(int(v) for v in HydrogenOrbital.OrbposBatch(size))
                    done_ops += size
                    self._publish(
                        done_ops,
                        total_ops,
                        f"Verificando Orbpos {len(angles)}/{ORBPOS_VERIFY_SHOTS}",
                        force=len(angles) == ORBPOS_VERIFY_SHOTS,
                    )
                if min(angles) < 0 or max(angles) > 359:
                    raise RuntimeError("Orbpos devolvió un valor fuera de 0..359.")
                hist, _edges = np.histogram(angles, bins=np.arange(0, 361, ORBPOS_BIN_WIDTH))
                expected_bin = ORBPOS_VERIFY_SHOTS / (360 / ORBPOS_BIN_WIDTH)
                chi2_orbpos = float((((hist - expected_bin) ** 2) / expected_bin).sum())
                orbpos_payload = {
                    "counts": [int(value) for value in hist],
                    "expected": expected_bin,
                    "mean": float(np.mean(angles)),
                    "shots": ORBPOS_VERIFY_SHOTS,
                    "chi2": chi2_orbpos,
                    "crit": CHI2_CRIT_ORBPOS,
                    "ok": chi2_orbpos <= CHI2_CRIT_ORBPOS,
                }

            xs: list[float] = []
            ys: list[float] = []
            while len(xs) < n_points:
                if not self._running:
                    return
                size = min(BATCH_SIZE, n_points - len(xs))
                for radius, theta in HydrogenOrbital.Points(size):
                    radius = int(radius)
                    theta = int(theta)
                    if radius < 0 or radius > 15:
                        raise RuntimeError(f"Radius devolvió {radius}, fuera de 0..15.")
                    if theta < 0 or theta > 359:
                        raise RuntimeError(f"Orbpos devolvió {theta}, fuera de 0..359.")
                    plotted_radius = (
                        radius + random.uniform(-0.5, 0.5) if apply_jitter else float(radius)
                    )
                    radians = math.radians(theta)
                    xs.append(plotted_radius * math.cos(radians))
                    ys.append(plotted_radius * math.sin(radians))
                done_ops += 2 * size
                self._publish(
                    done_ops,
                    total_ops,
                    f"Generando {len(xs)}/{n_points}",
                    force=len(xs) == n_points,
                )

            self._queue.put(
                {
                    "kind": "done",
                    "xs": xs,
                    "ys": ys,
                    "n_points": n_points,
                    "elapsed": time.perf_counter() - started,
                    "radius": radius_payload,
                    "orbpos": orbpos_payload,
                }
            )
        except Exception as exc:
            if not self._running:
                return
            self._queue.put({"kind": "error", "message": str(exc)})

    def _poll_queue(self) -> None:
        if not self._running or not self.root.winfo_exists():
            return
        while True:
            try:
                message = self._queue.get_nowait()
            except queue.Empty:
                break
            self._handle_message(message)
        if self._running and self.root.winfo_exists():
            self.root.after(100, self._poll_queue)

    def _handle_message(self, message: dict) -> None:
        kind = message["kind"]
        if kind == "progress":
            self.progress.configure(value=message["value"])
            self.status_var.set(message["status"])
        elif kind == "done":
            self._handle_done(message)
        elif kind == "error":
            self._set_busy(False)
            self.status_var.set("Error al generar la simulación.")
            messagebox.showerror(
                "Error en la simulación",
                message["message"],
                parent=self.root,
            )

    def _handle_done(self, message: dict) -> None:
        try:
            self.progress.configure(value=100)
            self.status_var.set("Dibujando gráfico...")
            self.root.update_idletasks()
            self._render_results(message)
            self.status_var.set(f"Completado en {message['elapsed']:.1f}s")
        except Exception as exc:
            self.status_var.set("Error al dibujar los resultados.")
            messagebox.showerror("Error al dibujar", str(exc), parent=self.root)
        finally:
            self._set_busy(False)

    def _render_results(self, message: dict) -> None:
        self._render_cloud(message["xs"], message["ys"], message["n_points"])
        if message["radius"] is None or message["orbpos"] is None:
            self._close_figure("radius_fig")
            self._close_figure("orbpos_fig")
            self._show_placeholder(self.tab_radius, VERIFY_OFF_MESSAGE)
            self._show_placeholder(self.tab_orbpos, VERIFY_OFF_MESSAGE)
        else:
            self._render_radius(message["radius"])
            self._render_orbpos(message["orbpos"])
        self.notebook.select(self.tab_cloud)
        self.root.update_idletasks()
        self._on_tab_changed()

    def _render_cloud(self, xs: Sequence[float], ys: Sequence[float], n_points: int) -> None:
        self._close_figure("cloud_fig")
        self._clear_tab(self.tab_cloud)

        fig = Figure(figsize=(7, 7), dpi=100, facecolor=CLOUD_FACE, constrained_layout=True)
        ax = fig.add_subplot(111)
        ax.set_facecolor(CLOUD_FACE)
        ax.scatter(
            np.asarray(xs, dtype=float),
            np.asarray(ys, dtype=float),
            s=4,
            c=POINT_COLOR,
            alpha=0.35,
            edgecolors="none",
        )
        ax.set_aspect("equal")
        ax.set_xlim(-16, 16)
        ax.set_ylim(-16, 16)
        ax.set_title(
            f"Orbital 2s del átomo de Hidrógeno  ({n_points} puntos)",
            color="white",
            fontsize=14,
        )
        ax.set_xlabel("x (radios de Bohr)", color="white")
        ax.set_ylabel("y (radios de Bohr)", color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("white")
        fig.patch.set_facecolor(CLOUD_FACE)

        self.cloud_fig = fig
        self._mount_canvas(self.tab_cloud, fig, CLOUD_FACE)

    def _render_radius(self, payload: dict) -> None:
        self._close_figure("radius_fig")
        self._clear_tab(self.tab_radius)

        container = ttk.Frame(self.tab_radius, padding=(10, 10, 10, 6))
        container.pack(fill="both", expand=True)
        container.rowconfigure(1, weight=0)
        container.rowconfigure(2, weight=1)
        container.columnconfigure(0, weight=1)

        ttk.Label(
            container,
            text=(
                "Diferencia = obtenida − esperada.   "
                f"χ² = {payload['chi2']:.2f} (límite 5%: {payload['crit']:.2f}) → "
                f"{'CUMPLE' if payload['ok'] else 'NO CUMPLE'}"
            ),
            font=("Segoe UI", 9),
            bootstyle="secondary",
        ).grid(row=0, column=0, sticky="w", pady=(0, 6))

        table = ttk.Frame(container)
        table.grid(row=1, column=0, sticky="nsew")
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)

        columns = ("r", "expected", "obtained", "difference")
        tree = ttk.Treeview(table, columns=columns, show="headings", height=16)
        tree.heading("r", text="r")
        tree.heading("expected", text="Prob. esperada")
        tree.heading("obtained", text="Prob. obtenida")
        tree.heading("difference", text="Diferencia")
        tree.column("r", width=60, anchor="center", stretch=False)
        tree.column("expected", width=140, anchor="e", stretch=True)
        tree.column("obtained", width=150, anchor="e", stretch=True)
        tree.column("difference", width=130, anchor="e", stretch=True)

        obtained: list[float] = payload["obtained"]
        for radius, expected in enumerate(PROB_RADIUS):
            observed = obtained[radius]
            tree.insert(
                "",
                "end",
                values=(
                    radius,
                    f"{expected:.4f}",
                    f"{observed:.4f}",
                    f"{observed - expected:+.4f}",
                ),
            )

        scroll = ttk.Scrollbar(table, orient="vertical", command=tree.yview, bootstyle="round")
        tree.configure(yscrollcommand=scroll.set)
        tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")

        fig = Figure(figsize=(8, 3.6), dpi=100, facecolor=PLOT_FACE, constrained_layout=True)
        ax = fig.add_subplot(111)
        positions = np.arange(16)
        bar_width = 0.38
        ax.bar(
            positions - bar_width / 2,
            PROB_RADIUS,
            width=bar_width,
            label="Prob. esperada",
            color=EXPECTED_COLOR,
        )
        ax.bar(
            positions + bar_width / 2,
            obtained,
            width=bar_width,
            label="Prob. obtenida",
            color=OBTAINED_COLOR,
        )
        ax.set_xticks(positions)
        ax.set_xlim(-0.6, 15.6)
        peak = max(max(PROB_RADIUS), max(obtained))
        ax.set_ylim(0, peak * 1.28)
        ax.set_title(f"Verificación de Radius ({payload['shots']} shots)", fontsize=13)
        ax.set_xlabel("r")
        ax.set_ylabel("Probabilidad")
        ax.legend(loc="upper right")
        ax.grid(axis="y", color="white", alpha=0.12, linewidth=0.8)
        ax.set_axisbelow(True)
        self._style_axes(ax, fig, PLOT_FACE)
        self._polish_legend(ax)

        chart = ttk.Frame(container)
        chart.grid(row=2, column=0, sticky="nsew", pady=(8, 0))
        self.radius_fig = fig
        self._mount_canvas(chart, fig, PLOT_FACE)

    def _render_orbpos(self, payload: dict) -> None:
        self._close_figure("orbpos_fig")
        self._clear_tab(self.tab_orbpos)

        counts = np.asarray(payload["counts"], dtype=float)
        expected = float(payload["expected"])
        centers = np.arange(ORBPOS_BIN_WIDTH / 2, 360, ORBPOS_BIN_WIDTH)

        fig = Figure(figsize=(8, 5.2), dpi=100, facecolor=PLOT_FACE, constrained_layout=True)
        ax = fig.add_subplot(111)
        ax.bar(
            centers,
            counts,
            width=ORBPOS_BIN_WIDTH * 0.86,
            color=OBTAINED_COLOR,
            label="Frecuencia",
        )
        expected_label = (
            f"Esperado ({expected:.0f})"
            if float(expected).is_integer()
            else f"Esperado ({expected:.1f})"
        )
        ax.axhline(
            expected,
            color=EXPECTED_COLOR,
            linestyle="--",
            linewidth=1.8,
            label=expected_label,
        )
        ax.set_xlim(-5, 365)
        ax.set_xticks(np.arange(0, 361, 30))
        top = max(float(counts.max()) if len(counts) else 0.0, expected)
        ax.set_ylim(0, top * 1.28 if top else 1)
        ax.set_title(
            f"Verificación de Orbpos ({payload['shots']} shots)\n"
            f"Promedio {payload['mean']:.1f}° (esperado ~179.5°)   "
            f"χ² = {payload['chi2']:.1f} (límite {payload['crit']:.1f}) → "
            f"{'CUMPLE' if payload['ok'] else 'NO CUMPLE'}",
            fontsize=13,
        )
        ax.set_xlabel("Ángulo θ (grados, bines de 10°)")
        ax.set_ylabel("Frecuencia")
        ax.legend(loc="upper right")
        ax.grid(axis="y", color="white", alpha=0.12, linewidth=0.8)
        ax.set_axisbelow(True)
        self._style_axes(ax, fig, PLOT_FACE)
        self._polish_legend(ax)

        self.orbpos_fig = fig
        self._mount_canvas(self.tab_orbpos, fig, PLOT_FACE)

    def _style_axes(self, ax, fig: Figure, face: str) -> None:
        fig.patch.set_facecolor(face)
        ax.set_facecolor(face)
        ax.tick_params(colors="white", labelcolor="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_color("white")

    def _polish_legend(self, ax) -> None:
        legend = ax.get_legend()
        if legend is None:
            return
        frame = legend.get_frame()
        frame.set_facecolor("#1b2836")
        frame.set_edgecolor("#d0d0d0")
        frame.set_alpha(0.94)
        for text in legend.get_texts():
            text.set_color("white")

    def _mount_canvas(self, parent: ttk.Frame, fig: Figure, face: str) -> FigureCanvasTkAgg:
        canvas = FigureCanvasTkAgg(fig, master=parent)
        widget = canvas.get_tk_widget()
        # Tamaño pedido pequeño: el canvas crece con la pestaña y no empuja la ventana.
        widget.configure(width=100, height=100, background=face, highlightthickness=0, borderwidth=0)
        widget.pack(fill="both", expand=True)
        self._canvases.append(canvas)
        self._fit_canvas(canvas)
        return canvas

    def _fit_canvas(self, canvas: FigureCanvasTkAgg) -> None:
        widget = canvas.get_tk_widget()
        try:
            if not widget.winfo_exists():
                return
        except tk.TclError:
            return
        parent = widget.master
        parent.update_idletasks()
        width = parent.winfo_width()
        height = parent.winfo_height()
        if width < 20 or height < 20:
            canvas.draw_idle()
            return
        widget.configure(width=width, height=height)
        canvas.draw_idle()

    def _on_tab_changed(self, _event: tk.Event | None = None) -> None:
        try:
            selected = self.notebook.nametowidget(self.notebook.select())
        except tk.TclError:
            return
        alive: list[FigureCanvasTkAgg] = []
        for canvas in self._canvases:
            widget = canvas.get_tk_widget()
            try:
                if not widget.winfo_exists():
                    continue
            except tk.TclError:
                continue
            alive.append(canvas)
            current: tk.Misc | None = widget
            while current is not None:
                if current == selected:
                    self._fit_canvas(canvas)
                    break
                current = getattr(current, "master", None)
        self._canvases = alive

    def _clear_tab(self, frame: ttk.Frame) -> None:
        for child in frame.winfo_children():
            child.destroy()

    def _close_figure(self, attr: str) -> None:
        fig = getattr(self, attr)
        if fig is not None:
            fig.clear()
            setattr(self, attr, None)

    def _show_placeholder(self, frame: ttk.Frame, text: str) -> None:
        self._clear_tab(frame)
        holder = ttk.Frame(frame)
        holder.pack(fill="both", expand=True)
        ttk.Label(
            holder,
            text=text,
            font=("Segoe UI", 13),
            bootstyle="secondary",
            anchor="center",
            justify="center",
            wraplength=520,
        ).pack(expand=True, padx=24)

    def save_png(self) -> None:
        if self.cloud_fig is None:
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Guardar gráfico",
            defaultextension=".png",
            initialfile="orbital2s.png",
            initialdir=str(this_dir),
            filetypes=[("Imagen PNG", "*.png")],
        )
        if not path:
            return
        try:
            self.cloud_fig.savefig(path, dpi=120, facecolor=CLOUD_FACE)
        except Exception as exc:
            messagebox.showerror("No se pudo guardar", str(exc), parent=self.root)
            return
        self.status_var.set(f"PNG guardado ({Path(path).name})")

    def on_close(self) -> None:
        if self._running:
            leave = messagebox.askyesno(
                "Salir",
                "¿Seguro que quieres salir?",
                parent=self.root,
            )
            if not leave:
                return
            self._running = False
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    OrbitalApp().run()


if __name__ == "__main__":
    main()
