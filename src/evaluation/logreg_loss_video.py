from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import CLF_TARGET, CLF_TRAIN, OUTPUT_DIR, SEED
from src.models.logistic_regression import LogisticRegressionScratch
from src.preprocessing import build_classification_pipeline


FEATURE = "peringkat_halaman"
VIDEO_PATH = OUTPUT_DIR / "logreg_logloss_training.mp4"
FPS = 24


class RecordedLogisticRegression(LogisticRegressionScratch):
    """Capture the intercept and coefficient at each loss evaluation in fit."""

    def __init__(self):
        super().__init__(learning_rate=0.8, max_iter=8000, tol=1e-7, random_state=SEED)
        self.path = []

    def _loss(self, X, y, w, b, l1, l2):
        self.path.append((b, float(w[0])))
        return super()._loss(X, y, w, b, l1, l2)


def loss_surface(x, y, intercepts, weights):
    signed_x = (1 - 2 * y) * x
    signs = 1 - 2 * y
    intercept_grid, weight_grid = np.meshgrid(intercepts, weights)
    points = np.column_stack((intercept_grid.ravel(), weight_grid.ravel()))
    grid_loss = np.empty(len(points))
    for start in range(0, len(points), 96):
        region = slice(start, start + 96)
        b, w = points[region].T
        signed_logits = b[:, None] * signs + w[:, None] * signed_x
        grid_loss[region] = np.logaddexp(0, signed_logits).mean(axis=1)
    return grid_loss.reshape(intercept_grid.shape)


def render(path, history, x, y, destination):
    colors = {"bg": "#101924", "panel": "#192633", "text": "#eef4fa",
              "muted": "#b7c8d6", "accent": "#ffbe67", "grid": "#384957"}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelcolor": colors["text"], "axes.titlecolor": colors["text"],
                         "xtick.color": colors["muted"], "ytick.color": colors["muted"]}):
        fig, (plane, curve) = plt.subplots(
            1, 2, figsize=(12.8, 7.2), dpi=100, facecolor=colors["bg"],
            gridspec_kw={"width_ratios": [1.4, 1]},
        )
        fig.subplots_adjust(left=.085, right=.956, bottom=.16, top=.73, wspace=.32)
        fig.text(.085, .915, "Lintasan training Logistic Regression",
                 size=28, weight="bold", color=colors["text"])
        fig.text(.085, .862,
                 "Satu fitur: peringkat halaman terstandarisasi  |  Log-loss biner  |  Gradient descent",
                 size=12, color=colors["muted"])
        status = fig.text(.085, .795, "", size=12, color=colors["accent"], weight="bold")
        fig.text(.085, .056, "Data training klasifikasi IF3070",
                 size=10, color=colors["muted"])

        for ax in (plane, curve):
            ax.set_facecolor(colors["panel"])
            ax.grid(color=colors["grid"], linewidth=.55, alpha=.6)
            for spine in ax.spines.values():
                spine.set_color(colors["grid"])

        pad = np.maximum(np.ptp(path, axis=0) * .28, .25)
        b_axis = np.linspace(path[:, 0].min() - pad[0], path[:, 0].max() + pad[0], 100)
        w_axis = np.linspace(path[:, 1].min() - pad[1], path[:, 1].max() + pad[1], 100)
        z = loss_surface(x, y, b_axis, w_axis)
        spread = z.max() - z.min()
        levels = z.min() + np.geomspace(spread / 140, .8 * spread, 12)
        contours = plane.contour(b_axis, w_axis, z, levels=levels, cmap="viridis", linewidths=1.2)
        plane.clabel(contours, contours.levels[1::3], fmt="%.3f", fontsize=8,
                     colors=colors["muted"])
        plane.set_title("Kontur log-loss", loc="left", pad=12)
        plane.set(xlabel=r"$\theta_0$  (intercept)", ylabel=r"$\theta_1$  (koefisien)")
        trail, = plane.plot([], [], color=colors["accent"], linewidth=2.5, zorder=4)
        plane.scatter(*path[0], color=colors["text"], s=34, zorder=5)
        current, = plane.plot([], [], "o", color=colors["accent"], markersize=8, zorder=6)

        curve.set_title("Log-loss per iterasi", loc="left", pad=12)
        curve.set(xlabel="Iterasi", ylabel="Log-loss")
        curve.set_xlim(0, len(history) - 1)
        margin = np.ptp(history) * .07
        curve.set_ylim(history.min() - margin, history.max() + margin)
        progression, = curve.plot([], [], color=colors["accent"], linewidth=2.5)
        loss_dot, = curve.plot([], [], "o", color=colors["accent"], markersize=8)

        frames = np.concatenate((
            np.zeros(FPS, dtype=int),
            np.rint((len(history) - 1) * np.linspace(0, 1, FPS * 8) ** 2).astype(int),
            np.full(FPS * 3, len(history) - 1, dtype=int),
        ))
        writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1280, 720))
        try:
            if not writer.isOpened():
                raise RuntimeError("OpenCV gagal membuka encoder MP4.")
            for epoch in frames:
                b, w = path[epoch]
                stop = epoch + 1
                trail.set_data(path[:stop, 0], path[:stop, 1])
                current.set_data([b], [w])
                progression.set_data(np.arange(stop), history[:stop])
                loss_dot.set_data([epoch], [history[epoch]])
                status.set_text(
                    f"Iterasi {epoch:>3} / {len(history) - 1}    "
                    f"\u03b8\u2080 {b:+.4f}    \u03b8\u2081 {w:+.4f}    Log-loss {history[epoch]:.6f}"
                )
                fig.canvas.draw()
                rgba = np.asarray(fig.canvas.buffer_rgba())
                writer.write(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR))
        finally:
            writer.release()
            plt.close(fig)

    reader = cv2.VideoCapture(str(destination))
    try:
        for index in (0, len(frames) - 1):
            reader.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = reader.read()
            if not ok or frame.shape[:2] != (720, 1280):
                raise RuntimeError(f"Validasi MP4 gagal pada frame {index}.")
    finally:
        reader.release()
    return len(frames)


def main():
    train = pd.read_csv(CLF_TRAIN, usecols=[FEATURE, CLF_TARGET])
    x = build_classification_pipeline(select=False).fit_transform(train[[FEATURE]])
    y = train[CLF_TARGET].to_numpy()
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Visualisasi membutuhkan target biner 0 dan 1.")
    with threadpool_limits(limits=1, user_api="blas"):
        model = RecordedLogisticRegression().fit(x, y)
    path = np.asarray(model.path)
    history = model.history_["loss"]
    x = x[FEATURE].to_numpy()
    b, w = path.T
    recomputed = np.logaddexp(0, (1 - 2 * y) * (b[:, None] + w[:, None] * x)).mean(axis=1)
    if (not model.converged_ or len(history) != model.n_iter_ + 1
            or not np.allclose(history, recomputed, rtol=1e-12, atol=1e-12)):
        raise RuntimeError("Lintasan, log-loss, atau konvergensi gagal diverifikasi.")

    VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=VIDEO_PATH.parent) as temp_dir:
        temporary_video = Path(temp_dir) / VIDEO_PATH.name
        frames = render(path, history, x, y, temporary_video)
        temporary_video.replace(VIDEO_PATH)
    print(f"{VIDEO_PATH.name}: {frames} frames, {frames / FPS:g} s, "
          f"{model.n_iter_} iterasi, log-loss {history[0]:.6f} -> {history[-1]:.6f}")


if __name__ == "__main__":
    main()
