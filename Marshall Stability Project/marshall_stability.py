import argparse
import logging
import os
import platform
import random
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import joblib
import matplotlib
import numpy as np
import pandas as pd
import psutil
import scipy
import shap
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import Parallel, delayed
from matplotlib import pyplot as plt
from scipy import stats
from scipy.stats import norm
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


@dataclass(frozen=True)
class Config:
    data_path: str = "marshall_stability_dataset.csv"
    output_dir: str = "outputs"
    target: str = "Marshall_Stability_kN"
    discrete_columns: tuple = ("Bitumen_Grade",)
    seed: int = 42
    z_threshold: float = 3.0
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    hidden_layers: tuple = (64, 32, 16)
    prior_sigma: float = 1.0
    kl_weight: float = 0.1
    warmup_epochs: int = 30
    learning_rate: float = 3e-3
    min_learning_rate: float = 1e-5
    lr_patience: int = 10
    grad_clip: float = 5.0
    batch_size: int = 256
    epochs: int = 500
    patience: int = 40
    validation_passes: int = 4
    mc_samples: int = 200
    folds: int = 5
    confidence: float = 0.95
    shap_background: int = 50
    shap_samples: int = 300
    torch_threads: int = 4
    cv_jobs: int = max(1, min(5, (os.cpu_count() or 2) // 2))


class BayesianLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, prior_sigma: float):
        super().__init__()
        self.prior_sigma = prior_sigma
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features).normal_(0, 0.1))
        self.weight_rho = nn.Parameter(torch.full((out_features, in_features), -6.0))
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_rho = nn.Parameter(torch.full((out_features,), -6.0))

    def forward(self, x: torch.Tensor, sample: bool = True) -> torch.Tensor:
        if not sample:
            return F.linear(x, self.weight_mu, self.bias_mu)
        weight = self.weight_mu + F.softplus(self.weight_rho) * torch.randn_like(self.weight_mu)
        bias = self.bias_mu + F.softplus(self.bias_rho) * torch.randn_like(self.bias_mu)
        return F.linear(x, weight, bias)

    def kl_divergence(self) -> torch.Tensor:
        total = torch.zeros((), device=self.weight_mu.device)
        for mu, rho in ((self.weight_mu, self.weight_rho), (self.bias_mu, self.bias_rho)):
            sigma = F.softplus(rho)
            divergence = (
                torch.log(self.prior_sigma / sigma)
                + (sigma**2 + mu**2) / (2 * self.prior_sigma**2)
                - 0.5
            )
            total = total + divergence.sum()
        return total


class BayesianNeuralNetwork(nn.Module):
    def __init__(self, in_features: int, hidden_layers: tuple, prior_sigma: float):
        super().__init__()
        sizes = [in_features, *hidden_layers]
        self.hidden = nn.ModuleList(
            BayesianLinear(n_in, n_out, prior_sigma) for n_in, n_out in zip(sizes[:-1], sizes[1:])
        )
        self.output = BayesianLinear(sizes[-1], 2, prior_sigma)

    def forward(self, x: torch.Tensor, sample: bool = True):
        for layer in self.hidden:
            x = F.relu(layer(x, sample))
        out = self.output(x, sample)
        return out[:, 0], out[:, 1].clamp(-6.0, 6.0)

    def kl_divergence(self) -> torch.Tensor:
        return sum(layer.kl_divergence() for layer in [*self.hidden, self.output])


@dataclass
class Prediction:
    mean: np.ndarray
    aleatoric: np.ndarray
    epistemic: np.ndarray

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.aleatoric + self.epistemic).clip(min=1e-8)

    def rescaled(self, scale: float) -> "Prediction":
        return Prediction(self.mean, self.aleatoric * scale**2, self.epistemic * scale**2)


@dataclass
class FittedModel:
    model: BayesianNeuralNetwork
    scaler: MinMaxScaler
    y_mean: float
    y_std: float
    device: torch.device
    history: Optional[dict] = None
    std_scale: float = 1.0

    def to_tensor(self, X: np.ndarray) -> torch.Tensor:
        return torch.tensor(self.scaler.transform(X), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def predict(self, X: np.ndarray, mc_samples: int, calibrated: bool = True) -> Prediction:
        self.model.eval()
        tensor = self.to_tensor(X)
        means, variances = [], []
        for _ in range(mc_samples):
            mean, log_var = self.model(tensor)
            means.append(mean)
            variances.append(log_var.exp())
        means = torch.stack(means)
        variances = torch.stack(variances)
        scale = self.y_std
        raw = Prediction(
            mean=(means.mean(0) * scale + self.y_mean).cpu().numpy(),
            aleatoric=(variances.mean(0) * scale**2).cpu().numpy(),
            epistemic=(means.var(0) * scale**2).cpu().numpy(),
        )
        return raw.rescaled(self.std_scale) if calibrated else raw

    @torch.no_grad()
    def point_predict(self, scaled: np.ndarray) -> np.ndarray:
        self.model.eval()
        tensor = torch.tensor(scaled, dtype=torch.float32, device=self.device)
        mean, _ = self.model(tensor, sample=False)
        return (mean * self.y_std + self.y_mean).cpu().numpy()


@contextmanager
def timer(label: str):
    start = time.perf_counter()
    yield
    print(f"[Timer] {label}: {time.perf_counter() - start:.1f}s", flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clean_data(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df = df.dropna(subset=[cfg.target]).copy()
    df = df.fillna(df.median(numeric_only=True))
    columns = [c for c in df.columns if c not in cfg.discrete_columns]
    spread = df[columns].std(ddof=0).replace(0, 1)
    z_scores = (df[columns] - df[columns].mean()).abs() / spread
    return df[(z_scores < cfg.z_threshold).all(axis=1)].reset_index(drop=True)


def split_data(X: np.ndarray, y: np.ndarray, cfg: Config) -> dict:
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=cfg.test_ratio, random_state=cfg.seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=cfg.validation_ratio / (1 - cfg.test_ratio),
        random_state=cfg.seed,
    )
    return {
        "Train": (X_train, y_train),
        "Validation": (X_val, y_val),
        "Test": (X_test, y_test),
    }


def elbo_loss(model, x, y, n_train, kl_weight):
    mean, log_var = model(x)
    nll = 0.5 * (log_var + (y - mean) ** 2 / log_var.exp()).mean()
    return nll + kl_weight * model.kl_divergence() / n_train


@torch.no_grad()
def validation_loss(model, x, y, n_train, kl_weight, passes):
    total = sum(elbo_loss(model, x, y, n_train, kl_weight) for _ in range(passes))
    return (total / passes).item()


def train_model(X_train, y_train, X_val, y_val, cfg: Config, device, y_scale: float = 1.0):
    model = BayesianNeuralNetwork(X_train.shape[1], cfg.hidden_layers, cfg.prior_sigma).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=cfg.lr_patience, min_lr=cfg.min_learning_rate
    )
    n = len(X_train)
    best_loss, best_state, wait = float("inf"), None, 0
    history = {"train_mse": [], "val_mse": []}

    for epoch in range(cfg.epochs):
        beta = cfg.kl_weight * min(1.0, (epoch + 1) / max(1, cfg.warmup_epochs))
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            optimizer.zero_grad()
            loss = elbo_loss(model, X_train[idx], y_train[idx], n, beta)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = validation_loss(model, X_val, y_val, n, cfg.kl_weight, cfg.validation_passes)
            train_mean, _ = model(X_train, sample=False)
            val_mean, _ = model(X_val, sample=False)
            history["train_mse"].append(F.mse_loss(train_mean, y_train).item() * y_scale**2)
            history["val_mse"].append(F.mse_loss(val_mean, y_val).item() * y_scale**2)

        if epoch < cfg.warmup_epochs:
            continue

        scheduler.step(val_loss)
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def fit_std_scale(y_true: np.ndarray, pred: Prediction) -> float:
    ratio = (y_true - pred.mean) / pred.std
    return float(max(np.sqrt(np.mean(ratio**2)), 1e-3))


def fit_pipeline(X_train, y_train, X_val, y_val, cfg: Config, device) -> FittedModel:
    scaler = MinMaxScaler().fit(X_train)
    y_mean, y_std = float(y_train.mean()), float(y_train.std())

    def tensors(X, y):
        features = torch.tensor(scaler.transform(X), dtype=torch.float32, device=device)
        target = torch.tensor((y - y_mean) / y_std, dtype=torch.float32, device=device)
        return features, target

    model, history = train_model(
        *tensors(X_train, y_train), *tensors(X_val, y_val), cfg, device, y_scale=y_std
    )
    fitted = FittedModel(model, scaler, y_mean, y_std, device, history)
    raw_val = fitted.predict(X_val, cfg.mc_samples, calibrated=False)
    fitted.std_scale = fit_std_scale(y_val, raw_val)
    return fitted


def prediction_interval(pred: Prediction, confidence: float):
    z = norm.ppf(0.5 + confidence / 2)
    return pred.mean - z * pred.std, pred.mean + z * pred.std


def reliability_curve(y_true: np.ndarray, pred: Prediction):
    levels = np.linspace(0.05, 0.95, 19)
    observed = np.array(
        [np.mean(np.abs(y_true - pred.mean) <= norm.ppf(0.5 + level / 2) * pred.std) for level in levels]
    )
    return levels, observed


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MSE": mse,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
        "MAPE_%": mean_absolute_percentage_error(y_true, y_pred) * 100,
    }


def uncertainty_metrics(y_true: np.ndarray, pred: Prediction, cfg: Config) -> dict:
    lower, upper = prediction_interval(pred, cfg.confidence)
    levels, observed = reliability_curve(y_true, pred)
    return {
        "PICP_%": float(np.mean((y_true >= lower) & (y_true <= upper)) * 100),
        "MPIW": float(np.mean(upper - lower)),
        "NLL": float(-norm.logpdf(y_true, pred.mean, pred.std).mean()),
        "Calibration_Error": float(np.mean(np.abs(observed - levels))),
        "Mean_Aleatoric_Std": float(np.sqrt(pred.aleatoric).mean()),
        "Mean_Epistemic_Std": float(np.sqrt(pred.epistemic).mean()),
    }


def run_fold(fold, X, y, train_idx, test_idx, cfg: Config, device) -> dict:
    seed_everything(cfg.seed + fold)
    fit_idx, stop_idx = train_test_split(train_idx, test_size=0.15, random_state=cfg.seed)
    fitted = fit_pipeline(X[fit_idx], y[fit_idx], X[stop_idx], y[stop_idx], cfg, device)
    raw = fitted.predict(X[test_idx], cfg.mc_samples, calibrated=False)
    pred = raw.rescaled(fitted.std_scale)
    raw_lower, raw_upper = prediction_interval(raw, cfg.confidence)
    return {
        "Fold": str(fold),
        **regression_metrics(y[test_idx], pred.mean),
        **uncertainty_metrics(y[test_idx], pred, cfg),
        "PICP_Uncalibrated_%": float(np.mean((y[test_idx] >= raw_lower) & (y[test_idx] <= raw_upper)) * 100),
        "Std_Scale": fitted.std_scale,
    }


def run_fold_in_worker(fold, X, y, train_idx, test_idx, cfg: Config) -> dict:
    torch.set_num_threads(1)
    return run_fold(fold, X, y, train_idx, test_idx, cfg, torch.device("cpu"))


def cross_validate(X: np.ndarray, y: np.ndarray, cfg: Config, device) -> pd.DataFrame:
    splitter = KFold(cfg.folds, shuffle=True, random_state=cfg.seed)
    folds = list(enumerate(splitter.split(X), start=1))
    if cfg.cv_jobs > 1 and device.type == "cpu":
        rows = Parallel(n_jobs=cfg.cv_jobs)(
            delayed(run_fold_in_worker)(fold, X, y, tr, te, cfg) for fold, (tr, te) in folds
        )
    else:
        rows = [run_fold(fold, X, y, tr, te, cfg, device) for fold, (tr, te) in folds]
    table = pd.DataFrame(rows)
    metrics = table.drop(columns="Fold")
    summary = pd.DataFrame([{"Fold": "Mean", **metrics.mean()}, {"Fold": "Std", **metrics.std()}])
    return pd.concat([table, summary], ignore_index=True)


FONT = {
    "family": "Times New Roman",
    "color": "Black",
    "weight": "bold",
    "size": 16,
}


def set_figure_style() -> None:
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 16
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.grid"] = False
    plt.rcParams["mathtext.fontset"] = "stix"


def new_figure(size=(9, 6)):
    return plt.subplots(figsize=size)


def finish(fig, ax, title, xlabel, ylabel, path: Path, legend_loc="best") -> None:
    ax.set_title(title, fontdict=FONT)
    ax.set_xlabel(xlabel, fontdict=FONT)
    ax.set_ylabel(ylabel, fontdict=FONT)
    ax.grid(False)
    if legend_loc is not None and ax.get_legend_handles_labels()[0]:
        ax.legend(loc=legend_loc, fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def label_bars(ax, bars, values, offset) -> None:
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=14,
            fontweight="bold",
        )


def plot_actual_vs_predicted(y, pred: Prediction, path: Path) -> None:
    fig, ax = new_figure()
    low, high = min(y.min(), pred.mean.min()), max(y.max(), pred.mean.max())
    ax.scatter(y, pred.mean, s=60, color="#2E6F9E", edgecolor="black", alpha=0.85, label="Predicted Samples")
    ax.plot([low, high], [low, high], "k--", linewidth=3, label="Ideal Prediction Line")
    ax.text(0.04, 0.95, f"R² = {r2_score(y, pred.mean):.4f}", transform=ax.transAxes, fontdict=FONT, va="top")
    finish(fig, ax, "Actual vs Predicted Marshall Stability",
           "Actual Marshall Stability (kN)", "Predicted Marshall Stability (kN)", path, "lower right")


def plot_error_distribution(y, pred: Prediction, path: Path) -> None:
    fig, ax = new_figure()
    ax.hist(y - pred.mean, bins=30, color="#4F7CAC", edgecolor="black")
    ax.axvline(0, color="#C8553D", linestyle="--", linewidth=2.5, label="Zero Error")
    finish(fig, ax, "Residual Error Distribution", "Prediction Error (kN)", "Frequency", path, "upper right")


def plot_confidence_intervals(y, pred: Prediction, cfg: Config, path: Path) -> None:
    lower, upper = prediction_interval(pred, cfg.confidence)
    order = np.argsort(y)
    x = np.arange(len(y))
    fig, ax = new_figure((11, 6))
    ax.plot(x, y[order], color="#2A9D8F", linewidth=3, label="Actual")
    ax.plot(x, pred.mean[order], color="#1B365D", linewidth=2.5, label="Predicted Mean")
    ax.fill_between(x, lower[order], upper[order], color="#8FB8DE", alpha=0.35,
                    label=f"{round(cfg.confidence * 100)}% Confidence Interval")
    finish(fig, ax, "Uncertainty-Aware Prediction Interval",
           "Test Samples", "Marshall Stability (kN)", path, "upper left")


def plot_prediction_bands(y, pred: Prediction, cfg: Config, path: Path) -> None:
    order = np.argsort(pred.mean)
    x = np.arange(len(y))
    fig, ax = new_figure((11, 6))
    for confidence, alpha in ((cfg.confidence, 0.25), (0.68, 0.45)):
        lower, upper = prediction_interval(pred, confidence)
        ax.fill_between(x, lower[order], upper[order], alpha=alpha, color="#4A7FB5",
                        label=f"{round(confidence * 100)}% Prediction Band")
    ax.plot(x, pred.mean[order], color="#1B365D", linewidth=2.5, label="Predicted Mean")
    ax.scatter(x, y[order], color="#C8553D", s=14, zorder=3, label="Actual")
    finish(fig, ax, "Prediction Bands", "Test Samples",
           "Marshall Stability (kN)", path, "upper left")


def plot_uncertainty_distribution(pred: Prediction, path: Path) -> None:
    fig, ax = new_figure()
    ax.hist(pred.std, bins=30, color="#5B8DB8", edgecolor="black")
    ax.axvline(pred.std.mean(), color="#E09F3E", linestyle="--", linewidth=2.5,
               label=f"Mean = {pred.std.mean():.3f} kN")
    finish(fig, ax, "Prediction Uncertainty Distribution",
           "Predictive Standard Deviation (kN)", "Frequency", path, "upper right")


def plot_cv_r2(cv_table: pd.DataFrame, folds: int, path: Path) -> None:
    rows = cv_table[cv_table["Fold"].isin([str(i) for i in range(1, folds + 1)])]
    values = rows["R2"].to_numpy()
    low = max(np.floor((values.min() - 0.02) * 100) / 100, 0.0)
    span = max(values.max() - low, 1e-6)
    fig, ax = new_figure()
    bars = ax.bar(rows["Fold"], values, color="#3F7F93", edgecolor="black", linewidth=1.5)
    label_bars(ax, bars, values, offset=0.01 * span)
    ax.set_ylim(low, values.max() + 0.2 * span)
    finish(fig, ax, f"{folds}-Fold Cross Validation R²", "Fold", "R² Score", path, None)


def plot_correlation_heatmap(df: pd.DataFrame, path: Path) -> None:
    corr = df.corr(numeric_only=True)
    labels = list(corr.columns)
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr.values, cmap="cividis")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=13)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=13)
    vmin = corr.values.min()
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = corr.values[i, j]
            shade = (value - vmin) / (1 - vmin) if vmin < 1 else 1.0
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=13,
                    color="white" if shade < 0.5 else "black")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Correlation Coefficient", fontdict=FONT)
    ax.set_title("Correlation Heatmap", fontdict=FONT)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_reliability(y, raw: Prediction, calibrated: Prediction, path: Path) -> None:
    levels, raw_observed = reliability_curve(y, raw)
    _, cal_observed = reliability_curve(y, calibrated)
    fig, ax = new_figure((8, 7))
    ax.plot([0, 100], [0, 100], "k--", linewidth=2.5, label="Perfect Calibration")
    ax.plot(levels * 100, raw_observed * 100, "s--", color="#C8553D", linewidth=2.5, markersize=7,
            label="Before Calibration")
    ax.plot(levels * 100, cal_observed * 100, "o-", color="#1B365D", linewidth=3, markersize=8,
            label="After Calibration")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    finish(fig, ax, "Reliability Calibration Plot", "Nominal Coverage (%)",
           "Empirical Coverage (%)", path, "lower right")


def plot_residuals(y, pred: Prediction, path: Path) -> None:
    fig, ax = new_figure()
    ax.scatter(pred.mean, y - pred.mean, s=60, color="#4F7CAC", edgecolor="black", alpha=0.8,
               label="Prediction Residuals")
    ax.axhline(0, color="black", linestyle="--", linewidth=2.5, label="Zero Error Line")
    finish(fig, ax, "Residual Plot", "Predicted Marshall Stability (kN)", "Residuals (kN)", path, "upper right")


def plot_loss_curves(history: dict, path: Path) -> None:
    epochs = np.arange(1, len(history["train_mse"]) + 1)
    fig, ax = new_figure()
    ax.plot(epochs, history["train_mse"], color="#1B365D", linewidth=3, label="Training MSE")
    ax.plot(epochs, history["val_mse"], color="#C8553D", linewidth=3, linestyle="--", label="Validation MSE")
    ax.set_yscale("log")
    finish(fig, ax, "Training vs Validation MSE Loss", "Epoch", "MSE Loss (kN², log scale)", path, "upper right")


def plot_qq(y, pred: Prediction, path: Path) -> None:
    (theoretical, ordered), (slope, intercept, _) = stats.probplot(y - pred.mean, dist="norm")
    fig, ax = new_figure()
    ax.scatter(theoretical, ordered, s=60, color="#5B7DB1", edgecolor="black", label="Residual Quantiles")
    ax.plot(theoretical, slope * theoretical + intercept, color="black", linewidth=3,
            label="Normal Reference Line")
    finish(fig, ax, "Q-Q Plot of Prediction Residuals", "Theoretical Quantiles",
           "Ordered Residuals (kN)", path, "upper left")


def plot_error_metrics(y, pred: Prediction, path: Path) -> None:
    metrics = regression_metrics(y, pred.mean)
    names = ["MSE", "MAE", "RMSE"]
    values = [metrics[name] for name in names]
    fig, ax = new_figure()
    bars = ax.bar(names, values, color=["#A9C6E0", "#4A7FB5", "#1B365D"], edgecolor="black", linewidth=2)
    label_bars(ax, bars, values, offset=0.01 * max(values))
    ax.set_ylim(0, max(values) * 1.15)
    finish(fig, ax, "Error Metrics on Test Set", "Evaluation Metrics", "Metric Value", path, None)


def run_shap(fitted: FittedModel, X_train, X_test, feature_names, cfg: Config, figures: Path, tables: Path) -> None:
    scaled_train = fitted.scaler.transform(X_train)
    count = min(cfg.shap_samples, len(X_test))
    scaled_sample = fitted.scaler.transform(X_test)[:count]
    display_sample = X_test[:count]
    background = shap.kmeans(scaled_train, min(cfg.shap_background, len(scaled_train)))
    explainer = shap.KernelExplainer(fitted.point_predict, background)
    values = explainer.shap_values(scaled_sample, silent=True)

    jobs = (
        (None, "SHAP Summary Plot", "SHAP Value Impact on Model Output", "Figure_09_SHAP_Summary_Plot.png"),
        ("bar", "SHAP Feature Importance Bar Plot", "Mean Absolute SHAP Value", "Figure_10_SHAP_Bar_Plot.png"),
    )
    for plot_type, title, xlabel, filename in jobs:
        shap.summary_plot(values, display_sample, feature_names=feature_names, plot_type=plot_type,
                          plot_size=(10, 5), show=False)
        fig = plt.gcf()
        ax = fig.axes[0]
        ax.set_title(title, fontdict=FONT)
        ax.set_xlabel(xlabel, fontdict=FONT)
        ax.set_ylabel("Input Features", fontdict=FONT)
        fig.tight_layout()
        fig.savefig(figures / filename, dpi=300)
        plt.close(fig)

    importance = pd.DataFrame(
        {"Feature": feature_names, "Mean_Abs_SHAP": np.abs(values).mean(axis=0)}
    ).sort_values("Mean_Abs_SHAP", ascending=False)
    importance.to_csv(tables / "shap_importance.csv", index=False)


def system_configuration(cfg: Config, device, n_features: int, sizes: dict, n_raw: int, n_clean: int,
                         std_scale: float) -> pd.DataFrame:
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "Not used"
    architecture = "-".join(str(n) for n in (n_features, *cfg.hidden_layers, 2))
    rows = [
        ("Hardware", "Processor", platform.processor() or platform.machine()),
        ("Hardware", "CPU Cores", os.cpu_count()),
        ("Hardware", "RAM (GB)", round(psutil.virtual_memory().total / 1024**3, 1)),
        ("Hardware", "GPU", gpu),
        ("Hardware", "Compute Device", device.type.upper()),
        ("Software", "Operating System", platform.platform()),
        ("Software", "Python", platform.python_version()),
        ("Software", "PyTorch", torch.__version__),
        ("Software", "NumPy", np.__version__),
        ("Software", "Pandas", pd.__version__),
        ("Software", "SciPy", scipy.__version__),
        ("Software", "Scikit-learn", sklearn.__version__),
        ("Software", "SHAP", shap.__version__),
        ("Software", "Matplotlib", matplotlib.__version__),
        ("Data", "Raw Samples", n_raw),
        ("Data", "Samples After Cleaning", n_clean),
        ("Data", "Training Samples", sizes["Train"]),
        ("Data", "Validation Samples", sizes["Validation"]),
        ("Data", "Test Samples", sizes["Test"]),
        ("Data", "Outlier Rule", f"|Z| < {cfg.z_threshold}"),
        ("Data", "Scaling", "Min-Max"),
        ("Model", "Type", "Bayesian Neural Network (Bayes by Backprop)"),
        ("Model", "Architecture", architecture),
        ("Model", "Activation", "ReLU"),
        ("Model", "Output", "Predictive Mean and Log-Variance"),
        ("Model", "Prior", f"Normal(0, {cfg.prior_sigma}^2)"),
        ("Training", "Loss", "Gaussian NLL + KL Divergence"),
        ("Training", "KL Weight", cfg.kl_weight),
        ("Training", "KL Warm-up Epochs", cfg.warmup_epochs),
        ("Training", "Optimizer", "Adam"),
        ("Training", "Learning Rate", cfg.learning_rate),
        ("Training", "LR Scheduler", f"ReduceLROnPlateau (patience {cfg.lr_patience})"),
        ("Training", "Gradient Clipping", cfg.grad_clip),
        ("Training", "Batch Size", cfg.batch_size),
        ("Training", "Max Epochs", cfg.epochs),
        ("Training", "Early Stopping Patience", cfg.patience),
        ("Training", "Cross Validation Folds", cfg.folds),
        ("Training", "Parallel CV Jobs", cfg.cv_jobs),
        ("Training", "Random Seed", cfg.seed),
        ("Inference", "Monte Carlo Samples", cfg.mc_samples),
        ("Inference", "Confidence Level", cfg.confidence),
        ("Inference", "Calibration", "Std scaling (Gaussian NLL optimum) on validation set"),
        ("Inference", "Fitted Std Scale", round(std_scale, 4)),
        ("Inference", "SHAP Explainer", "KernelExplainer"),
        ("Inference", "SHAP Background Samples", cfg.shap_background),
        ("Inference", "SHAP Explained Samples", cfg.shap_samples),
    ]
    return pd.DataFrame(rows, columns=["Category", "Parameter", "Value"])


def save_artifacts(fitted: FittedModel, feature_names, output: Path) -> None:
    torch.save(fitted.model.state_dict(), output / "bnn_weights.pt")
    joblib.dump(
        {
            "scaler": fitted.scaler,
            "y_mean": fitted.y_mean,
            "y_std": fitted.y_std,
            "std_scale": fitted.std_scale,
            "feature_names": feature_names,
        },
        output / "bnn_preprocessing.joblib",
    )


def save_test_predictions(X_test, y_test, pred: Prediction, feature_names, cfg: Config, path: Path) -> None:
    lower, upper = prediction_interval(pred, cfg.confidence)
    table = pd.DataFrame(X_test, columns=feature_names)
    table["Actual"] = y_test
    table["Predicted"] = pred.mean
    table["Lower"] = lower
    table["Upper"] = upper
    table["Aleatoric_Std"] = np.sqrt(pred.aleatoric)
    table["Epistemic_Std"] = np.sqrt(pred.epistemic)
    table["Residual"] = y_test - pred.mean
    table.to_csv(path, index=False)


def main(cfg: Config = Config()) -> None:
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    torch.set_num_threads(cfg.torch_threads)
    set_figure_style()
    output = Path(cfg.output_dir)
    figures = output / "figures"
    tables = output / "tables"
    for folder in (output, figures, tables):
        folder.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(cfg.data_path)
    df = clean_data(raw, cfg)
    feature_names = [c for c in df.columns if c != cfg.target]
    X = df[feature_names].to_numpy(dtype=float)
    y = df[cfg.target].to_numpy(dtype=float)

    splits = split_data(X, y, cfg)
    X_train, y_train = splits["Train"]
    X_val, y_val = splits["Validation"]
    X_test, y_test = splits["Test"]

    with timer("Main model training"):
        fitted = fit_pipeline(X_train, y_train, X_val, y_val, cfg, device)
    print(f"Fitted uncertainty scale factor: {fitted.std_scale:.4f}")

    with timer("MC prediction on all splits"):
        raw_predictions = {
            name: fitted.predict(features, cfg.mc_samples, calibrated=False)
            for name, (features, _) in splits.items()
        }
        predictions = {name: pred.rescaled(fitted.std_scale) for name, pred in raw_predictions.items()}

    prediction_table = pd.DataFrame(
        [{"Split": name, **regression_metrics(splits[name][1], pred.mean)} for name, pred in predictions.items()]
    )
    uncertainty_table = pd.DataFrame(
        [{"Split": name, **uncertainty_metrics(splits[name][1], pred, cfg)} for name, pred in predictions.items()]
    )
    uncalibrated_table = pd.DataFrame(
        [{"Split": name, **uncertainty_metrics(splits[name][1], pred, cfg)} for name, pred in raw_predictions.items()]
    )

    with timer(f"{cfg.folds}-fold cross-validation"):
        cv_table = cross_validate(np.vstack([X_train, X_val]), np.concatenate([y_train, y_val]), cfg, device)
    config_table = system_configuration(
        cfg, device, X.shape[1], {name: len(v[1]) for name, v in splits.items()}, len(raw), len(df),
        fitted.std_scale,
    )

    test_pred = predictions["Test"]
    with timer("Figures"):
        plot_actual_vs_predicted(y_test, test_pred, figures / "Figure_01_Actual_vs_Predicted.png")
        plot_error_distribution(y_test, test_pred, figures / "Figure_02_Residual_Error_Distribution.png")
        plot_confidence_intervals(y_test, test_pred, cfg, figures / "Figure_03_Confidence_Interval.png")
        plot_prediction_bands(y_test, test_pred, cfg, figures / "Figure_04_Prediction_Bands.png")
        plot_uncertainty_distribution(test_pred, figures / "Figure_05_Uncertainty_Distribution.png")
        plot_cv_r2(cv_table, cfg.folds, figures / "Figure_06_CV_R2.png")
        plot_correlation_heatmap(df, figures / "Figure_07_Correlation_Heatmap.png")
        plot_reliability(y_test, raw_predictions["Test"], test_pred, figures / "Figure_08_Reliability_Calibration.png")
        plot_residuals(y_test, test_pred, figures / "Figure_11_Residual_Plot.png")
        plot_loss_curves(fitted.history, figures / "Figure_12_Training_Validation_MSE_Loss.png")
        plot_qq(y_test, test_pred, figures / "Figure_13_QQ_Plot_Residuals.png")
        plot_error_metrics(y_test, test_pred, figures / "Figure_14_Error_Metrics.png")
    with timer("SHAP analysis"):
        run_shap(fitted, X_train, X_test, feature_names, cfg, figures, tables)

    prediction_table.to_csv(tables / "prediction_metrics.csv", index=False)
    uncertainty_table.to_csv(tables / "uncertainty_metrics.csv", index=False)
    uncalibrated_table.to_csv(tables / "uncertainty_metrics_uncalibrated.csv", index=False)
    cv_table.to_csv(tables / "cross_validation_results.csv", index=False)
    config_table.to_csv(tables / "system_configuration.csv", index=False)
    save_test_predictions(X_test, y_test, test_pred, feature_names, cfg, tables / "test_predictions.csv")
    save_artifacts(fitted, feature_names, output)

    print("\nRegression metrics")
    print(prediction_table.round(4).to_string(index=False))
    print("\nUncertainty metrics (calibrated)")
    print(uncertainty_table.round(4).to_string(index=False))
    print("\nUncertainty metrics (uncalibrated)")
    print(uncalibrated_table.round(4).to_string(index=False))
    print("\nCross-validation")
    print(cv_table.round(4).to_string(index=False))


def parse_args() -> Config:
    defaults = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=defaults.data_path)
    parser.add_argument("--output", default=defaults.output_dir)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--kl-weight", type=float, default=defaults.kl_weight)
    args = parser.parse_args()
    return replace(
        defaults,
        data_path=args.data,
        output_dir=args.output,
        seed=args.seed,
        epochs=args.epochs,
        kl_weight=args.kl_weight,
    )


if __name__ == "__main__":
    config = parse_args()
    with timer("Total run time"):
        main(config)