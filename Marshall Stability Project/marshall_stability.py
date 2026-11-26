import copy
import os
import platform
import random
import warnings
warnings.filterwarnings("ignore")
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import psutil
import scipy
import shap
import sklearn
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if torch.cuda.is_available():
  print("GPU:", torch.cuda.get_device_name(0))

import torch.nn as nn
import torch.nn.functional as F
from matplotlib import pyplot as plt
from scipy.stats import norm
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset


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
    kl_weight: float = 1.0
    learning_rate: float = 1e-3
    batch_size: int = 32
    epochs: int = 800
    patience: int = 100
    mc_samples: int = 100
    folds: int = 5
    confidence: float = 0.95
    shap_background: int = 25
    shap_samples: int = 100


class BayesianLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, prior_sigma: float):
        super().__init__()
        self.prior_sigma = prior_sigma
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features).normal_(0, 0.1))
        self.weight_rho = nn.Parameter(torch.full((out_features, in_features), -5.0))
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_rho = nn.Parameter(torch.full((out_features,), -5.0))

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


@dataclass
class FittedModel:
    model: BayesianNeuralNetwork
    scaler: MinMaxScaler
    y_mean: float
    y_std: float
    device: torch.device

    def to_tensor(self, X: np.ndarray) -> torch.Tensor:
        return torch.tensor(self.scaler.transform(X), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def predict(self, X: np.ndarray, mc_samples: int) -> Prediction:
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
        return Prediction(
            mean=(means.mean(0) * scale + self.y_mean).cpu().numpy(),
            aleatoric=(variances.mean(0) * scale**2).cpu().numpy(),
            epistemic=(means.var(0) * scale**2).cpu().numpy(),
        )

    @torch.no_grad()
    def point_predict(self, scaled: np.ndarray) -> np.ndarray:
        self.model.eval()
        tensor = torch.tensor(scaled, dtype=torch.float32, device=self.device)
        mean, _ = self.model(tensor, sample=False)
        return (mean * self.y_std + self.y_mean).cpu().numpy()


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


def train_model(X_train, y_train, X_val, y_val, cfg: Config, device) -> BayesianNeuralNetwork:
    model = BayesianNeuralNetwork(X_train.shape[1], cfg.hidden_layers, cfg.prior_sigma).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=cfg.batch_size, shuffle=True)
    best_loss, best_state, wait = float("inf"), None, 0

    for _ in range(cfg.epochs):
        model.train()
        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = elbo_loss(model, x_batch, y_batch, len(X_train), cfg.kl_weight)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = elbo_loss(model, X_val, y_val, len(X_train), cfg.kl_weight).item()

        if val_loss < best_loss:
            best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break

    model.load_state_dict(best_state)
    return model


def fit_pipeline(X_train, y_train, X_val, y_val, cfg: Config, device) -> FittedModel:
    scaler = MinMaxScaler().fit(X_train)
    y_mean, y_std = float(y_train.mean()), float(y_train.std())

    def tensors(X, y):
        features = torch.tensor(scaler.transform(X), dtype=torch.float32, device=device)
        target = torch.tensor((y - y_mean) / y_std, dtype=torch.float32, device=device)
        return features, target

    model = train_model(*tensors(X_train, y_train), *tensors(X_val, y_val), cfg, device)
    return FittedModel(model, scaler, y_mean, y_std, device)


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
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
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


def cross_validate(X: np.ndarray, y: np.ndarray, cfg: Config, device) -> pd.DataFrame:
    rows = []
    splitter = KFold(cfg.folds, shuffle=True, random_state=cfg.seed)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X), start=1):
        fit_idx, stop_idx = train_test_split(train_idx, test_size=0.1, random_state=cfg.seed)
        fitted = fit_pipeline(X[fit_idx], y[fit_idx], X[stop_idx], y[stop_idx], cfg, device)
        pred = fitted.predict(X[test_idx], cfg.mc_samples)
        rows.append(
            {
                "Fold": str(fold),
                **regression_metrics(y[test_idx], pred.mean),
                **uncertainty_metrics(y[test_idx], pred, cfg),
            }
        )
    table = pd.DataFrame(rows)
    metrics = table.drop(columns="Fold")
    summary = pd.DataFrame([{"Fold": "Mean", **metrics.mean()}, {"Fold": "Std", **metrics.std()}])
    return pd.concat([table, summary], ignore_index=True)


def save_figure(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_actual_vs_predicted(y: np.ndarray, pred: Prediction, path: Path) -> None:
    fig, ax = plt.subplots()
    ax.plot(y, "o-", markersize=4, label="Actual")
    ax.plot(pred.mean, "s--", markersize=4, label="Predicted")
    ax.set_xlabel("Test Sample Index")
    ax.set_ylabel("Marshall Stability (kN)")
    ax.legend()
    save_figure(fig, path)


def plot_scatter(y: np.ndarray, pred: Prediction, path: Path) -> None:
    fig, ax = plt.subplots()
    limits = [min(y.min(), pred.mean.min()), max(y.max(), pred.mean.max())]
    ax.scatter(y, pred.mean, alpha=0.75)
    ax.plot(limits, limits, "r--", label="Ideal Fit")
    ax.set_xlabel("Actual Marshall Stability (kN)")
    ax.set_ylabel("Predicted Marshall Stability (kN)")
    ax.legend()
    save_figure(fig, path)


def plot_error_distribution(y: np.ndarray, pred: Prediction, path: Path) -> None:
    fig, ax = plt.subplots()
    ax.hist(y - pred.mean, bins=25, edgecolor="black", alpha=0.8)
    ax.axvline(0, color="red", linestyle="--")
    ax.set_xlabel("Prediction Error (kN)")
    ax.set_ylabel("Frequency")
    save_figure(fig, path)


def plot_confidence_intervals(y: np.ndarray, pred: Prediction, cfg: Config, path: Path) -> None:
    z = norm.ppf(0.5 + cfg.confidence / 2)
    order = np.argsort(y)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(
        np.arange(len(y)),
        pred.mean[order],
        yerr=z * pred.std[order],
        fmt="o",
        markersize=4,
        capsize=2,
        label=f"Predicted ± {int(cfg.confidence * 100)}% CI",
    )
    ax.plot(y[order], "r.", label="Actual")
    ax.set_xlabel("Test Samples (sorted by actual value)")
    ax.set_ylabel("Marshall Stability (kN)")
    ax.legend()
    save_figure(fig, path)


def plot_prediction_bands(y: np.ndarray, pred: Prediction, cfg: Config, path: Path) -> None:
    order = np.argsort(pred.mean)
    x = np.arange(len(y))
    fig, ax = plt.subplots(figsize=(9, 5))
    for confidence, alpha in ((cfg.confidence, 0.2), (0.68, 0.4)):
        lower, upper = prediction_interval(pred, confidence)
        ax.fill_between(
            x, lower[order], upper[order], alpha=alpha, color="tab:blue", label=f"{int(confidence * 100)}% Band"
        )
    ax.plot(x, pred.mean[order], color="tab:blue", label="Predicted Mean")
    ax.scatter(x, y[order], color="red", s=14, label="Actual", zorder=3)
    ax.set_xlabel("Test Samples (sorted by prediction)")
    ax.set_ylabel("Marshall Stability (kN)")
    ax.legend()
    save_figure(fig, path)


def plot_reliability(y: np.ndarray, pred: Prediction, path: Path) -> None:
    levels, observed = reliability_curve(y, pred)
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.plot(levels, observed, "o-", label="BNN")
    ax.set_xlabel("Expected Coverage")
    ax.set_ylabel("Observed Coverage")
    ax.legend()
    save_figure(fig, path)


def run_shap(fitted: FittedModel, X_train, X_test, feature_names, cfg: Config, output: Path) -> None:
    scaled_train = fitted.scaler.transform(X_train)
    sample = fitted.scaler.transform(X_test)[: cfg.shap_samples]
    background = shap.kmeans(scaled_train, min(cfg.shap_background, len(scaled_train)))
    explainer = shap.KernelExplainer(fitted.point_predict, background)
    values = explainer.shap_values(sample, silent=True)

    shap.summary_plot(values, sample, feature_names=feature_names, show=False)
    save_figure(plt.gcf(), output / "shap_summary_plot.png")

    shap.summary_plot(values, sample, feature_names=feature_names, plot_type="bar", show=False)
    save_figure(plt.gcf(), output / "shap_feature_importance.png")


def system_configuration(cfg: Config, device, n_features: int, sizes: dict, n_raw: int, n_clean: int) -> pd.DataFrame:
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
        ("Training", "Optimizer", "Adam"),
        ("Training", "Learning Rate", cfg.learning_rate),
        ("Training", "Batch Size", cfg.batch_size),
        ("Training", "Max Epochs", cfg.epochs),
        ("Training", "Early Stopping Patience", cfg.patience),
        ("Training", "Cross Validation Folds", cfg.folds),
        ("Training", "Random Seed", cfg.seed),
        ("Inference", "Monte Carlo Samples", cfg.mc_samples),
        ("Inference", "Confidence Level", cfg.confidence),
        ("Inference", "SHAP Explainer", "KernelExplainer"),
        ("Inference", "SHAP Background Samples", cfg.shap_background),
        ("Inference", "SHAP Explained Samples", cfg.shap_samples),
    ]
    return pd.DataFrame(rows, columns=["Category", "Parameter", "Value"])


def main(cfg: Config = Config()) -> None:
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plt.rcParams.update({"figure.figsize": (7, 5), "font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(cfg.data_path)
    df = clean_data(raw, cfg)
    feature_names = [c for c in df.columns if c != cfg.target]
    X = df[feature_names].to_numpy(dtype=float)
    y = df[cfg.target].to_numpy(dtype=float)

    splits = split_data(X, y, cfg)
    X_train, y_train = splits["Train"]
    X_val, y_val = splits["Validation"]
    X_test, y_test = splits["Test"]

    fitted = fit_pipeline(X_train, y_train, X_val, y_val, cfg, device)
    predictions = {name: fitted.predict(features, cfg.mc_samples) for name, (features, _) in splits.items()}

    prediction_table = pd.DataFrame(
        [{"Split": name, **regression_metrics(splits[name][1], pred.mean)} for name, pred in predictions.items()]
    )
    uncertainty_table = pd.DataFrame(
        [{"Split": name, **uncertainty_metrics(splits[name][1], pred, cfg)} for name, pred in predictions.items()]
    )
    cv_table = cross_validate(np.vstack([X_train, X_val]), np.concatenate([y_train, y_val]), cfg, device)
    config_table = system_configuration(
        cfg, device, X.shape[1], {name: len(v[1]) for name, v in splits.items()}, len(raw), len(df)
    )

    test_pred = predictions["Test"]
    plot_actual_vs_predicted(y_test, test_pred, output / "actual_vs_predicted.png")
    plot_scatter(y_test, test_pred, output / "scatter_plot.png")
    plot_error_distribution(y_test, test_pred, output / "error_distribution.png")
    plot_confidence_intervals(y_test, test_pred, cfg, output / "confidence_intervals.png")
    plot_prediction_bands(y_test, test_pred, cfg, output / "prediction_bands.png")
    plot_reliability(y_test, test_pred, output / "reliability_plot.png")
    run_shap(fitted, X_train, X_test, feature_names, cfg, output)

    prediction_table.to_csv(output / "prediction_metrics.csv", index=False)
    uncertainty_table.to_csv(output / "uncertainty_metrics.csv", index=False)
    cv_table.to_csv(output / "cross_validation_results.csv", index=False)
    config_table.to_csv(output / "system_configuration.csv", index=False)

    print(prediction_table.round(4).to_string(index=False))
    print(uncertainty_table.round(4).to_string(index=False))
    print(cv_table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()