"""Measure and plot how many expert filters contain each MLP neuron."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanochat.soe_release import unpack_expert_masks
from nanochat.wide_model import HIDDEN, LAYERS, WIDTH


REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
DEFAULT_RELEASES = WORKSPACE / "wide-model-releases"
DEFAULT_OUTPUT = WORKSPACE / "wide-cloud-results/expert-membership"
MODELS = {
    "learned15": "Learned 15%",
    "learned25": "Learned 25%",
    "learned35": "Learned 35%",
    "static25": "Static 25%",
}
COLORS = {
    "learned15": "#0072B2",
    "learned25": "#D55E00",
    "learned35": "#009E73",
    "static25": "#CC79A7",
}
MARKERS = {
    "learned15": "o",
    "learned25": "s",
    "learned35": "^",
    "static25": "D",
}
LINESTYLES = {
    "learned15": "-",
    "learned25": "--",
    "learned35": "-.",
    "static25": ":",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--releases", type=Path, default=DEFAULT_RELEASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def read_memberships(package: Path) -> np.ndarray:
    config = json.loads((package / "config.json").read_text(encoding="utf-8"))
    if config.get("release_format") != "bellflower-soe-v1" or not config["soe"]["enabled"]:
        raise ValueError(f"{package.name} is not an expert release")
    layers = []
    with safe_open(package / "model.safetensors", framework="pt", device="cpu") as tensors:
        for layer in range(LAYERS):
            packed = tensors.get_tensor(f"blocks.{layer}.expert_mask_bits")
            masks = unpack_expert_masks(packed, HIDDEN)
            layers.append(masks.sum(0).numpy().astype(np.int16, copy=False))
    return np.stack(layers)


def atomic_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def analyze(releases: Path) -> tuple[dict, list[dict], list[dict], dict[str, np.ndarray]]:
    neuron_weights = 2 * WIDTH
    neurons_per_model = LAYERS * HIDDEN
    weights_per_model = neurons_per_model * neuron_weights
    distributions = {}
    summary = {}
    distribution_rows = []
    layer_rows = []

    for key, label in MODELS.items():
        memberships = read_memberships(releases / key)
        flat = memberships.reshape(-1)
        counts = np.bincount(flat, minlength=int(flat.max()) + 1)
        distributions[key] = counts
        density = float(flat.mean() / 16)
        independent_variance = 16 * density * (1 - density)
        summary[key] = {
            "label": label,
            "neurons": int(flat.size),
            "mlp_weights": int(flat.size * neuron_weights),
            "min_experts_per_neuron": int(flat.min()),
            "mean_experts_per_neuron": float(flat.mean()),
            "max_experts_per_neuron": int(flat.max()),
            "population_std_experts_per_neuron": float(flat.std(ddof=0)),
            "independent_mask_expected_std": float(np.sqrt(independent_variance)),
            "variance_ratio_vs_independent_masks": float(flat.var(ddof=0) / independent_variance),
            "zero_membership_neurons": int((flat == 0).sum()),
            "zero_membership_fraction": float((flat == 0).mean()),
        }
        for membership, count in enumerate(counts):
            distribution_rows.append(
                {
                    "model": key,
                    "model_label": label,
                    "experts_per_neuron": membership,
                    "neurons": int(count),
                    "neuron_fraction": float(count / neurons_per_model),
                    "mlp_weights": int(count * neuron_weights),
                    "weight_fraction": float(count / neurons_per_model),
                }
            )
        for layer, values in enumerate(memberships, start=1):
            layer_density = float(values.mean() / 16)
            layer_independent_variance = 16 * layer_density * (1 - layer_density)
            layer_rows.append(
                {
                    "model": key,
                    "model_label": label,
                    "layer": layer,
                    "neurons": int(values.size),
                    "min_experts_per_neuron": int(values.min()),
                    "mean_experts_per_neuron": float(values.mean()),
                    "max_experts_per_neuron": int(values.max()),
                    "population_std_experts_per_neuron": float(values.std(ddof=0)),
                    "variance_ratio_vs_independent_masks": float(values.var(ddof=0) / layer_independent_variance),
                    "zero_membership_neurons": int((values == 0).sum()),
                    "zero_membership_fraction": float((values == 0).mean()),
                }
            )

    report = {
        "scope": "All MLP intermediate neurons in all 12 layers; attention, embeddings, normalization, and router weights excluded.",
        "unit": "An intermediate neuron and its 512 up-projection plus 512 down-projection coefficients share one expert-membership count.",
        "layers": LAYERS,
        "intermediate_neurons_per_layer": HIDDEN,
        "neurons_per_model": neurons_per_model,
        "mlp_coefficients_per_neuron": neuron_weights,
        "expert_addressable_mlp_weights_per_model": weights_per_model,
        "standard_deviation": "Population standard deviation over all intermediate neurons, ddof=0.",
        "models": summary,
    }
    return report, distribution_rows, layer_rows, distributions


def make_figure(
    output: Path,
    distributions: dict[str, np.ndarray],
    layer_rows: list[dict],
) -> None:
    max_membership = max(len(counts) - 1 for counts in distributions.values())
    layers_by_model = {
        key: [row for row in layer_rows if row["model"] == key]
        for key in MODELS
    }
    style = {
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
    with mpl.rc_context(style):
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.2), layout="constrained")
        for key, label in MODELS.items():
            counts = distributions[key]
            x = np.arange(max_membership + 1)
            padded = np.pad(counts, (0, max_membership + 1 - len(counts)))
            axes[0].plot(
                x,
                100 * padded / padded.sum(),
                color=COLORS[key],
                marker=MARKERS[key],
                linestyle=LINESTYLES[key],
                linewidth=1.6,
                markersize=4.5,
                label=label,
            )
            layer_values = layers_by_model[key]
            axes[1].plot(
                [row["layer"] for row in layer_values],
                [row["variance_ratio_vs_independent_masks"] for row in layer_values],
                color=COLORS[key],
                marker=MARKERS[key],
                linestyle=LINESTYLES[key],
                linewidth=1.6,
                markersize=4.5,
                label=label,
            )

        axes[0].set(
            title="A  Expert-filter membership distribution",
            xlabel="Experts containing a neuron",
            ylabel="MLP neurons and weights (%)",
            xticks=np.arange(max_membership + 1),
            xlim=(-0.25, max_membership + 0.25),
            ylim=(0, None),
        )
        axes[0].legend(ncols=2, frameon=False)
        axes[1].set(
            title="B  Dispersion relative to independent mask assignment",
            xlabel="Transformer layer",
            ylabel="Observed / expected variance",
            xticks=np.arange(1, LAYERS + 1),
            xlim=(0.75, LAYERS + 0.25),
        )
        reference = axes[1].axhline(
            1,
            color="#555555",
            linewidth=1,
            linestyle="--",
            label="Independent-mask expectation",
        )
        axes[1].legend(handles=[reference], frameon=False, loc="upper right")
        for axis in axes:
            axis.grid(axis="y", color="#D9D9D9", linewidth=0.7)
            axis.set_axisbelow(True)
        fig.suptitle(
            "Superposition of Experts: shared MLP weight membership",
            fontsize=11,
            fontweight="bold",
        )
        fig.savefig(output / "expert-membership-distribution.png", dpi=300, facecolor="white")
        fig.savefig(output / "expert-membership-distribution.pdf", facecolor="white")
        plt.close(fig)


def report_markdown(report: dict) -> str:
    rows = []
    for key in MODELS:
        stats = report["models"][key]
        rows.append(
            f"| {stats['label']} | {stats['min_experts_per_neuron']} | "
            f"{stats['mean_experts_per_neuron']:.6f} | {stats['max_experts_per_neuron']} | "
            f"{stats['population_std_experts_per_neuron']:.6f} | "
            f"{stats['variance_ratio_vs_independent_masks']:.3f} | "
            f"{stats['zero_membership_neurons']:,} ({100 * stats['zero_membership_fraction']:.3f}%) |"
        )
    return (
        "# Expert membership distribution\n\n"
        "The analysis includes every intermediate neuron in all twelve layers. Each neuron represents "
        "512 up-projection and 512 down-projection coefficients, so the distribution over the "
        "100,663,296 expert-addressable MLP weights is identical.\n\n"
        "| Model | Min | Mean | Max | Population SD | Variance / independent | In no expert |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        + "\n".join(rows)
        + "\n\n![Expert membership distribution](expert-membership-distribution.png)\n\n"
        "The variance ratio compares each observed membership distribution with a Binomial(16, density) "
        "independent-mask reference. Values above one indicate a wider distribution with heavier low- and "
        "high-membership tails.\n\n"
        "Underlying values are in `expert-membership-distribution.csv` and "
        "`expert-membership-by-layer.csv`. Standard deviation uses the complete neuron population, "
        "not a sample estimate. No neurons, layers, or models were filtered.\n"
    )


def main() -> None:
    args = parse_args()
    releases = args.releases.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report, distribution_rows, layer_rows, distributions = analyze(releases)
    atomic_text(output / "expert-membership-summary.json", json.dumps(report, indent=2) + "\n")
    write_csv(
        output / "expert-membership-distribution.csv",
        ["model", "model_label", "experts_per_neuron", "neurons", "neuron_fraction", "mlp_weights", "weight_fraction"],
        distribution_rows,
    )
    write_csv(
        output / "expert-membership-by-layer.csv",
        [
            "model",
            "model_label",
            "layer",
            "neurons",
            "min_experts_per_neuron",
            "mean_experts_per_neuron",
            "max_experts_per_neuron",
            "population_std_experts_per_neuron",
            "variance_ratio_vs_independent_masks",
            "zero_membership_neurons",
            "zero_membership_fraction",
        ],
        layer_rows,
    )
    make_figure(output, distributions, layer_rows)
    atomic_text(output / "README.md", report_markdown(report))
    atomic_text(
        output / "figure-alt-text.txt",
        "Two-panel figure comparing four Superposition of Experts models. Panel A plots the percentage of MLP neurons "
        "against the number of expert filters containing each neuron. Higher-density models shift right. The learned "
        "and static 25 percent curves are similar but not identical. Panel B plots observed membership-count variance "
        "divided by the variance expected from independent expert masks. A horizontal reference at one marks the "
        "independent-mask expectation; the learned models are generally above it.\n",
    )
    print(json.dumps({"status": "complete", "output": str(output), "models": report["models"]}))


if __name__ == "__main__":
    main()
