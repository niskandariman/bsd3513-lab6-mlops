"""Train from the terminal, record the runs in MLflow and save the best model for the API.

python -m mlops_lab.train_custom regression data/air_quality.csv --target "CO(GT)"
"""

import argparse
import sys
from pathlib import Path

import mlflow

from mlops_lab.data import load_table
from mlops_lab.modeling import ESTIMATORS, SPLITS, TASKS, save_model, train

TRACKING_URI = "sqlite:///mlflow.db"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("data", type=Path)
    parser.add_argument("--target", help="column to predict (not used for clustering)")
    parser.add_argument("--features", nargs="+", help="input columns (default: all usable)")
    parser.add_argument("--model", help="train only this model (default: compare all)")
    parser.add_argument("--split", choices=SPLITS, default="ordered")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--k", type=int, nargs="+", default=[2, 3, 4, 5], help="cluster counts")
    args = parser.parse_args(argv)
    if args.task != "clustering" and not args.target:
        parser.error("--target is required for regression and classification")
    return args


def candidates(args):
    if args.task == "clustering":
        return [{"k": k} for k in args.k]
    models = [args.model] if args.model else list(ESTIMATORS[args.task])
    return [{"model": m, "split": args.split, "test_size": args.test_size} for m in models]


def selection_score(bundle):
    """Higher is better. Supervised models are chosen on cross-validation, not the test set."""
    metrics = bundle["meta"]["metrics"]
    if "cv_mae" in metrics:
        return -metrics["cv_mae"]
    return metrics.get("cv_f1_macro", metrics.get("silhouette"))


def record(bundle, name):
    meta = bundle["meta"]
    with mlflow.start_run(run_name=name):
        mlflow.log_params({**meta["settings"], "dataset": meta["dataset"], "rows": meta["rows"]})
        mlflow.log_param("features", ", ".join(f["name"] for f in meta["features"]))
        mlflow.log_metrics(meta["metrics"])
        mlflow.log_metrics({f"baseline_{k}": v for k, v in meta["baseline"].items()})


def show(name, scores):
    print(f"{name:<20}" + "  ".join(f"{k}={v:.3f}" for k, v in scores.items()))


def main(argv=None):
    args = parse_args(argv)
    try:
        df = load_table(args.data)
        mlflow.set_tracking_uri(TRACKING_URI)
        mlflow.set_experiment(f"custom-{args.task}")
        runs = {}
        for settings in candidates(args):
            bundle = train(args.task, df, target=args.target, features=args.features, **settings)
            bundle["meta"]["dataset"] = args.data.name
            name = settings.get("model") or f"kmeans-k{settings['k']}"
            record(bundle, name)
            show(name, bundle["meta"]["metrics"])
            runs[name] = bundle
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"Error: {error}")
    best = max(runs, key=lambda name: selection_score(runs[name]))
    if runs[best]["meta"]["baseline"]:
        show("baseline", runs[best]["meta"]["baseline"])
    path = save_model(runs[best])
    print(f"Saved {best} to {path.parent.name}/{path.name}")


if __name__ == "__main__":
    main()
