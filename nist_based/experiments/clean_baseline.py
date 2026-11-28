from __future__ import annotations

import time

from data.preprocessing import prepare_data
from evaluation.regression_metrics import mae, rmse
from experiments.common import load_dataset_config, output_path, read_yaml, save_json
from experiments.model_factory import build_model
from experiments.attack_runner import load_configs, run_attack, splits_for_model


def main() -> None:
    dataset_cfg = load_dataset_config()
    models_cfg = read_yaml("configs/models.yaml")["models"]

    prepared = prepare_data(dataset_cfg["dataset"], random_seed=int(dataset_cfg["dataset"]["random_seed"]))
    splits = prepared.splits

    results = {}
    for model_name in ["mlp", "vqc"]:
        seed = int(dataset_cfg["dataset"]["random_seed"])
        splits = splits_for_model(prepared.splits, model_name, models_cfg, seed)
        model = build_model(model_name, models_cfg, seed=seed)

        t0 = time.perf_counter()
        model.fit(splits.X_train, splits.y_train)
        train_seconds = time.perf_counter() - t0

        pred_test = model.predict(splits.X_test)

        model_result = {
            "mae": mae(splits.y_test, pred_test),
            "rmse": rmse(splits.y_test, pred_test),
            "train_seconds": train_seconds,
        }

        if model_name == "vqc":
            model_result["circuit_evaluations"] = int(model.circuit_evaluations)
            model_result["objective_evaluations"] = int(model.objective_evaluations)

        results[model_name] = model_result

    out = output_path(dataset_cfg, "clean_baseline.json")
    save_json(out, results)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
