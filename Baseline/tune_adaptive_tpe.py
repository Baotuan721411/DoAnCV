"""Tune whole-image Adaptive corruption in batches of ten completed trials."""

import argparse
from datetime import datetime
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path

from filelock import FileLock
import optuna
from optuna.trial import TrialState

import compare_full_resnet_early_stop as experiment
import sample_adaptive_corruption as shared
from tune_e4_tpe import make_sampler, pick_trial, read_training_result, trial_directory


RESULTS_DIR = shared.BASELINE_DIR / "project" / "adaptive_tpe"
REFERENCE_RUN = experiment.RESULTS_DIR / "run-20261209-182157-176667"
STARTUP_TRIALS = 10
MILESTONES = (10, 20, 30)
SEARCH_SPACE = {
    "adaptive_mix": (0.25, 0.5, 0.75, 1.0),
    "ema_alpha": (0.2, 0.4, 0.6, 0.8, 0.9),
    "temperature": (0.5, 1.0, 2.0),
    "update_interval": (1, 3, 5, 10),
}


def load_reference(training):
    directory = REFERENCE_RUN / "Adaptive"
    config = json.loads((directory / "config.json").read_bytes())
    assert all(config[key] == value for key, value in training.items())
    assert config["corruption_probability"] == shared.P_CORRUPTION
    parameters = {
        "adaptive_mix": 1 - config["routing_uniform_mix"],
        "ema_alpha": config["routing_ema_alpha"],
        "temperature": config["routing_temperature"],
        "update_interval": config["adaptive_update_interval"],
    }
    assert parameters == experiment.DEFAULT_ADAPTIVE_PARAMETERS
    return {**parameters, **read_training_result(directory)}


def write_results(run_dir, completed, reference):
    rows = []
    for order, trial in enumerate(completed, 1):
        result = read_training_result(trial_directory(run_dir, trial.number) / "Adaptive")
        assert trial.value == result["best_validation_loss"]
        rows.append({"completion_order": order, "trial": trial.number, **trial.params, **result})
    best = min(rows, key=lambda row: (row["best_validation_loss"], row["trial"]))
    shared.save_csv(rows, run_dir / "trials.csv")
    shared.save_csv([
        {"configuration": "Adaptive original", **reference, "delta_validation_loss": 0.0},
        {"configuration": "Best found", **best,
         "delta_validation_loss": best["best_validation_loss"] - reference["best_validation_loss"]},
    ], run_dir / "comparison.csv")
    return best


def run(run_dir, target_trials):
    print(f"Adaptive TPE study {run_dir} | {shared.device} | target {target_trials}/{MILESTONES[-1]}", flush=True)
    clean, val_ids, eval_transform, masks, training = experiment.load_experiment_data(include_test=False)
    reference = load_reference(training)
    warmup_hashes = {}
    for filename in ("warmup_last.pth", "warmup_best.pth"):
        with (REFERENCE_RUN / filename).open("rb") as checkpoint:
            warmup_hashes[filename] = file_digest(checkpoint, "sha256").hexdigest()
    settings = {
        "training": training,
        "objective": "min_clean_validation_loss",
        "startup_trials": STARTUP_TRIALS,
        "total_trials": MILESTONES[-1],
        "report_milestones": list(MILESTONES),
        "good_fraction": 0.1,
        "sampler": "Optuna multivariate TPE",
        "sampler_seed": shared.TRAIN_SEED,
        "search_space": {name: list(values) for name, values in SEARCH_SPACE.items()},
        "reference_run": REFERENCE_RUN.as_posix(),
        "reference_parameters": {key: reference[key] for key in SEARCH_SPACE},
        "warmup_sha256": warmup_hashes,
    }
    path = run_dir / "study_config.json"
    if path.is_file():
        assert json.loads(path.read_bytes()) == settings
    else:
        shared.save_json(settings, path)

    storage = f"sqlite:///{(run_dir / 'study.sqlite3').as_posix()}"
    study = optuna.create_study(study_name="adaptive", storage=storage, direction="minimize",
                               sampler=make_sampler(startup_trials=STARTUP_TRIALS),
                               pruner=optuna.pruners.NopPruner(), load_if_exists=True)
    completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    while len(completed) < target_trials:
        trial = pick_trial(study, SEARCH_SPACE)
        directory = trial_directory(run_dir, trial.number)
        directory.mkdir(exist_ok=True)
        phase = "startup" if len(completed) < STARTUP_TRIALS else "TPE"
        print(f"Trial {len(completed) + 1}/{target_trials} | #{trial.number} | {phase} | {trial.params}", flush=True)
        _, result = experiment.train_method(
            "Adaptive", directory, clean, val_ids, eval_transform, masks, training,
            adaptive_parameters=trial.params, warmup_dir=REFERENCE_RUN,
        )
        score = result["best_validation_loss"]
        assert isfinite(score)
        study.tell(trial.number, score)
        completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        best = write_results(run_dir, completed, reference)
        print(f"Completed {len(completed)}/{target_trials} | trial #{trial.number} loss {score:.6f} | "
              f"best #{best['trial']} loss {best['best_validation_loss']:.6f}", flush=True)

    write_results(run_dir, completed, reference)
    print(f"Paused after {len(completed)} completed trials | {run_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=datetime.now().strftime("run-%Y%m%d-%H%M%S-%f"),
                        help="New study name or existing study to resume")
    parser.add_argument("--target-trials", type=int, choices=MILESTONES, default=MILESTONES[0],
                        help="Total completed trials at which to pause")
    args = parser.parse_args()
    if not args.run_id or args.run_id in {".", ".."} or Path(args.run_id).name != args.run_id:
        parser.error("run ID must be one directory name")
    run_dir = RESULTS_DIR / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run_dir / ".run.lock"), timeout=0):
        run(run_dir, args.target_trials)


if __name__ == "__main__":
    main()
