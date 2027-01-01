"""Tune Sample-Adaptive E4 with Optuna and a shared Uniform warm-up."""

import argparse
from datetime import datetime
import json
from math import ceil, isfinite
from pathlib import Path

from filelock import FileLock
import optuna
from optuna.distributions import CategoricalDistribution
from optuna.trial import TrialState
import pandas as pd
import torch

import compare_full_resnet_early_stop as experiment
from compare_layer3_layer4 import write_group_comparison
import sample_adaptive_corruption as shared


RESULTS_DIR = shared.BASELINE_DIR / "project" / "e4_tpe"
STARTUP_TRIALS = 10
MAX_TRIALS = 40
SEARCH_SPACE = {
    "composite_probability": (0.5, 0.75, 1.0),
    "beta": (0.2, 0.4, 0.6, 0.8, 0.9),
    "min_observations": (1, 2, 3),
    "secondary_area": (0.1, 0.25, 0.5),
    "update_interval": (1, 3, 5, 10),
}
REFERENCE_PARAMETERS = {
    "composite_probability": 1.0,
    "beta": 0.8,
    "min_observations": 1,
    "secondary_area": 0.5,
    "update_interval": 1,
}


def make_sampler(*, startup_trials=STARTUP_TRIALS):
    return optuna.samplers.TPESampler(n_startup_trials=startup_trials, gamma=lambda n: ceil(n / 10),
                                      seed=shared.TRAIN_SEED, multivariate=True, constant_liar=False)


def pick_trial(study, search_space=SEARCH_SPACE):
    for pending in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        if pending.params.keys() == search_space.keys():
            return pending
        study.tell(pending.number, state=TrialState.FAIL)
    evaluated = {
        tuple(trial.params[key] for key in search_space)
        for trial in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    }
    distributions = {key: CategoricalDistribution(values) for key, values in search_space.items()}
    for _ in range(512):
        trial = study.ask(fixed_distributions=distributions)
        if tuple(trial.params[key] for key in search_space) not in evaluated:
            return trial
        study.tell(trial, state=TrialState.FAIL)
    raise RuntimeError("TPE repeatedly proposed already evaluated configurations")


def trial_directory(run_dir, number):
    return run_dir / f"trial-{number:03d}"


def read_training_result(directory):
    summary = json.loads((directory / "training_summary.json").read_bytes())
    best_row = pd.read_csv(directory / "history.csv").set_index("epoch").loc[summary["best_epoch"]]
    return {**summary, "validation_macro_f1_at_best": best_row.validation_macro_f1}


def write_results(run_dir, completed):
    rows = []
    for trial in completed:
        directory = trial_directory(run_dir, trial.number) / "E4"
        summary = read_training_result(directory)
        assert trial.value == summary["best_validation_loss"]
        rows.append({"trial": trial.number, **trial.params, **summary})
    reference = rows[0]
    assert all(reference[key] == value for key, value in REFERENCE_PARAMETERS.items())
    best = min(rows, key=lambda row: (row["best_validation_loss"], row["trial"]))
    shared.save_csv(rows, run_dir / "trials.csv")
    shared.save_csv([
        {"configuration": "E4 original", **reference, "delta_validation_loss": 0.0},
        {"configuration": "Best found", **best,
         "delta_validation_loss": best["best_validation_loss"] - reference["best_validation_loss"]},
    ], run_dir / "comparison.csv")
    return reference, best


def evaluate_finalists(run_dir, reference, best, clean, eval_transform):
    output = run_dir / "test_comparison"
    output.mkdir(exist_ok=True)
    models, summaries = {}, {}
    for name, row in (("E4_original", reference), ("E4_tuned", best)):
        (output / name).mkdir(exist_ok=True)
        checkpoint = torch.load(row["best_checkpoint"], map_location="cpu", weights_only=True)
        model = shared.create_frozen_resnet18(train_layer3=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        models[name] = model.eval()
        summaries[name] = {**row, "experiment": name}
    groups = shared.evaluate_experiments(output, models, summaries, clean, eval_transform,
                                        pd.read_csv(experiment.REFERENCE_GROUPS), train_all=True)
    shared.write_comparison(output, list(summaries.values()), groups, reference_method="E4_original",
                            extra_columns=("best_validation_loss", "epochs_completed", *SEARCH_SPACE))
    write_group_comparison(output, groups, reference_method="E4_original")


def run(run_dir, target_trials):
    print(f"E4 TPE study {run_dir} | {shared.device} | target {target_trials}/{MAX_TRIALS} completed trials", flush=True)
    clean, val_ids, eval_transform, masks, config = experiment.load_experiment_data(include_test=target_trials == MAX_TRIALS)
    settings = {"training": config, "objective": "min_clean_validation_loss", "startup_trials": STARTUP_TRIALS,
                "total_trials": MAX_TRIALS, "good_fraction": 0.1, "sampler": "Optuna multivariate TPE",
                "sampler_seed": shared.TRAIN_SEED, "search_space": {key: list(values) for key, values in SEARCH_SPACE.items()},
                "reference_parameters": REFERENCE_PARAMETERS}
    settings_path = run_dir / "study_config.json"
    if settings_path.is_file():
        assert json.loads(settings_path.read_bytes()) == settings
    else:
        shared.save_json(settings, settings_path)

    storage = f"sqlite:///{(run_dir / 'study.sqlite3').as_posix()}"
    study = optuna.create_study(study_name="e4", storage=storage, direction="minimize", sampler=make_sampler(),
                               pruner=optuna.pruners.NopPruner(), load_if_exists=True)
    if not study.get_trials(deepcopy=False):
        study.enqueue_trial(REFERENCE_PARAMETERS)
    warmup = run_dir / "uniform_warmup"
    warmup.mkdir(exist_ok=True)
    if not (warmup / "warmup_last.pth").is_file() or not (warmup / "warmup_best.pth").is_file():
        print(f"Training the shared {experiment.WARMUP_EPOCHS}-epoch Uniform warm-up", flush=True)
        experiment.train_method("E1", warmup, clean, val_ids, eval_transform, masks, config, warmup_only=True)

    completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    while len(completed) < target_trials:
        trial = pick_trial(study)
        directory = trial_directory(run_dir, trial.number)
        directory.mkdir(exist_ok=True)
        phase = "startup" if len(completed) < STARTUP_TRIALS else "TPE"
        print(f"Trial {len(completed) + 1}/{target_trials} | #{trial.number} | {phase} | {trial.params}", flush=True)
        _, summary = experiment.train_method("E4", directory, clean, val_ids, eval_transform, masks, config,
                                              e4_parameters=trial.params, warmup_dir=warmup)
        score = summary["best_validation_loss"]
        assert isfinite(score)
        study.tell(trial.number, score)
        completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        _, best = write_results(run_dir, completed)
        print(f"Completed {len(completed)}/{target_trials} | trial #{trial.number} loss {score:.6f} | "
              f"best #{best['trial']} loss {best['best_validation_loss']:.6f}", flush=True)

    reference, best = write_results(run_dir, completed)
    if target_trials == MAX_TRIALS:
        evaluate_finalists(run_dir, reference, best, clean, eval_transform)
    print(f"Finished {len(completed)} completed trials | {run_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=datetime.now().strftime("run-%Y%m%d-%H%M%S-%f"),
                        help="New study name or existing study to resume")
    parser.add_argument("--target-trials", type=int, default=STARTUP_TRIALS,
                        help="Total number of completed trials at which to pause the study")
    args = parser.parse_args()
    if not args.run_id or args.run_id in {".", ".."} or Path(args.run_id).name != args.run_id:
        parser.error("run ID must be one directory name")
    if not 1 <= args.target_trials <= MAX_TRIALS:
        parser.error(f"target trials must be between 1 and {MAX_TRIALS}")
    run_dir = RESULTS_DIR / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run_dir / ".run.lock"), timeout=0):
        run(run_dir, args.target_trials)


if __name__ == "__main__":
    main()
