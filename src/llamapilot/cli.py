"""``llamapilot`` command-line interface."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from llamapilot import __version__
from llamapilot.agent import recommend_config
from llamapilot.benchmarks import batch_sweep, model_sweep, stress_test, thread_sweep
from llamapilot.config import RUNNERS, STRESS_PROMPTS, Settings, load_settings
from llamapilot.hardware import select_hardware
from llamapilot.history import DecisionTrail, RunHistory, save_best_config
from llamapilot.objectives import (
    GOALS,
    MODES,
    PRIORITIES,
    classify_workload,
    get_weights,
    mode_for_prompt,
    weights_for_goal,
)
from llamapilot.optimizers import LocalSearchOptimizer, Trial, bayesian_optimize
from llamapilot.predictor import PerformancePredictor
from llamapilot.runner import InferenceConfig, InferenceError, make_runner
from llamapilot.telemetry import collect_telemetry, detect_hardware, system_info


def _parse_ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def _common_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    g = p.add_argument_group("common options")
    g.add_argument("-c", "--config", help="path to llamapilot.toml")
    g.add_argument("--runner", choices=RUNNERS, help="inference runner (default: llama.cpp)")
    g.add_argument("-m", "--model", help="model key from config, or a .gguf path")
    g.add_argument("-p", "--prompt", help="prompt to benchmark with")
    g.add_argument("--llama-cli", dest="llama_cli", help="path to llama-cli")
    g.add_argument("--data-dir", dest="data_dir", help="where history/results are stored")
    g.add_argument("--json", action="store_true", help="machine-readable output")
    return p


def build_parser() -> argparse.ArgumentParser:
    common = _common_parser()
    parser = argparse.ArgumentParser(
        prog="llamapilot",
        description="Telemetry-aware autotuner for local llama.cpp inference.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    sub.add_parser("sysinfo", parents=[common], help="show CPU/RAM/GPU info and live telemetry")

    run = sub.add_parser("run", parents=[common], help="run one inference and log it")
    run.add_argument("-t", "--threads", type=int, default=4)
    run.add_argument("-b", "--batch", type=int, default=32)
    run.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto")

    rec = sub.add_parser("recommend", parents=[common], help="run once, then suggest a better config")
    rec.add_argument("-t", "--threads", type=int, default=4)
    rec.add_argument("-b", "--batch", type=int, default=32)
    rec.add_argument("--mode", choices=MODES)

    opt = sub.add_parser("optimize", parents=[common], help="search for the best threads/batch")
    opt.add_argument("-s", "--strategy", choices=("local", "bayesian"), default="bayesian")
    opt.add_argument("-n", "--trials", type=int, default=15, help="Bayesian trials")
    opt.add_argument("--iterations", type=int, default=5, help="local-search iterations")
    opt.add_argument("--goal", choices=GOALS, help="explicit goal (overrides --mode)")
    opt.add_argument("--priority", choices=PRIORITIES, default="medium")
    opt.add_argument("--mode", choices=MODES, help="objective weights (default: from prompt)")
    opt.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    opt.add_argument("-t", "--threads", type=int, default=4, help="local-search start")
    opt.add_argument("-b", "--batch", type=int, default=32, help="local-search start")
    opt.add_argument("--seed", type=int)

    bench = sub.add_parser("bench", parents=[common], help="parameter sweeps")
    bench.add_argument("sweep", choices=("threads", "batch", "models"))
    bench.add_argument("--values", type=_parse_ints, help="comma-separated values to sweep")
    bench.add_argument("-t", "--threads", type=int, default=4)
    bench.add_argument("-b", "--batch", type=int, default=32)
    bench.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")

    stress = sub.add_parser("stress", parents=[common], help="repeat runs, detect degradation")
    stress.add_argument("-i", "--iterations", type=int, default=5)
    stress.add_argument("-t", "--threads", type=int, default=4)
    stress.add_argument("-b", "--batch", type=int, default=32)
    stress.add_argument("--out", help="report directory (default: data dir)")

    hist = sub.add_parser("history", parents=[common], help="show logged runs")
    hist.add_argument("-n", "--last", type=int, default=20)

    sub.add_parser("dashboard", parents=[common], help="launch the Streamlit dashboard")
    return parser


def _settings(args: argparse.Namespace) -> Settings:
    return load_settings(args.config).with_overrides(
        runner=args.runner, llama_cli=args.llama_cli, data_dir=args.data_dir, prompt=args.prompt
    )


def _emit(args: argparse.Namespace, payload: Any, text: str) -> None:
    print(json.dumps(payload, indent=2, default=str) if args.json else text)


def _print_trial(trial: Trial) -> None:
    m = trial.metrics
    tps = m.get("tokens_per_sec")
    print(
        f"  threads={trial.config.threads:<3} batch={trial.config.batch:<4} "
        f"latency={m['latency_sec']:>7.2f}s  tok/s={tps if tps is not None else '-':>7}  "
        f"score={trial.score:>8.2f}",
        file=sys.stderr,
    )


def cmd_sysinfo(args: argparse.Namespace, settings: Settings) -> int:
    info = {"system": system_info(), "telemetry": collect_telemetry()}
    lines = [f"{k:>20}: {v}" for k, v in info["system"].items() if k != "gpu"]
    gpu = info["system"]["gpu"]
    lines.append(f"{'gpu':>20}: " + (f"{gpu['name']} ({gpu['vram_total_mb']:.0f} MiB)" if gpu else "none"))
    t = info["telemetry"]
    lines.append(f"{'live load':>20}: CPU {t['cpu_percent']}%  RAM {t['ram_used_percent']}%")
    _emit(args, info, "\n".join(lines))
    return 0


def cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    label, path = settings.resolve_model(args.model)
    telemetry = collect_telemetry()
    workload = classify_workload(settings.prompt)
    decision = select_hardware(workload, telemetry, detect_hardware(telemetry))
    backend = decision.choice if args.backend == "auto" else args.backend
    if args.backend == "auto":
        DecisionTrail(settings.decision_trail_file).record(workload, telemetry, decision)

    config = InferenceConfig(args.threads, args.batch, path, backend)
    result = make_runner(settings).run(settings.prompt, config)
    RunHistory(settings.history_file).append(
        {"model": label, "backend": backend, "threads": config.threads, "batch": config.batch,
         "latency_sec": result.latency_sec, "tokens_per_sec": result.tokens_per_sec,
         "ttft_sec": result.ttft_sec, "cpu_percent": telemetry["cpu_percent"],
         "ram_used_percent": telemetry["ram_used_percent"],
         **({"gpu_util_percent": telemetry["gpu"]["gpu_util_percent"],
             "vram_used_mb": telemetry["gpu"]["vram_used_mb"],
             "vram_total_mb": telemetry["gpu"]["vram_total_mb"]} if telemetry["gpu"] else {})}
    )  # fmt: skip
    payload = {"model": label, "backend": backend, "routing": decision.reason,
               **config.as_dict(), **result.__dict__}  # fmt: skip
    text = (
        f"{result.output.strip()}\n\n"
        f"model={label} backend={backend} ({decision.reason}) threads={config.threads} batch={config.batch}\n"
        f"latency={result.latency_sec}s  tokens/s={result.tokens_per_sec}  ttft={result.ttft_sec}s"
    )
    _emit(args, payload, text)
    return 0


def cmd_recommend(args: argparse.Namespace, settings: Settings) -> int:
    _, path = settings.resolve_model(args.model)
    config = InferenceConfig(args.threads, args.batch, path)
    result = make_runner(settings).run(settings.prompt, config)
    metrics = {"threads": config.threads, "batch": config.batch, **result.__dict__}
    rec = recommend_config(
        metrics,
        prompt=settings.prompt,
        mode=args.mode,
        historical_best=RunHistory(settings.history_file).best_config(),
        max_threads=settings.max_threads,
    )
    payload = {"current": {k: v for k, v in metrics.items() if k != "output"}, "recommendation": rec.__dict__}
    text = (
        f"current:     threads={config.threads} batch={config.batch} "
        f"latency={result.latency_sec}s tok/s={result.tokens_per_sec}\n"
        f"recommended: threads={rec.threads} batch={rec.batch} (mode: {rec.mode})\n"
        + "\n".join(f"  - {r}" for r in rec.reasons)
    )
    _emit(args, payload, text)
    return 0


def cmd_optimize(args: argparse.Namespace, settings: Settings) -> int:
    label, path = settings.resolve_model(args.model)
    runner = make_runner(settings)
    if args.goal:
        weights, objective = weights_for_goal(args.goal, args.priority), f"goal={args.goal}/{args.priority}"
    else:
        mode = args.mode or mode_for_prompt(settings.prompt)
        weights, objective = get_weights(mode), f"mode={mode}"
    template = InferenceConfig(args.threads, args.batch, path, args.backend)
    print(f"Optimising {label} ({args.strategy}, {objective})", file=sys.stderr)

    if args.strategy == "bayesian":
        result = bayesian_optimize(
            runner, settings.prompt, weights, template,
            n_trials=args.trials, max_threads=settings.max_threads,
            seed=args.seed, on_trial=_print_trial,
        )  # fmt: skip
    else:
        history = RunHistory(settings.history_file)
        result = LocalSearchOptimizer(
            runner, settings.prompt, weights,
            max_threads=settings.max_threads, max_iterations=args.iterations,
            predictor=PerformancePredictor().fit(history.read()), on_trial=_print_trial,
        ).run(template)  # fmt: skip

    best = {"model": label, **result.best_config.as_dict(), "score": round(result.best_score, 3),
            "metrics": result.best_metrics, "trials": len(result.trials),
            "stop_reason": result.stop_reason}  # fmt: skip
    save_best_config(settings.best_config_file, best)
    text = (
        f"\n{result.stop_reason}. Best of {len(result.trials)} trials:\n"
        f"  threads={result.best_config.threads} batch={result.best_config.batch} "
        f"tok/s={result.best_metrics['tokens_per_sec']} latency={result.best_metrics['latency_sec']}s "
        f"score={result.best_score:.2f}\n"
        f"Saved to {settings.best_config_file}"
    )
    _emit(args, best, text)
    return 0


def cmd_bench(args: argparse.Namespace, settings: Settings) -> int:
    _, path = settings.resolve_model(args.model)
    runner = make_runner(settings)
    base = InferenceConfig(args.threads, args.batch, path, args.backend)
    if args.sweep == "threads":
        values = args.values or sorted(
            {1, 2, 4, 6, 8, 12, settings.max_threads} & set(range(1, settings.max_threads + 1))
        )
        df = thread_sweep(runner, settings.prompt, base, values)
    elif args.sweep == "batch":
        df = batch_sweep(runner, settings.prompt, base, args.values or [16, 32, 64, 128, 256, 512])
    else:
        if not settings.models:
            print("No [models] configured in llamapilot.toml; nothing to compare.", file=sys.stderr)
            return 2
        df = model_sweep(runner, settings.prompt, base, settings.models)
    _emit(args, df.to_dict(orient="records"), df.to_string(index=False))
    return 0


def cmd_stress(args: argparse.Namespace, settings: Settings) -> int:
    _, path = settings.resolve_model(args.model)
    prompts = [args.prompt] if args.prompt else list(STRESS_PROMPTS)

    def on_run(row: dict[str, Any]) -> None:
        status = "ERROR" if row["error"] else ("DEGRADED" if row["degraded"] else "ok")
        print(f"  [{row['iteration']}] {row['prompt'][:30]:<30} {row['tokens_per_sec']} tok/s  {status}",
              file=sys.stderr)  # fmt: skip

    report = stress_test(
        make_runner(settings), prompts, InferenceConfig(args.threads, args.batch, path),
        iterations=args.iterations, on_run=on_run,
    )  # fmt: skip
    csv_path, json_path = report.write(args.out or settings.data_dir)
    payload = {"stability": report.stability, "degraded": report.degraded_count, "runs": len(report.runs)}
    _emit(args, payload, f"\n{report.stability['message']} — {report.degraded_count}/{len(report.runs)} "
                         f"runs degraded\nReport: {csv_path}, {json_path}")  # fmt: skip
    return 0 if report.stability["passed"] else 1


def cmd_history(args: argparse.Namespace, settings: Settings) -> int:
    history = RunHistory(settings.history_file)
    df = history.read().tail(args.last)
    if df.empty:
        print(f"No runs logged yet in {settings.history_file}", file=sys.stderr)
        return 0
    best = history.best_config()
    cols = ["timestamp", "model", "backend", "threads", "batch", "latency_sec", "tokens_per_sec"]
    _emit(args, {"runs": df.to_dict(orient="records"), "best": best},
          df[cols].to_string(index=False) + f"\n\nbest: {best}")  # fmt: skip
    return 0


def cmd_dashboard(args: argparse.Namespace, settings: Settings) -> int:
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print('Dashboard needs Streamlit: pip install "llamapilot[dashboard]"', file=sys.stderr)
        return 2
    app = Path(__file__).with_name("dashboard.py")
    forwarded = []
    for flag, value in (("--config", args.config), ("--runner", args.runner),
                        ("--data-dir", args.data_dir), ("--llama-cli", args.llama_cli)):  # fmt: skip
        if value:
            forwarded += [flag, value]
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--", *forwarded]
    return subprocess.call(cmd)


COMMANDS = {
    "sysinfo": cmd_sysinfo,
    "run": cmd_run,
    "recommend": cmd_recommend,
    "optimize": cmd_optimize,
    "bench": cmd_bench,
    "stress": cmd_stress,
    "history": cmd_history,
    "dashboard": cmd_dashboard,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = _settings(args)
        return COMMANDS[args.command](args, settings)
    except (InferenceError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
