import optuna
from runner import run_inference
from telemetry import collect_telemetry
from objective_function import compute_score
from strategy import get_weights
from workload_classifier import classify_workload
from workload_strategy import map_workload_to_mode
from prompt_config import get_prompt
from goal_manager import get_weights_for_goal

MODEL_PATH = r"C:\Users\karth\llama.cpp\models\tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
MODE = map_workload_to_mode(classify_workload(get_prompt()))

def objective(trial):

    threads = trial.suggest_int("threads", 1, 12)
    batch = trial.suggest_int("batch", 8, 128, step=8)

    latency, tokens_sec, ttft = run_inference(
        get_prompt(),
        threads,
        batch,
        model_path=MODEL_PATH
    )

    telemetry = collect_telemetry()

    metrics = {
        "latency_sec": latency,
        "tokens_per_sec": tokens_sec,
        "ram_used_percent": telemetry["ram_used_percent"]
    }

    weights = get_weights(MODE)

    score = compute_score(metrics, weights)

    print("Trial:", trial.params, "Score:", score)

    return score

def run_bayesian_optimization(n_trials=15, prompt=None, model_path=None, mode=None, goal_spec=None):
    """
    Run Bayesian optimization and return best config.
    If goal_spec is provided, weights shift by goal (minimize_latency, maximize_throughput, etc.).
    """
    if prompt is None:
        prompt = get_prompt()
    if model_path is None:
        model_path = MODEL_PATH
    if mode is None:
        workload = classify_workload(prompt)
        mode = map_workload_to_mode(workload)
        print(f"Workload: {workload} -> mode: {mode}")

    use_goal = goal_spec is not None and (goal_spec.get("goal") or goal_spec.get("priority"))

    def objective_with_context(trial):
        threads = trial.suggest_int("threads", 1, 12)
        batch = trial.suggest_int("batch", 8, 128, step=8)

        latency, tokens_sec, ttft = run_inference(
            prompt,
            threads,
            batch,
            model_path=model_path
        )

        telemetry = collect_telemetry()

        metrics = {
            "latency_sec": latency,
            "tokens_per_sec": tokens_sec,
            "ram_used_percent": telemetry["ram_used_percent"]
        }

        weights = get_weights_for_goal(goal_spec) if use_goal else get_weights(mode)
        score = compute_score(metrics, weights)

        print("Trial:", trial.params, "Score:", score)

        return score
    
    study = optuna.create_study(direction="maximize")
    study.optimize(objective_with_context, n_trials=n_trials)

    print("\nBEST CONFIG")
    print(study.best_params)
    
    return study.best_params, study.best_value

# Standalone execution (uses PROMPT env or default from prompt_config)
if __name__ == "__main__":
    run_bayesian_optimization(prompt=get_prompt())
