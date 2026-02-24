from runner import run_inference
from config_manager import save_config
from objective_function import compute_score
from strategy import get_weights
from knowledge_base import is_bad_config, remember_bad_config
from telemetry import collect_telemetry
from adaptive_controller import adjust_for_system_pressure
from safety_guard import check_system_safety
from meta_learner import MetaLearner
from prompt_config import get_prompt
import copy
import psutil

MODE = "balanced"

baseline_config = {
    "threads": 10,
    "batch": 32,
    "model": "Q8_0",
    "model_path": r"C:\Users\karth\llama.cpp\models\tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
}

MAX_ITERATIONS = 5


def evaluate(cfg):
    latency, tokens_sec, _ttft = run_inference(
        get_prompt(),
        cfg["threads"],
        cfg["batch"],
        model_path=cfg["model_path"]
    )
    ram_percent = psutil.virtual_memory().percent

    return {
        "latency_sec": latency,
        "tokens_per_sec": tokens_sec,
        "ram_used_percent": ram_percent
    }


def generate_candidates(cfg, telemetry=None):
    candidates = []

    high_pressure = (
        telemetry is not None
        and (telemetry["cpu_percent"] > 85 or telemetry["ram_used_percent"] > 85)
    )

    if high_pressure:
        thread_variations = [max(1, cfg["threads"] - 2), cfg["threads"]]
        batch_variations = [max(8, cfg["batch"] // 2), cfg["batch"]]
    else:
        thread_variations = [cfg["threads"] - 2, cfg["threads"], cfg["threads"] + 2]
        batch_variations = [cfg["batch"] // 2, cfg["batch"], cfg["batch"] * 2]

    for t in thread_variations:
        for b in batch_variations:
            if 1 <= t <= 12 and 8 <= b <= 512:
                candidate = copy.deepcopy(cfg)
                candidate["threads"] = t
                candidate["batch"] = b
                candidates.append(candidate)

    return candidates


learner = MetaLearner()
learner.train()

current_best = baseline_config
best_metrics = evaluate(current_best)
weights = get_weights(MODE)
best_score = compute_score(best_metrics, weights)
current_best_tokens = best_metrics["tokens_per_sec"]

print("\nStarting Auto-Optimization...\n")

for iteration in range(MAX_ITERATIONS):

    print(f"\nITERATION {iteration + 1}")

    telemetry = collect_telemetry()
    status = check_system_safety(telemetry)
    if "CRITICAL" in status or "SATURATION" in status:
        print(status)
        break

    candidates = generate_candidates(current_best, telemetry=telemetry)
    improved = False
    weights = get_weights(MODE)

    for cfg in candidates:
        candidate_cfg = adjust_for_system_pressure(cfg, telemetry)

        if is_bad_config(candidate_cfg):
            continue

        # Meta-learner prediction filter
        prediction = learner.predict(candidate_cfg["threads"], candidate_cfg["batch"])
        if prediction and prediction < current_best_tokens:
            continue  # skip weak configs

        metrics = evaluate(candidate_cfg)
        score = compute_score(metrics, weights)

        print({
            "threads": candidate_cfg["threads"],
            "batch": candidate_cfg["batch"],
            "latency": metrics["latency_sec"],
            "tokens/sec": metrics["tokens_per_sec"],
            "score": round(score, 2)
        })

        if score > best_score:
            best_score = score
            best_metrics = metrics
            current_best = candidate_cfg
            current_best_tokens = metrics["tokens_per_sec"]
            improved = True
        else:
            remember_bad_config(candidate_cfg)

    if not improved:
        print("\nConverged → No better config found")
        break

print("\nFINAL BEST CONFIG")
print(current_best)

save_config(current_best)

print("\nSaved to best_config.json")
