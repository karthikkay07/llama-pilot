from runner import run_inference
from agent import recommend_config
from regression_detection import detect_regression
from history_analyzer import get_best_historical_config
from prompt_config import get_prompt

config = {
    "threads": 10,
    "batch": 32,
    "model": "Q8_0",
    "model_path": r"C:\Users\karth\llama.cpp\models\tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
}

def evaluate(prompt, cfg):
    latency, tokens_sec, _ = run_inference(
        prompt,
        cfg["threads"],
        cfg["batch"],
        model_path=cfg["model_path"]
    )

    return {
        "latency_sec": latency,
        "tokens_per_sec": tokens_sec
    }

print("\nINITIAL RUN")
baseline = evaluate(get_prompt(), config)
print("Baseline:", baseline)

status = detect_regression(baseline)
print("\nRegression Status:", status)
if "Regression" in status:
    print("Suggest re-optimization")

best = get_best_historical_config()
print("\n📊 Historical Best:", best)

metrics = {
    **baseline,
    **config
}

print("\nAGENT ANALYSIS")
recommended = recommend_config(metrics, mode="balanced")
print("Recommended:", recommended)

print("\nRE-RUN WITH NEW CONFIG")
new_result = evaluate(get_prompt(), recommended)
print("New Result:", new_result)

# ---------------- COMPARISON ----------------
print("\nCOMPARISON")

if new_result["tokens_per_sec"] > baseline["tokens_per_sec"]:
    print("Improvement detected → Adopting new config")
    config = recommended
else:
    print("No improvement → Keeping baseline")
