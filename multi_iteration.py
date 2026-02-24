from runner import run_inference
from prompt_config import get_prompt

baseline_config = {
    "threads": 10,
    "batch": 32,
    "model": "Q8_0",
    "model_path": r"C:\Users\karth\llama.cpp\models\tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
}

def evaluate(cfg):
    latency, tokens_sec, _ = run_inference(
        get_prompt(),
        cfg["threads"],
        cfg["batch"],
        model_path=cfg["model_path"]
    )

    return latency, tokens_sec

# ---------------- Candidate Configurations ----------------
candidates = [
    baseline_config,
    {**baseline_config, "threads": 8},
    {**baseline_config, "threads": 12},
    {**baseline_config, "batch": 16},
    {**baseline_config, "batch": 64},
]

results = []

print("\nRunning Multi-Config Optimization...\n")

for cfg in candidates:
    latency, tokens_sec = evaluate(cfg)

    result = {
        "threads": cfg["threads"],
        "batch": cfg["batch"],
        "latency_sec": latency,
        "tokens_per_sec": tokens_sec
    }

    print(result)
    results.append(result)

# ---------------- Select Best ----------------
best = max(results, key=lambda x: x["tokens_per_sec"])

print("\nBEST CONFIG FOUND")
print(best)
