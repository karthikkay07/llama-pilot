from runner import run_inference
from profiler import get_system_info
from agent import recommend_config
from prompt_config import get_prompt

current_config = {
    "threads": 10,
    "batch": 32,
    "model": "Q8_0",
    "model_path": r"C:\Users\karth\llama.cpp\models\tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
}

# Run inference
latency, tokens_sec, _ = run_inference(
    get_prompt(),
    current_config["threads"],
    current_config["batch"],
    model_path=current_config["model_path"]
)

system_info = get_system_info()

metrics = {
    "latency_sec": latency,
    "tokens_per_sec": tokens_sec,
    "ram_used_percent": system_info["ram_used_percent"],
    "threads": current_config["threads"],
    "batch": current_config["batch"],
    "model": current_config["model"]
}

print("\n=== CURRENT METRICS ===")
print(metrics)

# Agent recommendation
# mode: latency, throughput, balanced
recommendation = recommend_config(metrics, mode="balanced")

print("\n=== AGENT RECOMMENDATION ===")
print(recommendation)
