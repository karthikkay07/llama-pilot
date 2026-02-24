from runner import run_inference
from logger import log_run
from prompt_config import get_prompt

THREADS = 10
BATCH = 32

MODELS = {
    "Q4_K_M": r"C:\Users\karth\llama.cpp\models\tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    "Q8_0": r"C:\Users\karth\llama.cpp\models\tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
}

for name, path in MODELS.items():
    latency, tokens_sec, _ = run_inference(get_prompt(), THREADS, BATCH, model_path=path)

    print(name, latency, tokens_sec)

    log_run({
        "model": name,
        "threads": THREADS,
        "batch": BATCH,
        "latency_sec": latency,
        "tokens_per_sec": tokens_sec
    })