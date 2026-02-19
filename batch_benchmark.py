from runner import run_inference
import pandas as pd

PROMPT = "Explain GPUs simply."

THREADS = 10  # your optimal value ⭐
BATCH_SIZES = [16, 32, 64, 128, 256, 512]

results = []

for b in BATCH_SIZES:
    latency, tokens_sec, _ = run_inference(PROMPT, THREADS, b)

    results.append({
        "batch": b,
        "latency_sec": latency,
        "tokens_per_sec": tokens_sec
    })

df = pd.DataFrame(results)
print(df)
