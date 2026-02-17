from runner import run_inference
import pandas as pd

PROMPT = "Explain GPUs simply."

THREAD_COUNTS = [2, 4, 6, 8, 10, 12]

results = []

for t in THREAD_COUNTS:
    latency, tokens_sec = run_inference(PROMPT, t)

    results.append({
        "threads": t,
        "latency_sec": latency,
        "tokens_per_sec": tokens_sec
    })

df = pd.DataFrame(results)
print(df)
