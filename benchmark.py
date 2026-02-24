from runner import run_inference
from prompt_config import get_prompt
import pandas as pd

THREAD_COUNTS = [2, 4, 6, 8, 10, 12]

results = []

for t in THREAD_COUNTS:
    latency, tokens_sec, _ = run_inference(get_prompt(), t, 32)

    results.append({
        "threads": t,
        "latency_sec": latency,
        "tokens_per_sec": tokens_sec
    })

df = pd.DataFrame(results)
print(df)
