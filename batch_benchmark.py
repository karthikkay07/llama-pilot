from runner import run_inference
from prompt_config import get_prompt
import pandas as pd

THREADS = 10
BATCH_SIZES = [16, 32, 64, 128, 256, 512]

results = []

for b in BATCH_SIZES:
    latency, tokens_sec, _ = run_inference(get_prompt(), THREADS, b)

    results.append({
        "batch": b,
        "latency_sec": latency,
        "tokens_per_sec": tokens_sec
    })

df = pd.DataFrame(results)
print(df)
