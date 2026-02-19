from runner import run_inference
from telemetry import collect_telemetry
from degradation_detection import detect_degradation
from stability_check import check_stability
import json
import csv
import os

PROMPTS = [
    "Explain GPUs simply.",
    "Explain neural networks in detail.",
    "Write a long essay about AI systems.",
]

THREADS = 10
BATCH = 32
DEGRADATION_THRESHOLD = 0.15

def run_stress_test(iterations=5):
    run_results = []
    baseline_tokens_sec = None

    for i in range(iterations):
        for prompt in PROMPTS:
            try:
                telemetry_before = collect_telemetry()
                latency, tokens_sec, ttft = run_inference(prompt, THREADS, BATCH)
                telemetry_after = collect_telemetry()
            except Exception as e:
                run_results.append({
                    "iteration": i,
                    "prompt": prompt[:50],
                    "latency_sec": None,
                    "tokens_per_sec": None,
                    "ttft_sec": None,
                    "cpu_before": None,
                    "ram_before": None,
                    "cpu_after": None,
                    "ram_after": None,
                    "degraded": False,
                    "error": str(e),
                })
                print(i, prompt[:30], "CRASH", str(e))
                continue

            if baseline_tokens_sec is None and tokens_sec is not None:
                baseline_tokens_sec = tokens_sec

            degraded = detect_degradation(baseline_tokens_sec, tokens_sec, DEGRADATION_THRESHOLD)

            row = {
                "iteration": i,
                "prompt": prompt[:50],
                "latency_sec": latency,
                "tokens_per_sec": tokens_sec,
                "ttft_sec": ttft,
                "cpu_before": telemetry_before["cpu_percent"],
                "ram_before": telemetry_before["ram_used_percent"],
                "cpu_after": telemetry_after["cpu_percent"],
                "ram_after": telemetry_after["ram_used_percent"],
                "degraded": degraded,
                "error": None,
            }
            run_results.append(row)

            print(i, prompt[:30], latency, tokens_sec, "DEGRADED" if degraded else "")

    stability = check_stability(
        [{"latency_sec": r["latency_sec"], "tokens_per_sec": r["tokens_per_sec"]} for r in run_results]
    )
    print("\nStability:", stability["message"])

    return run_results, stability


def write_stress_report(run_results, stability, csv_path="stress_report.csv", json_path="stress_report.json"):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)

    if run_results:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=run_results[0].keys())
            w.writeheader()
            w.writerows(run_results)

    summary = {
        "total_runs": len(run_results),
        "degraded_count": sum(1 for r in run_results if r.get("degraded")),
        "stability": stability,
    }
    with open(json_path, "w") as f:
        json.dump({"summary": summary, "runs": run_results}, f, indent=2)

    print(f"\nReport written: {csv_path}, {json_path}")


if __name__ == "__main__":
    run_results, stability = run_stress_test(iterations=5)
    write_stress_report(run_results, stability)
