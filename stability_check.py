def check_stability(run_results):
    """
    Verify: no crashes, no runaway configs, consistent metrics.
    run_results: list of dicts with latency_sec, tokens_per_sec (and optionally threads, batch).
    Returns dict with passed: bool, no_crashes: bool, no_runaway: bool, consistent_metrics: bool, message: str.
    """
    if not run_results:
        return {
            "passed": False,
            "no_crashes": True,
            "no_runaway": False,
            "consistent_metrics": False,
            "message": "No runs to check",
        }

    no_crashes = all(
        r.get("latency_sec") is not None and r.get("tokens_per_sec") is not None
        for r in run_results
    )

    latencies = [r["latency_sec"] for r in run_results if r.get("latency_sec") is not None]
    tokens_sec_list = [r["tokens_per_sec"] for r in run_results if r.get("tokens_per_sec") is not None]

    # Runaway: latency > 5 min or tokens_sec wildly low/high
    sane_latency = 0 < (max(latencies) if latencies else 0) < 600
    sane_throughput = (
        all(0 < t < 1000 for t in tokens_sec_list)
        if tokens_sec_list
        else True
    )
    no_runaway = sane_latency and sane_throughput

    # Consistent: coefficient of variation of tokens_sec not too high
    if len(tokens_sec_list) >= 2:
        mean_t = sum(tokens_sec_list) / len(tokens_sec_list)
        var_t = sum((t - mean_t) ** 2 for t in tokens_sec_list) / len(tokens_sec_list)
        std_t = var_t ** 0.5
        cv = (std_t / mean_t) if mean_t else 0
        consistent_metrics = cv < 0.5
    else:
        consistent_metrics = True

    passed = no_crashes and no_runaway and consistent_metrics
    message = (
        "Stable" if passed
        else "Issues: " + ", ".join(
            [] + ([] if no_crashes else ["crashes"]) + ([] if no_runaway else ["runaway"]) + ([] if consistent_metrics else ["high variance"])
        )
    )

    return {
        "passed": passed,
        "no_crashes": no_crashes,
        "no_runaway": no_runaway,
        "consistent_metrics": consistent_metrics,
        "message": message,
    }
