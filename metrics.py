def build_metrics(latency, tokens_sec, ttft, telemetry):

    return {
        "latency_sec": latency,
        "tokens_per_sec": tokens_sec,
        "ttft_sec": ttft,
        "prompt_processing_sec": ttft,
        "generation_sec": round(latency - ttft, 3),
        "decode_speed": tokens_sec,
        "cpu_percent": telemetry["cpu_percent"],
        "ram_used_percent": telemetry["ram_used_percent"],
    }
