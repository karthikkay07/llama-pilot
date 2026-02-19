from agent import recommend_config

def test_latency_reduction():
    metrics = {
        "latency_sec": 6,
        "tokens_per_sec": 35,
        "ram_used_percent": 70,
        "threads": 10,
        "batch": 32,
        "model": "Q8_0"
    }

    rec = recommend_config(metrics)

    assert rec["batch"] <= 32
