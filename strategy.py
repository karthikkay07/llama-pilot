def get_weights(mode):

    if mode == "latency":
        return {"throughput": 1.0, "latency": 2.0, "memory": 0.5}

    elif mode == "throughput":
        return {"throughput": 2.0, "latency": 0.5, "memory": 0.5}

    elif mode == "memory":
        return {"throughput": 1.0, "latency": 0.5, "memory": 2.0}

    return {"throughput": 1.0, "latency": 1.0, "memory": 1.0}
