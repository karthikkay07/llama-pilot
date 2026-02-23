def map_workload_to_mode(workload):

    if workload == "latency_sensitive":
        return "latency"

    elif workload == "throughput_sensitive":
        return "throughput"

    return "balanced"
