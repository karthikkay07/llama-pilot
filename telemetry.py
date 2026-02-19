from system_monitor import get_cpu_metrics, get_ram_metrics, get_gpu_metrics


def collect_telemetry():

    cpu = get_cpu_metrics()
    ram = get_ram_metrics()
    gpu = get_gpu_metrics()

    return {
        **cpu,
        **ram,
        "gpu": gpu
    }
