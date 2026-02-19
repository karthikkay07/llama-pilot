def detect_degradation(baseline_tokens_sec, current_tokens_sec, threshold=0.15):
    """
    Returns True if current throughput dropped by more than threshold (e.g. 15%)
    compared to baseline. Handles None metrics.
    """
    if baseline_tokens_sec is None or current_tokens_sec is None:
        return False
    if baseline_tokens_sec <= 0:
        return False
    drop = (baseline_tokens_sec - current_tokens_sec) / baseline_tokens_sec
    return drop > threshold
