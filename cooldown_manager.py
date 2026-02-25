import time

LAST_SWITCH_TIME = 0
COOLDOWN_SEC = 20


def can_switch():
    """Return True if enough time has passed since last switch (avoids flip-flopping)."""
    global LAST_SWITCH_TIME
    return time.time() - LAST_SWITCH_TIME > COOLDOWN_SEC


def record_switch():
    """Record that a backend switch just occurred."""
    global LAST_SWITCH_TIME
    LAST_SWITCH_TIME = time.time()


def cooldown_remaining():
    """Return seconds remaining in cooldown, or 0 if can_switch()."""
    global LAST_SWITCH_TIME
    elapsed = time.time() - LAST_SWITCH_TIME
    return max(0, COOLDOWN_SEC - elapsed)
