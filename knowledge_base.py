bad_configs = []


def remember_bad_config(cfg):
    bad_configs.append((cfg["threads"], cfg["batch"]))


def is_bad_config(cfg):
    return (cfg["threads"], cfg["batch"]) in bad_configs
