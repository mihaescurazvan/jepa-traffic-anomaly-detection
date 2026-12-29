"""The frozen models that predict the future, chosen by the settings of an experiment."""


def load_frozen(cfg):
    if cfg["model"] == "vjepa2":
        from tad.models.vjepa2 import load_vjepa2
        return load_vjepa2(cfg["checkpoint"], cfg["context"])
    if cfg["model"] == "vjepa21":
        from tad.models.vjepa21 import load_vjepa21
        return load_vjepa21(cfg["checkpoint"])
    if cfg["model"] == "videomae":
        from tad.models.videomae import load_videomae
        return load_videomae(cfg["checkpoint"], cfg["power"])
    raise ValueError(cfg["model"])
