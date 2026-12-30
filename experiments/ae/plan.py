"""Which experiments belong to which GPU, in the order in which they run"""
from . import driving, gaming, gaming_a800, gaming_quotas_a800, micro, simulation, simulation_a800, vr

GPUS = {"rtx4090": "RTX 4090", "a800": "A800", "orin": "Orin"}
EXPERIMENTS = {
    "rtx4090": {"micro": micro, "simulation": simulation, "gaming": gaming, "vr": vr},
    "a800": {"simulation": simulation_a800, "gaming": gaming_a800, "gaming-quotas": gaming_quotas_a800},
    "orin": {"driving": driving},
}
