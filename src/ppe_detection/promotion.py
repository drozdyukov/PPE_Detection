"""Quality checks for a locally evaluated PPE candidate."""

import math
import tomllib
from pathlib import Path

from ppe_detection.config import CLASSES


def read_gate(path: Path) -> dict:
    with path.open("rb") as file:
        gate = tomllib.load(file)
    if gate["schema_version"] != 1 or gate["evaluation_split"] != "val":
        raise ValueError("Ожидается конфигурация допуска версии 1 для выборки val.")
    size = gate["image_size"]
    if type(size) is not int or size < 32 or size % 32:
        raise ValueError("Размер входа в правилах допуска должен быть кратным 32.")
    limits = [
        gate["first_model"]["min_map50_95"],
        gate["first_model"]["min_ap50_95_each_class"],
        gate["replacement"]["min_map50_95_gain"],
        gate["replacement"]["max_ap50_95_drop_each_class"],
    ]
    if any(not 0 <= limit <= 1 for limit in limits) or not (
        math.isfinite(gate["max_p95_ms"]) and gate["max_p95_ms"] > 0
    ):
        raise ValueError("Недопустимые пороги качества или задержки.")
    return gate


def reject_reasons(candidate: dict, incumbent: dict | None, gate: dict) -> list[str]:
    reasons = []
    score = candidate["overall"]["map50_95"]
    by_class = candidate["classes"]
    if candidate["latency"]["p95_ms"] > gate["max_p95_ms"]:
        reasons.append(f"P95 выше {gate['max_p95_ms']:g} мс.")
    if incumbent is None:
        first = gate["first_model"]
        if score < first["min_map50_95"]:
            reasons.append(f"Общий mAP ниже {first['min_map50_95']:g}.")
        reasons.extend(
            f"{name}: AP ниже {first['min_ap50_95_each_class']:g}."
            for name in CLASSES
            if by_class[name]["ap50_95"] < first["min_ap50_95_each_class"]
        )
    else:
        replacement = gate["replacement"]
        for field in ("manifest_sha256", "data_yaml_sha256", "split", "image_size", "images"):
            if candidate[field] != incumbent[field]:
                raise ValueError(
                    "Модели оценены на разных версиях данных или с разным размером входа."
                )
        if score - incumbent["overall"]["map50_95"] < replacement["min_map50_95_gain"] - 1e-12:
            reasons.append(f"Прирост общего mAP меньше {replacement['min_map50_95_gain']:g}.")
        reasons.extend(
            f"{name}: AP упал больше чем на {replacement['max_ap50_95_drop_each_class']:g}."
            for name in CLASSES
            if incumbent["classes"][name]["ap50_95"] - by_class[name]["ap50_95"]
            > replacement["max_ap50_95_drop_each_class"] + 1e-12
        )
    return reasons
