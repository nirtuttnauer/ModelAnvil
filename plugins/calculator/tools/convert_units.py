FACTORS = {
    "length": {"mm": 0.001, "cm": 0.01, "m": 1, "km": 1000, "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344},
    "mass": {"mg": 1e-6, "g": 0.001, "kg": 1, "t": 1000, "oz": 0.028349523125, "lb": 0.45359237},
    "data": {"B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12, "KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3, "TiB": 1024 ** 4},
    "time": {"ms": 0.001, "s": 1, "min": 60, "h": 3600, "d": 86400, "wk": 604800},
}
TEMPERATURE = {"C": (1, 0), "F": (5 / 9, -32 * 5 / 9), "K": (1, -273.15)}


def run(args):
    value, source, target = args["value"], args["from_unit"].strip(), args["to_unit"].strip()
    if source in TEMPERATURE and target in TEMPERATURE:
        scale, offset = TEMPERATURE[source]
        celsius = value * scale + offset
        back_scale, back_offset = TEMPERATURE[target]
        result = (celsius - back_offset) / back_scale
        return {"value": value, "from": source, "to": target, "result": round(result, 6)}
    for family, table in FACTORS.items():
        if source in table and target in table:
            return {"value": value, "from": source, "to": target, "kind": family, "result": round(value * table[source] / table[target], 9)}
    return {"error": f"Cannot convert {source} to {target}. Use units from the same family: "
                     + "; ".join(f"{k}: {', '.join(v)}" for k, v in FACTORS.items()) + "; temperature: C, F, K"}
