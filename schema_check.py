import pandas as pd
import numpy as np

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

def safe_int(val):
    try:
        return int(float(val))
    except:
        return None

def safe_float(val):
    try:
        return float(val)
    except:
        return None

def validate_record(record, schema):
    violations = []
    for field, rules in schema.items():
        val = record.get(field)

        # Required check
        if val is None or str(val).strip() in ["", "NA", "null", "None", "NaN"]:
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        # Type check
        val_str = str(val).strip()
        t = rules.get("type")
        parsed_val = None
        if t == "int":
            parsed_val = safe_int(val_str)
            if parsed_val is None:
                violations.append((field, "type"))
                continue
        elif t == "float":
            parsed_val = safe_float(val_str)
            if parsed_val is None:
                violations.append((field, "type"))
                continue
        else:
            parsed_val = val_str

        # Min/Max/Allowed checks
        if "min" in rules:
            if parsed_val < rules["min"]:
                violations.append((field, "min"))
        if "max" in rules:
            if parsed_val > rules["max"]:
                violations.append((field, "max"))
        if "allowed" in rules:
            if parsed_val not in rules["allowed"]:
                violations.append((field, "allowed"))

    return violations
