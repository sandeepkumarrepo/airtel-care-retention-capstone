import json
import re

CONTRACT_RULES = {
    "reasoning": {"type": "str", "required": True, "desc": "string (one sentence)"},
    "customer_name": {"type": "str_or_null", "required": True, "desc": "string or null"},
    "product": {"type": "str_or_null", "required": True, "desc": "string or null"},
    "issue_type": {"type": "str", "required": True, "allowed": ["billing", "technical", "cancellation", "other"], "desc": "one of billing, technical, cancellation, other"},
    "urgency": {"type": "str", "required": True, "allowed": ["urgent", "normal", "low"], "desc": "one of urgent, normal, low"},
    "refund_requested": {"type": "bool", "required": True, "desc": "boolean"},
    "amount_inr": {"type": "num_or_null", "required": True, "desc": "number or null"}
}

def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())

def build_prompt(text, feedback=""):
    contract_desc = {k: v["desc"] for k, v in CONTRACT_RULES.items()}
    contract_str = json.dumps(contract_desc, indent=2)
    prompt = f"Write only valid JSON following this contract:{contract_str}"
    if feedback:
        prompt += f"{feedback}"
    prompt += f"MESSAGE: {text}"
    return prompt

def parse(raw):
    raw_strip = raw.strip()
    if not raw_strip.startswith("{") or not raw_strip.endswith("}") or "\n" in raw_strip.split("{")[0]:
        raise ValueError("Must be a clean JSON object without markdown formatting or code fences")
    val = json.loads(raw_strip)
    if not isinstance(val, dict):
        raise ValueError("Parsed JSON must be a dictionary")
    return val

def check(result):
    problems = []
    for key, rules in CONTRACT_RULES.items():
        if key not in result:
            problems.append(f"missing key '{key}'")
            continue
        val = result[key]
        expected_type = rules["type"]
        if expected_type == "str":
            if not isinstance(val, str):
                problems.append(f"key '{key}' must be a string")
            elif "allowed" in rules and val not in rules["allowed"]:
                problems.append(f"key '{key}' value '{val}' is outside allowed values {rules['allowed']}")
        elif expected_type == "str_or_null":
            if val is not None and not isinstance(val, str):
                problems.append(f"key '{key}' must be a string or null")
        elif expected_type == "bool":
            if not isinstance(val, bool):
                problems.append(f"key '{key}' must be a boolean")
        elif expected_type == "num_or_null":
            if val is not None:
                if isinstance(val, bool) or not (isinstance(val, int) or isinstance(val, float)):
                    problems.append(f"key '{key}' must be a number or null")
    return problems