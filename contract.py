import json

CONTRACT = {
    "reasoning": {"type": "string"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    lines = ["Write only valid JSON following this contract", json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)              # feedback goes BEFORE the MESSAGE line
    lines.append("MESSAGE: " + text)        # MESSAGE: must stay the last line
    return "\n".join(lines)


def parse(raw):
    """Strict: no repairing. A reply wrapped in a code fence is a parse failure."""
    result = json.loads(raw)                # raises ValueError (JSONDecodeError) on bad JSON
    if not isinstance(result, dict):
        raise ValueError("reply is not a JSON object")
    return result


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return False


def check(result):
    """Return the list of problems; an empty list means the reply is valid."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None:
            if not rule.get("nullable"):
                problems.append("%s must not be null" % key)
            continue
        if not _type_ok(value, rule["type"]):
            problems.append("%s must be a %s" % (key, rule["type"]))
            continue
        if "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, rule["allowed"]))
    return problems