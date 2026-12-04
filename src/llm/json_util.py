import json
import re

_OBJ = re.compile(r"\{.*\}", re.S)


def parse_json_obj(text):
    """First {...} in an LLM response as a dict, or None."""
    m = _OBJ.search(text)
    try:
        obj = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None
