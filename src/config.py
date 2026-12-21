from pathlib import Path
from typing import Any, Dict
import ast


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML config file with a lightweight fallback parser if PyYAML is absent."""
    text = Path(path).read_text()
    try:
        import yaml
        return yaml.safe_load(text)
    except ImportError:
        cfg: Dict[str, Any] = {}
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, val = line.split(":", 1)
            key, val = key.strip(), val.strip()
            try:
                cfg[key] = ast.literal_eval(val)
            except (ValueError, SyntaxError):
                cfg[key] = val.strip('"').strip("'")
        return cfg
