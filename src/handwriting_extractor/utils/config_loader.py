"""
Configuration management
"""
import yaml
from typing import Dict, Any
from pathlib import Path


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Load field mappings if specified
    if "field_mappings_path" in config:
        mappings_path = Path(config["field_mappings_path"])
        with open(mappings_path, "r", encoding="utf-8") as f:
            field_mappings = yaml.safe_load(f)
        config["field_mappings"] = field_mappings.get("form_schema", {})

    return config


def save_config(config: Dict[str, Any], output_path: str):
    """
    Save configuration to YAML file

    Args:
        config: Configuration dictionary
        output_path: Output file path
    """
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
