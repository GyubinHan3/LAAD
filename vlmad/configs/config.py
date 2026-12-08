"""Configuration management for VLMAD."""

import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from omegaconf import OmegaConf, DictConfig


class Config:
    """Configuration manager for VLMAD."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to configuration file (YAML)
        """
        # Load default config
        default_config_path = Path(__file__).parent / "default_config.yaml"
        self.config = OmegaConf.load(default_config_path)
        
        # Override with user config if provided
        if config_path:
            user_config = OmegaConf.load(config_path)
            self.config = OmegaConf.merge(self.config, user_config)
        
        # Override with environment variables
        self._load_env_vars()
        
    def _load_env_vars(self):
        """Load configuration from environment variables."""
        # Environment variables override config file
        # Format: VLMAD_<SECTION>_<KEY>=value
        for key, value in os.environ.items():
            if key.startswith("VLMAD_"):
                parts = key[6:].lower().split("_", 1)
                if len(parts) == 2:
                    section, param = parts
                    if section in self.config:
                        # Convert value to appropriate type
                        if param in self.config[section]:
                            original_type = type(self.config[section][param])
                            if original_type == bool:
                                value = value.lower() in ('true', '1', 'yes')
                            elif original_type == int:
                                value = int(value)
                            elif original_type == float:
                                value = float(value)
                        self.config[section][param] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value.
        
        Args:
            key: Configuration key (dot notation supported)
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        try:
            return OmegaConf.select(self.config, key)
        except:
            return default
    
    def set(self, key: str, value: Any):
        """
        Set configuration value.
        
        Args:
            key: Configuration key (dot notation supported)
            value: Value to set
        """
        OmegaConf.update(self.config, key, value)
    
    def to_dict(self) -> Dict:
        """Convert configuration to dictionary."""
        return OmegaConf.to_container(self.config, resolve=True)
    
    def save(self, path: str):
        """
        Save configuration to file.
        
        Args:
            path: Path to save configuration
        """
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
    
    def __getattr__(self, name: str) -> Any:
        """Allow attribute-style access to configuration."""
        if name in self.config:
            return self.config[name]
        raise AttributeError(f"Configuration has no attribute '{name}'")
    
    def __repr__(self) -> str:
        """String representation of configuration."""
        return f"Config({self.to_dict()})"


# Global configuration instance
_config = None


def get_config(config_path: Optional[str] = None) -> Config:
    """
    Get global configuration instance.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration instance
    """
    global _config
    if _config is None:
        _config = Config(config_path)
    return _config


def reset_config():
    """Reset global configuration instance."""
    global _config
    _config = None