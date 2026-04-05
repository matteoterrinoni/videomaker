"""Project-level configuration and settings."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class AIProvider(str, Enum):
    CLAUDE_CODE = "claude-code"  # Uses Claude Pro/Max via CLI — no API key needed
    CLAUDE = "claude"            # Anthropic API
    OPENAI = "openai"
    GEMINI = "gemini"


class AIProviderConfig(BaseModel):
    provider: AIProvider = AIProvider.CLAUDE_CODE  # default: uses your Claude subscription
    api_key: str = ""
    model: str = ""
    # Cost optimization
    batch_size: int = 6  # keyframes per grid image for batch enrichment
    concurrency: int = 3  # max parallel API calls

    def default_model(self) -> str:
        if self.model:
            return self.model
        defaults = {
            AIProvider.CLAUDE_CODE: "",  # uses whatever model Claude Code is configured with
            AIProvider.CLAUDE: "claude-sonnet-4-20250514",
            AIProvider.OPENAI: "gpt-4o",
            AIProvider.GEMINI: "gemini-2.5-flash",
        }
        return defaults[self.provider]


class ProxySettings(BaseModel):
    resolution: str = "1280x720"
    codec: str = "libx264"
    crf: int = 28
    format: str = "mp4"


class AppSettings(BaseSettings):
    data_dir: Path = Path.home() / ".videomaker"
    proxy: ProxySettings = ProxySettings()
    ai: AIProviderConfig = AIProviderConfig()
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "openai"
    scene_threshold: float = 27.0

    model_config = {"env_prefix": "VIDEOMAKER_"}


class ProjectConfig(BaseModel):
    """Per-project configuration stored alongside footage."""

    name: str
    footage_dir: Path
    reference_video: Path | None = None
    audio_tracks: list[Path] = Field(default_factory=list)
    proxy_dir: Path = Path("proxies")
    db_path: Path = Path("videomaker.db")
    vector_dir: Path = Path("vectors")

    @classmethod
    def load(cls, project_dir: Path) -> ProjectConfig:
        config_path = project_dir / "videomaker.json"
        if not config_path.exists():
            raise FileNotFoundError(f"No videomaker.json found in {project_dir}")
        data = json.loads(config_path.read_text())
        return cls(**data)

    def save(self, project_dir: Path) -> None:
        config_path = project_dir / "videomaker.json"
        data = self.model_dump(mode="json")
        config_path.write_text(json.dumps(data, indent=2, default=str))

    def resolve_paths(self, project_dir: Path) -> None:
        """Make relative paths absolute against project dir."""
        self.proxy_dir = project_dir / self.proxy_dir
        self.db_path = project_dir / self.db_path
        self.vector_dir = project_dir / self.vector_dir
