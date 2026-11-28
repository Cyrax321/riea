"""Configuration classes for Retrieval Intelligence Agent (RIA) models."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
from typing import Any


@dataclass
class RIAConfig:
    """Configuration for RIA-Base-307M, RIA-Tiny-140M, and custom test scales."""

    model_name: str = "riea-r1-core"
    backbone_name_or_path: str = "jhu-clsp/mmBERT-base"
    hidden_size: int = 768
    num_hidden_layers: int = 22
    num_attention_heads: int = 12
    intermediate_size: int = 1152
    vocab_size: int = 256000
    max_position_embeddings: int = 8192
    local_attention: int = 128
    global_attn_every_n_layers: int = 3
    global_rope_theta: float = 160000.0
    local_rope_theta: float = 160000.0

    # Pooling & output
    pooling_mode: str = "mean"
    normalize_embeddings: bool = True
    projection_dim: int | None = None

    # Mid-Layer Adaptive Token Compression (ML-ATC)
    use_ml_atc: bool = True
    compression_layer: int = 6
    min_length_threshold: int = 128
    default_compression_ratio: float = 1.0
    min_compression_ratio: float = 0.33
    preserve_first_k: int = 2
    salience_hidden_dim: int = 128
    compression_blend_gamma: float = 0.15

    # Matryoshka Representation Learning (MRL)
    use_matryoshka: bool = True
    matryoshka_dims: list[int] = field(default_factory=lambda: [768, 512, 256, 128])
    matryoshka_weights: list[float] = field(default_factory=lambda: [1.0, 0.8, 0.6, 0.4])

    # Dual-Geometry Teacher Alignment (training-time only)
    use_teacher_projection: bool = False
    teacher_dim: int = 2560

    # Quantization-Aware Training (STE)
    use_int8_qat: bool = True
    use_binary_qat: bool = True
    decorr_weight: float = 0.01

    # Hybrid Lexical (Sparse) Head on pre-compression Layer-6 states
    use_lexical_head: bool = True
    lexical_sparsity_weight: float = 1.0e-4

    def __post_init__(self) -> None:
        if self.projection_dim is None:
            self.projection_dim = self.hidden_size
        if self.compression_layer < 0 or self.compression_layer > self.num_hidden_layers:
            raise ValueError(
                f"compression_layer ({self.compression_layer}) must be in [0, {self.num_hidden_layers}]"
            )
        if not (0.0 < self.min_compression_ratio <= 1.0):
            raise ValueError("min_compression_ratio must be in (0, 1]")
        if len(self.matryoshka_dims) != len(self.matryoshka_weights):
            raise ValueError("matryoshka_dims and matryoshka_weights must have equal length")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_pretrained(self, save_directory: str | Path) -> Path:
        path = Path(save_directory)
        path.mkdir(parents=True, exist_ok=True)
        config_path = path / "ria_config.json"
        config_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return config_path

    @classmethod
    def from_pretrained(cls, load_directory: str | Path) -> "RIAConfig":
        config_path = Path(load_directory) / "ria_config.json"
        data = json.loads(config_path.read_text(encoding="utf-8"))
        return cls(**data)

    @classmethod
    def nano(cls) -> "RIAConfig":
        """Preset for riea-r1-nano (future ultra-lightweight browser/mobile tier)."""
        return cls(
            model_name="riea-r1-nano",
            backbone_name_or_path="",
            hidden_size=384,
            num_hidden_layers=6,
            num_attention_heads=6,
            intermediate_size=768,
            vocab_size=50368,
            max_position_embeddings=2048,
            compression_layer=2,
            pooling_mode="salience_hybrid",
            matryoshka_dims=[384, 256, 128],
            matryoshka_weights=[1.0, 0.7, 0.5],
        )

    @classmethod
    def small(cls) -> "RIAConfig":
        """Preset for riea-r1-small (active Colab T4 & edge variant, mmBERT-small)."""
        return cls(
            model_name="riea-r1-small",
            backbone_name_or_path="jhu-clsp/mmBERT-small",
            hidden_size=384,
            num_hidden_layers=22,
            num_attention_heads=6,
            intermediate_size=1152,
            pooling_mode="salience_hybrid",
            matryoshka_dims=[384, 256, 128],
            matryoshka_weights=[1.0, 0.7, 0.5],
        )

    @classmethod
    def tiny(cls) -> "RIAConfig":
        """Alias for riea-r1-small."""
        return cls.small()

    @classmethod
    def core(cls) -> "RIAConfig":
        """Preset for riea-r1-core (mmBERT-base flagship)."""
        return cls(model_name="riea-r1-core", pooling_mode="salience_hybrid")

    @classmethod
    def base(cls) -> "RIAConfig":
        """Alias for riea-r1-core."""
        return cls.core()

    @classmethod
    def pro(cls) -> "RIAConfig":
        """Preset for riea-r1-pro (future server/enterprise tier)."""
        return cls(
            model_name="riea-r1-pro",
            backbone_name_or_path="EuroBERT/EuroBERT-610m",
            hidden_size=1152,
            num_hidden_layers=26,
            num_attention_heads=18,
            intermediate_size=4096,
            vocab_size=128256,
            max_position_embeddings=32768,
            compression_layer=8,
            pooling_mode="salience_hybrid",
            matryoshka_dims=[1152, 768, 512, 256],
            matryoshka_weights=[1.0, 0.8, 0.6, 0.4],
        )

    @classmethod
    def mini_test(cls) -> "RIAConfig":
        """Lightweight config for fast local unit tests and synthetic training."""
        return cls(
            model_name="RIA-Mini-Test",
            backbone_name_or_path="",
            hidden_size=64,
            num_hidden_layers=8,
            num_attention_heads=4,
            intermediate_size=128,
            vocab_size=1024,
            max_position_embeddings=512,
            local_attention=32,
            global_attn_every_n_layers=3,
            compression_layer=3,
            min_length_threshold=16,
            salience_hidden_dim=32,
            matryoshka_dims=[64, 32, 16],
            matryoshka_weights=[1.0, 0.8, 0.6],
            use_teacher_projection=True,
            teacher_dim=128,
        )
