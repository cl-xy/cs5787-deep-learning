"""Plain settings objects passed from the notebooks into the pipeline functions."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class MetricSettings:
    """Evaluation settings (the notebooks' METRIC SETTINGS cell)."""
    imagenette_source_root: Path
    imagenette_prepared_root: Path
    fid_real_images_per_class: int = 500
    use_imagenette_reference: bool = True
    fid_reference_dir: Optional[Path] = None  # Filled from the evaluated run when None.
    fid_reference_description: Optional[str] = None
    tpips_factors: tuple = ()  # No TPIPS package/weights are loaded with the default.
    fid_device: str = "cpu"
    tpips_device: str = "cpu"


@dataclass(frozen=True)
class PairingSettings:
    """Everything the pairing experiments used to read from notebook globals.

    run_args: namespace with output, repo, protocol, device, checkpoint and keep_checkpoints.
    mode: 'damped' or 'pruned' for the single-mode notebooks; unused by the combined notebook.
    shared_design: optional design.json written by a teammate, to reuse their block selection.
    """
    run_args: Any
    metrics: MetricSettings
    mode: Optional[str] = None
    shared_design: Optional[Path] = None
