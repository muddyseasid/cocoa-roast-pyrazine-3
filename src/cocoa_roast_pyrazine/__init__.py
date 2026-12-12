"""Cocoa nibs alkalization and roasting pyrazine retention alignment engine."""

from cocoa_roast_pyrazine.cli import main as cli_main
from cocoa_roast_pyrazine.http_api import (
    CocoaHttpDispatcher,
    create_http_server,
)
from cocoa_roast_pyrazine.pipeline import (
    CocoaPipelineConfig,
    CocoaPyrazinePipeline,
    load_default_config,
)

__version__ = "1.0.0"

__all__ = [
    "CocoaHttpDispatcher",
    "CocoaPipelineConfig",
    "CocoaPyrazinePipeline",
    "__version__",
    "cli_main",
    "create_http_server",
    "load_default_config",
]
