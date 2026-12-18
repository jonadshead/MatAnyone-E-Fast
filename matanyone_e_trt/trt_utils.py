"""TensorRT import helper and the logger the project gives to TensorRT."""
import os
import sys
from pathlib import Path


_dll_folders = None  # the folders added to the DLL search path, once per process


def import_tensorrt():
    """Imports tensorrt, adding a zip-install's DLL folder on Windows if TENSORRT_DIR is set.

    The PyPI wheels (`pip install tensorrt-cu12==10.16.1.11`) bundle their libraries and need nothing.
    """
    global _dll_folders
    if _dll_folders is None:
        # Once: every call of os.add_dll_directory makes the process's search path longer, and this
        # function is called for every engine that is built or timed. A conversion with two rounds
        # reached Windows' limit after an hour ("WinError 206: the filename or extension is too long").
        _dll_folders = []
        root = os.environ.get("TENSORRT_DIR")
        if root and hasattr(os, "add_dll_directory"):
            for sub in ("lib", "bin"):
                if (Path(root) / sub).is_dir():
                    _dll_folders.append(os.add_dll_directory(str(Path(root) / sub)))
    import torch  # noqa: F401  (loads the CUDA runtime libraries TensorRT also needs)
    import tensorrt as trt
    return trt


# Messages TensorRT reports as errors or warnings although nothing is wrong. They are counted
# instead of printed (`get_logger().summary()` tells how many there were).
#   - "Skipping tactic ... setupProxyGraph": while timing, the builder tries implementations that do
#     not apply to a layer and moves on to the next one; a level 5 build logs hundreds of these.
#   - "logger passed into ...": a second builder or runtime in the same process.
#   - "[l2tc] ... stop fuse": the optimiser found no cheaper way to merge a group of layers.
#   - "Attribute ... not found in plugin node": the plugin's layers have optional attributes, and
#     the parser mentions every one that a node leaves out.
HARMLESS = ("Skipping tactic", "logger passed into", "[l2tc]", "not found in plugin node")
# One of the builder's ways of compiling a network (see build.StrategyWatch) does not apply to
# it; the builder goes on with the others. Reported in one line instead of TensorRT's three.
_STRATEGY_FAILED = "Engine generation failed with backend strategy"

_logger = None


def get_logger(verbose: bool = False):
    """The one TensorRT logger of this process (TensorRT keeps the first logger it is given)."""
    global _logger
    trt = import_tensorrt()
    if _logger is None:
        class Logger(trt.ILogger):
            def __init__(self):
                trt.ILogger.__init__(self)
                self.min_severity = trt.ILogger.Severity.WARNING
                self.skipped = 0
                self.listener = None  # called with every message, shown or not (see build.StrategyWatch)

            def log(self, severity, message):
                if self.listener is not None:
                    self.listener(message)
                if severity > self.min_severity:
                    return
                if self.min_severity != trt.ILogger.Severity.VERBOSE:
                    if any(text in message for text in HARMLESS):
                        self.skipped += 1
                        return
                    if _STRATEGY_FAILED in message:
                        number = message.split(_STRATEGY_FAILED, 1)[1].strip().split(".")[0]
                        print(f"  (TensorRT cannot compile this network with its strategy {number}; it uses the others)",
                              flush=True)
                        return
                label = {trt.ILogger.Severity.INTERNAL_ERROR: "internal error", trt.ILogger.Severity.ERROR: "error",
                         trt.ILogger.Severity.WARNING: "warning", trt.ILogger.Severity.INFO: "info"}.get(severity, "verbose")
                print(f"[TensorRT {label}] {message}", file=sys.stderr, flush=True)

            def summary(self) -> str:
                """One line about the messages left out since the last call ('' if there were none)."""
                count, self.skipped = self.skipped, 0
                return f"{count} routine TensorRT messages not shown" if count else ""

        _logger = Logger()
    _logger.min_severity = trt.ILogger.Severity.VERBOSE if verbose else trt.ILogger.Severity.WARNING
    return _logger
