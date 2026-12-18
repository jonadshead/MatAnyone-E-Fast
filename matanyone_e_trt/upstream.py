"""Fetch the official MatAnyone-E code and checkpoint at pinned versions, and load the model.

Nothing from upstream is vendored in this repository: the code is cloned and the weights are
downloaded on the user's machine, so both stay under their own licence (NTU S-Lab License 1.0).
"""
import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_DIR = REPO_ROOT / "third_party" / "MatAnyone-E"
CHECKPOINT = REPO_ROOT / "checkpoints" / "matanyone_e.pth"

UPSTREAM_URL = "https://github.com/Shuyun-Wang/MatAnyone-E.git"
# The export wrappers re-implement upstream's inference loop, so they are tied to one commit.
UPSTREAM_COMMIT = "bcd5975be148c56fbc979fe81884546c3cc9ecc7"
CHECKPOINT_URL = "https://github.com/Shuyun-Wang/MatAnyone-E/releases/download/v1.0.0/matanyone_e.pth"
CHECKPOINT_SHA256 = "196faa531f16065e1033e2a1b68996cbda10e9543f891e870d77b0d3a7055c8f"


def _git(*args: str, cwd: Path = None) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        raise RuntimeError("git was not found on the PATH; it is needed to fetch the official MatAnyone-E code "
                           f"({UPSTREAM_URL}).") from None
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{error.stderr.strip()}") from None


def ensure_upstream(path: Path = UPSTREAM_DIR, commit: str = UPSTREAM_COMMIT) -> Path:
    """Clone upstream if missing and check out the pinned commit."""
    if not (path / ".git").is_dir():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Cloning {UPSTREAM_URL} -> {path}")
        _git("clone", "--quiet", UPSTREAM_URL, str(path))
    if _git("rev-parse", "HEAD", cwd=path) != commit:
        print(f"Checking out upstream commit {commit[:10]}")
        try:
            _git("checkout", "--quiet", commit, cwd=path)
        except RuntimeError:  # the commit is newer than this clone
            _git("fetch", "--quiet", "origin", cwd=path)
            _git("checkout", "--quiet", commit, cwd=path)
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_checkpoint(path: Path = CHECKPOINT) -> Path:
    """Download the official checkpoint if missing and verify its hash."""
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {CHECKPOINT_URL} -> {path}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(CHECKPOINT_URL, tmp)
        tmp.replace(path)
    got = sha256(path)
    if got != CHECKPOINT_SHA256:
        raise RuntimeError(f"{path} has sha256 {got}, expected {CHECKPOINT_SHA256}. "
                           "Delete it and re-run, or pass your own checkpoint explicitly.")
    return path


def add_to_path(path: Path = UPSTREAM_DIR) -> None:
    if not (path / "matanyone_e").is_dir():
        raise FileNotFoundError(f"Upstream code not found at {path}. Run: python -m matanyone_e_trt.setup")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def load_config(upstream: Path = UPSTREAM_DIR):
    """Upstream's eval config, composed without hydra's global state."""
    from omegaconf import OmegaConf
    cfg_dir = upstream / "matanyone_e" / "config"
    cfg = OmegaConf.load(cfg_dir / "eval_matanyone_config.yaml")
    for key in ("defaults", "hydra"):
        cfg.pop(key, None)
    cfg.model = OmegaConf.load(cfg_dir / "model" / "base.yaml")
    # The checkpoint overwrites every backbone weight, so skip the ImageNet downloads.
    cfg.model.pretrained_resnet = False
    return cfg


def load_model(checkpoint: Path = CHECKPOINT, device="cpu", upstream: Path = UPSTREAM_DIR):
    """Returns the official MatAnyoneE module in eval mode with the checkpoint loaded."""
    import torch
    add_to_path(upstream)
    from matanyone_e.model.matanyone_e import MatAnyoneE
    cfg = load_config(upstream)
    cfg.weights = str(checkpoint)
    model = MatAnyoneE(cfg, single_object=True).eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device)
