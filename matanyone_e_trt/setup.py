"""Fetch the pinned upstream code and checkpoint: python -m matanyone_e_trt.setup"""
from matanyone_e_trt import upstream


def main() -> None:
    path = upstream.ensure_upstream()
    ckpt = upstream.ensure_checkpoint()
    print(f"Upstream code: {path} @ {upstream.UPSTREAM_COMMIT[:10]}")
    print(f"Checkpoint:    {ckpt} (sha256 verified)")


if __name__ == "__main__":
    main()
