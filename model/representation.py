"""Window encoder and electrode coordinates for WanderEEG."""

import hashlib

from pathlib import Path


ARTIFACTS = {
    "base": ("brain-bzh/reve-base", "33841986f6cc1438d9dcdbca5a2137d60f6007d9"),
    "positions": ("brain-bzh/reve-positions", "befa5b57a455b77cf302daf610c2e9ed8140bace"),
}

SHA256 = {
    "base/LICENSE": "cda77c38a1fcf002009678642608748f221458f83bc5ee3944f1e0c83939cd96",
    "base/config.json": "5b74a19202d1aaa5d1814b26b720e4184cd0047f28a672834d390318eed05945",
    "base/configuration_reve.py": "8abbf691a2de914dccb692aa42b987d20815b52dc0642b0db1fd216df4ccbbfb",
    "base/modeling_reve.py": "207a9c51218d806ab317eabf4eb6d3234eabe887f48e541ef5580c4b9b45359f",
    "base/model.safetensors": "8ecc650619598748286c2457f81f5c6bd12e8bb59db44f7b02af1955c44de8fe",
    "positions/config.json": "8e89acf4d27cf1d24815add8df771e6cf138b68846e60796db57e36f1ec8d6f8",
    "positions/configuration_bank.py": "148ac1c41478be7bfbcd1575d68fcf6d75076da5dfdf9f682e6742612cc88f73",
    "positions/position_bank.py": "26ad5d55fb667da7c80bcc8e8512eb35bca33054a3b3e2bcafe4775543aa1cd0",
    "positions/model.safetensors": "4b793820b9df0998667deb6c8ce2dbb86b38221d5165c1844bc4971941b13f13",
}


def load_window_encoder(channels):
    """Load the pretrained encoder and coordinates in EEG channel order."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel

    root = Path(__file__).resolve().parents[1] / "upstream" / "REVE"
    for name, expected in SHA256.items():
        path = root / name
        if not path.is_file():
            folder, filename = name.split("/")
            repo, revision = ARTIFACTS[folder]
            hf_hub_download(repo, filename, revision=revision, local_dir=path.parent, token=False)
        with path.open("rb") as artifact:
            if hashlib.file_digest(artifact, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {name}")

    options = dict(local_files_only=True, trust_remote_code=True, use_safetensors=True)
    with torch.no_grad():
        model = AutoModel.from_pretrained(root / "base", **options)
        bank = AutoModel.from_pretrained(root / "positions", **options)
        positions = bank(list(channels))
    if positions.shape != (len(channels), 3) or not torch.isfinite(positions).all():
        raise ValueError("Expected three finite coordinates per EEG channel")
    return model.eval().requires_grad_(False), positions
