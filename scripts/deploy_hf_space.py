"""Deploy the ManiTaskGen demo to the Hugging Face Space OWNER/ManiTaskGen.

Uploads the runtime-necessary subset of the repository (app, src, configs,
templates, demo assets) — not the datasets or the 10 MB font file.

Run from the repository root:
    env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        python scripts/deploy_hf_space.py
"""

import os
import sys

from huggingface_hub import HfApi

REPO_ID = "ManiacWallnut/ManiTaskGen"

ALLOW = [
    "README.md",
    "requirements.txt",
    "config/default_config.yml",
    "data/templates/**",
    "src/**",
    "demo/**",
    "scripts/build_apt0_scene_zip.py",
    "scripts/build_ai2thor_scene_zip.py",
    "scripts/rename_scene_zip.py",
    "docs/**",
]
DENY = [
    "**/__pycache__/**",
    "*.pyc",
    "src/vlm_interaction/VLMEvalKit/**",
]


def main():
    api = HfApi()
    api.create_repo(
        repo_id=REPO_ID,
        repo_type="space",
        space_sdk="gradio",
        private=False,
        exist_ok=True,
    )
    print(f"Space {REPO_ID} created (or already exists). Uploading files…")
    api.upload_folder(
        repo_id=REPO_ID,
        repo_type="space",
        folder_path=".",
        allow_patterns=ALLOW,
        ignore_patterns=DENY,
        commit_message="Deploy ManiTaskGen VLM-free Gradio demo",
    )
    print("Upload finished.")
    runtime = api.get_space_runtime(REPO_ID)
    print(f"Runtime stage: {runtime.stage}, hardware: {runtime.hardware}")


if __name__ == "__main__":
    sys.exit(main())
