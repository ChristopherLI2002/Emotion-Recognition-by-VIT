"""Upload trained emotion ViT models to the Hugging Face Hub.

Requires a write token:
  1. Create one at https://huggingface.co/settings/tokens (Write access)
  2. Set HF_TOKEN in the environment, or: hf auth login

Usage:
  python upload_to_hub.py
  python upload_to_hub.py --username your-hf-username
"""
import argparse
import os

from huggingface_hub import HfApi, login, whoami
from transformers import ViTForImageClassification, ViTImageProcessor


MODELS = [
    {
        "local_dir": "vit-emotion-model",
        "repo_name": "vit-fer2013-emotion",
        "private": False,
    },
    {
        "local_dir": "vit-emotion-ckplus-model",
        "repo_name": "vit-ckplus-emotion",
        "private": False,
    },
]


def resolve_username(cli_username: str | None) -> str:
    if cli_username:
        return cli_username
    info = whoami()
    return info["name"]


def upload_one(api: HfApi, username: str, local_dir: str, repo_name: str, private: bool):
    repo_id = f"{username}/{repo_name}"
    print(f"\n=== Uploading {local_dir} -> {repo_id} ===")

    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)

    # Push via transformers so config / processor / weights are Hub-compatible
    model = ViTForImageClassification.from_pretrained(local_dir)
    processor = ViTImageProcessor.from_pretrained(local_dir)
    model.push_to_hub(repo_id)
    processor.push_to_hub(repo_id)

    # Upload model card if present
    readme = os.path.join(local_dir, "README.md")
    if os.path.isfile(readme):
        with open(readme, encoding="utf-8") as f:
            card = f.read().replace("YOUR_USERNAME", username)
        api.upload_file(
            path_or_fileobj=card.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
        )

    print(f"Done: https://huggingface.co/{repo_id}")
    return repo_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", default=None, help="HF username (default: from token)")
    parser.add_argument("--token", default=None, help="HF write token (or set HF_TOKEN)")
    args = parser.parse_args()

    token = args.token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        login(token=token, add_to_git_credential=False)
    else:
        try:
            whoami()
        except Exception as e:
            raise SystemExit(
                "Not logged in. Create a Write token at https://huggingface.co/settings/tokens "
                "then run:\n  $env:HF_TOKEN='hf_...'\n  python upload_to_hub.py\n"
                f"({e})"
            ) from e

    username = resolve_username(args.username)
    api = HfApi()
    print(f"Logged in as: {username}")

    urls = []
    for m in MODELS:
        urls.append(upload_one(api, username, m["local_dir"], m["repo_name"], m["private"]))

    print("\nPublic model URLs:")
    for u in urls:
        print(f"  https://huggingface.co/{u}")


if __name__ == "__main__":
    main()
