"""Download the public CPU generator at its immutable revision before offline use."""
import argparse
from pathlib import Path
import json

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--models-dir",type=Path,default=Path("models/hf"))
    args=p.parse_args()
    from huggingface_hub import snapshot_download
    cfg=json.loads(Path(__file__).with_name("configs").joinpath("model_revisions.json").read_text(encoding="utf8"))["cpu_selector"]
    print(snapshot_download(cfg["name"],revision=cfg["revision"],cache_dir=args.models_dir,
                            allow_patterns=["*.json","*.safetensors","merges.txt"]))
if __name__=="__main__": main()
