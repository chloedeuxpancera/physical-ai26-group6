"""Turn an act_aux / act_gw checkpoint into a plain ACT checkpoint (extra heads/fields dropped) that stock LeRobot can load.

usage: python scripts/training/export_to_act.py <checkpoint>/pretrained_model <out_dir>
"""

import json
import shutil
import sys
from pathlib import Path

from safetensors.torch import load_file, save_file

EXTRA = ("aux_", "gw_")
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)

for f in src.iterdir():
    if f.name not in ("config.json", "model.safetensors", "train_config.json"):
        shutil.copy2(f, dst / f.name)

def to_act(cfg):
    assert cfg["type"] in ("act_aux", "act_gw"), cfg["type"]
    cfg["type"] = "act"
    for k in [k for k in cfg if k.startswith(EXTRA)]:
        del cfg[k]
    return cfg


cfg = to_act(json.loads((src / "config.json").read_text()))
(dst / "config.json").write_text(json.dumps(cfg, indent=4))
if (src / "train_config.json").exists():
    tcfg = json.loads((src / "train_config.json").read_text())
    tcfg["policy"] = to_act(tcfg["policy"])
    (dst / "train_config.json").write_text(json.dumps(tcfg, indent=4))

sd = load_file(src / "model.safetensors")
dropped = [k for k in sd if k.startswith(EXTRA)]
save_file({k: v for k, v in sd.items() if not k.startswith(EXTRA)}, dst / "model.safetensors")
print(f"dropped {len(dropped)} extra tensors -> {dst}")
