
import glob, os, sys, json
sys.path.insert(0,"src")
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase
for c in sorted(glob.glob("configs/*.json")):
    cfg=load_config(c); lad=cfg.raw["build"]["ladder"]["mlp_prune"]
    print(f"{os.path.basename(c):22s} {cfg.build_hash[:12]}  rungs={lad['rungs']}  min_kept={lad['min_kept_channels']}")
for d in sorted(glob.glob("outputs/databases/*")):
    if not os.path.isdir(d): continue
    try:
        db=HybridDatabase(d)
        print(f"{os.path.basename(d):22s} {db.build_hash[:12]}  modules={len(db.module_names()) if hasattr(db,'module_names') else '?'}")
    except Exception as e: print(f"{os.path.basename(d):22s} REJECTED: {e}")
