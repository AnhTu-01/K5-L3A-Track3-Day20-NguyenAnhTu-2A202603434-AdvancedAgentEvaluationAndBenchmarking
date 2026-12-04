"""In hội thoại của các trajectory calibration để đọc tay. Dùng: python scripts/show_traj.py traj_027 traj_005"""
import sys as _s, pathlib as _p
_s.path.insert(0, str(_p.Path(__file__).resolve().parents[1]))
import sys
from lab20.common import CALIBRATION, read_jsonl

by_id = {t["trajectory_id"]: t for t in read_jsonl(CALIBRATION / "retail_60_trajectories.jsonl")}
for tid in sys.argv[1:]:
    t = by_id[tid]
    print("=" * 90)
    print(tid, t["task_id"], "raw_status:", t["raw_status"], "| legacy reward:", t["checker"]["reward"],
          "| termination:", t["termination_reason"])
    for m in t["messages"]:
        if m["role"] == "tool":
            print(f"  [tool:{m['name']}] {str(m['content'])[:300]}")
        else:
            calls = "".join(f" -> CALL {c['name']}({c['arguments']})" for c in m.get("tool_calls", []))
            print(f"{m['role'].upper():9}: {m['content']}{calls}")
