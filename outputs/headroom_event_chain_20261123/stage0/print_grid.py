import json
from pathlib import Path

d = json.loads(Path(__file__).with_name("baseline.json").read_text(encoding="utf-8"))
for r in d["prediction_grid"]:
    print(f"p_b={r['p_b']:.1f} q={r['q']:.2f} rho_succ={r['rho_success_pred']:.3f} "
          f"rho_L={r['rho_event_pred']:.3f} dRho={r['delta_rho_upper_pred']:+.3f}")
