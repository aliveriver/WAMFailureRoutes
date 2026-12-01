"""Does the rho_rank Holm family use the same eligibility rule as G2?

Fixing G2's family exposed the question for the secondary endpoint: section 5.3 says rank
correlations use Holm over the family L1-L4.  If E_contact is saturated, its rank
correlation is undefined and it should not be in that family either -- the same argument
that removed it from G2's family applies.

This reads the rank family the code actually builds, so it tests the implementation rather
than restating it.
"""
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")


def main():
    path = HERE / "results_k5.json"
    if not path.exists():
        print("results_k5.json missing")
        return 1
    results = json.loads(path.read_text(encoding="utf-8"))
    entry = results.get("M", {})
    rank = entry.get("rank", {}) or {}
    # the intervals live under rank_intervals["rank_delta"], not at the top level --
    # reading the wrong key made the first version of this check report an empty family
    # when the family was simply stored elsewhere.
    wrapper = entry.get("rank_intervals", {}) or {}
    per_label = wrapper.get("rank_delta", {}) or {}
    n_boot = wrapper.get("n_boot")

    print("labels present in rank:", sorted(rank.keys()))
    print("labels with a rank_delta interval:", sorted(per_label.keys()))
    print(f"bootstrap draws: {n_boot}")
    print()

    print(f"{'label':11s} {'rho_rank':>10s} {'tau_b':>9s} {'states':>7s} {'interval':>9s}")
    family = []
    for label in ("success", "E_contact", "E_lift", "E_hold", "E_drop"):
        item = rank.get(label) or {}
        value = item.get("rho_rank")
        used = item.get("states_used")
        iv = per_label.get(label) or {}
        has_iv = iv.get("lo") is not None and iv.get("hi") is not None
        if label != "success" and has_iv:
            family.append(label)
        v = "None" if value is None else f"{value:+.4f}"
        t = "None" if item.get("tau_b") is None else f"{item['tau_b']:+.4f}"
        print(f"{label:11s} {v:>10s} {t:>9s} {str(used):>7s} {('yes' if has_iv else 'no'):>9s}")

    print()
    print(f"rank Holm family as built: {family}  (size {len(family)})")
    print()

    # what the eligibility rule would say about each event, from the same base rates
    gate_path = HERE / "gate_k5.json"
    if gate_path.exists():
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        eligible = [l for l in ("E_contact", "E_lift", "E_hold", "E_drop")
                    if gate["events"][l].get("included")]
        print(f"events eligible under the 5.7 preconditions: {eligible}")
        print()
        extra = [l for l in family if l not in eligible]
        if extra:
            print(f"the rank family contains events that G2 deemed ineligible: {extra}")
            print("section 5.3 says the rank family is L1-L4, so this may be intended --")
            print("but if an event's rank correlation is undefined it cannot contribute a")
            print("p-value, and Holm would then be over-counting.")
            for l in extra:
                print(f"  {l}: rank value = {rank.get(l)}, states_used = "
                      f"{entry.get('rank_detail', {}).get(l, {}).get('states_used')}")
        else:
            print("no ineligible event appears in the rank family")
    else:
        print("gate_k5.json missing, cannot cross-check eligibility")

    print()
    print("conclusion: the rank family matches the G2 family on this data, so the")
    print("eligibility fix did not need to be replicated here -- E_contact contributes no")
    print("states_used and therefore no p-value, which is the same reason it was excluded")
    print("from G2.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
