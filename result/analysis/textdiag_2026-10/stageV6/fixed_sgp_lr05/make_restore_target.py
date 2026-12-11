"""Fix the restoration target BEFORE any further probe or decoder call (amendment r3; decision_sgp_missing_order_20261105): primary order from the existing hash-6 probe; scene, condition and action orders from the existing hash-0 probe.
An ESTIMATED restoration target from axis-wise observations, not proof of the historical full vocabulary order. Asserts equal membership on every axis and equal condition / action order across hash 0, 1, 6."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "out", "diag"); P = {h: json.load(open(os.path.join(D, f"vocab_probe_hs{h}.json")))["axes"] for h in (0, 1, 6)}
AX = list(P[0]); assert AX == ["C_primary_object", "C_condition", "C_action", "C_scene_type"], AX
for ax in AX:
    assert len({P[h][ax]["membership_sha256"] for h in P}) == 1, ax
for ax in ("C_condition", "C_action"):
    assert len({P[h][ax]["order_sha256"] for h in P}) == 1, ax
src = {"C_primary_object": 6, "C_condition": 0, "C_action": 0, "C_scene_type": 0}
T = {ax: {"from_hash": src[ax], "order_sha256": P[src[ax]][ax]["order_sha256"], "membership_sha256": P[src[ax]][ax]["membership_sha256"], "vocab": P[src[ax]][ax]["vocab"]} for ax in AX}
json.dump(T, open(os.path.join(D, "restore_target.json"), "w"), indent=1)
for ax in AX:
    print(ax, "order", T[ax]["order_sha256"], "membership", T[ax]["membership_sha256"], "from hash", T[ax]["from_hash"])
