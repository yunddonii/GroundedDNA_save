"""(2026-12-03) Args diff for the CPD + RO refit commands (training records only; reads no dataset file, no official data).
Question: apart from run identity, do the RO validation run (CPDXBRO_N59_s42) and the new refit command differ only in the refit /
val-split keys that CPDT changed?  Real args.txt files (dash-padded, Config.print_info) per dataset, seed 42:
  A = RO validation run  ..CPDXBRO_N59_s42     B = CPDT CPD refit run ..CPDRF_<N44|N9>_s42     X = RO's own base ..CPDXB_N59_s42 (validation)
Parser (shared-tree config.py, sha asserted = 9d1600ba..; Config.build_parser, parse only, nothing executed):
  Pn = new refit cmd, Pv = RO validation cmd (stageRO/cmdgen_20261203/cmds), Pc = CPDT refit cmd.  A parser value is rendered exactly as
  print_info writes it and read back with the same regex, so both sides go through the same dash-pad representation.
Rules (all must hold):
  R1 K_cpdt = diff(X, B) keys present on both sides, minus identity and stop_after_epoch, = {evaluation, final_epoch_eval, selection_mode,
     val_split_ratio} -- the refit / val-split keys CPDT changed, read from the real files, not assumed (the expected set is only checked).
  R2 real diff(A, B) minus identity = {stop_after_epoch} + K_cpdt + RO keys absent from B (B predates the RO source).
  R3 parser fidelity: diff(Pv, A) on shared keys = derived keys D0 only (set_args rewrites), with D0 disjoint from K_cpdt / RO / length keys.
  R4 diff(Pn, A) on shared keys, minus D0 (where Pn == Pv), = {tag} + K_cpdt exactly; length + RO keys equal A.
  R5 diff(Pn, Pv) over all parser keys = {tag} + K_cpdt exactly.
  R6 diff(Pc, B) on shared keys subset of D0; keys in Pc absent from B = the 3 RO-source keys (at defaults in Pc) + the parser-only
     keys of R3 (log_dir, deleted by set_args). v1 omitted the parser-only part and failed on log_dir (kept as *_v1_FAIL_*.json).
Usage: args_diff_rotrf.py OUT_JSON (exclusive create)"""
import glob, hashlib, json, os, re, sys
WT = "/home/yschoi/gdna_textdiag"; TD = os.path.join(WT, "result/analysis/textdiag_2026-10"); RES = "/home/yschoi/GroundedDNA/result"
CONFIG_SHA = "9d1600ba7b54aa6cb97883eb65f9187cbdf0c2b6215b966d9e4fb1f0ef76b3c4"
STEMS = {"coco": ("td1_coco_V6c1fK64apG0PSLT10W15", "N44"), "nus": ("td1_nus_V6fK64apG0PS", "N9"), "flickr": ("td1_flickr_V6fK64apG0PS", "N9")}
IDENT = {"tag", "date", "save_result_path", "save_log_path", "save_model_state_path"}
K_EXPECT = {"evaluation", "final_epoch_eval", "selection_mode", "val_split_ratio"}
RO_KEYS = {"free_router_readout", "free_router_readout_rank", "routing_sparse_ot_teacher_only"}
LEN_KEYS = {"epoch", "stop_after_epoch", "lr_schedule_horizon", "epoch_checkpoint_every", "sinkhorn_schedule_horizon"}
RX = re.compile(r"^(\S+?)-{2,}(\S.*)$")


def args_txt(p):
    d = {}
    for ln in open(p):
        m = RX.match(ln.rstrip("\n"))
        if m:
            d[m.group(1)] = m.group(2)
    return d


def render(ns):
    d = {}
    for k, v in vars(ns).items():
        m = RX.match(f"{k:-<30s}{str(v):->70s}")
        d[k] = m.group(2) if m else None
    return d


def one_dir(pat):
    g = glob.glob(os.path.join(RES, pat)); assert len(g) == 1, (pat, g); return g[0]


def diff(a, b, shared_only=True):
    ks = (set(a) & set(b)) if shared_only else (set(a) | set(b))
    return {k: [a.get(k), b.get(k)] for k in sorted(ks) if a.get(k) != b.get(k)}


def main():
    out = sys.argv[1]
    assert hashlib.sha256(open(os.path.join(WT, "config.py"), "rb").read()).hexdigest() == CONFIG_SHA, "config.py sha"
    os.environ["GDNA_NUM_SEMANTIC_PARTS"] = "5"; sys.path.insert(0, WT)
    from config import Config  # noqa: E402
    parser = Config.build_parser()

    def parse(cmd):
        t = open(cmd).read().split(); return render(parser.parse_args(t[t.index("train_siglip2.py") + 1:])), hashlib.sha256(open(cmd, "rb").read()).hexdigest()

    rep = {"created_by": os.path.abspath(__file__), "config_sha256": CONFIG_SHA, "datasets": {}}; ok_all = True
    for ds, (stem, lab) in STEMS.items():
        r = {}; suf = "+bs+64+e+60+proj_lr+0.001"
        pa = one_dir(f"*_{stem}CPDXBRO_N59_s42{suf}"); pb = one_dir(f"*_{stem}CPDRF_{lab}_s42{suf}"); px = one_dir(f"*_{stem}CPDXB_N59_s42{suf}")
        A, B, X = (args_txt(os.path.join(p, "args.txt")) for p in (pa, pb, px))
        r["files"] = {n: [p + "/args.txt", hashlib.sha256(open(p + "/args.txt", "rb").read()).hexdigest()] for n, p in (("A", pa), ("B", pb), ("X", px))}
        Pn, hn = parse(os.path.join(TD, f"stageROT/refit/cmds/{stem}CPDRORF_N59_s42.cmd"))
        Pv, hv = parse(os.path.join(TD, f"stageRO/cmdgen_20261203/cmds/{stem}CPDXBRO_N59_s42.cmd"))
        Pc, hc = parse(os.path.join(TD, f"stageCPDT/cmds/{stem}CPDRF_{lab}_s42.cmd"))
        r["cmd_sha256"] = {"new": hn, "ro_val": hv, "cpdt": hc}
        dxb = diff(X, B); K = set(dxb) - IDENT - {"stop_after_epoch"}
        r["R1_K_cpdt"] = sorted(K); r["R1_diff_X_B"] = dxb; r["R1_only_one_side_X_B"] = sorted(set(X) ^ set(B))
        r["R1"] = K == K_EXPECT
        dab = diff(A, B, shared_only=False); rest = set(dab) - IDENT
        r["R2_diff_A_B"] = {k: v for k, v in dab.items() if k not in IDENT}
        r["R2"] = rest == {"stop_after_epoch"} | K | RO_KEYS and all(k not in B for k in RO_KEYS) and A.get("stop_after_epoch") == "59"
        D0 = diff(Pv, A); r["R3_D0"] = D0; r["R3_only_in_A"] = sorted(set(A) - set(Pv)); r["R3_only_in_parser"] = sorted(set(Pv) - set(A))
        r["R3"] = not (set(D0) & (K | RO_KEYS | LEN_KEYS | {"tag"}))
        dna = diff(Pn, A); r["R4_diff_Pn_A"] = dna
        r["R4"] = (set(dna) - set(D0) == {"tag"} | K) and all(Pn[k] == Pv[k] for k in D0) \
            and all(Pn[k] == A[k] for k in RO_KEYS | LEN_KEYS)
        dnv = diff(Pn, Pv, shared_only=False); r["R5_diff_Pn_Pv"] = dnv; r["R5"] = set(dnv) == {"tag"} | K
        dcb = diff(Pc, B); r["R6_diff_Pc_B"] = dcb; r["R6_only_in_Pc"] = sorted(set(Pc) - set(B))
        r["R6_ro_defaults_in_Pc"] = {k: Pc.get(k) for k in RO_KEYS}
        r["R6"] = set(dcb) <= set(D0) and set(Pc) - set(B) == RO_KEYS | (set(Pv) - set(A))  # parser-only keys (log_dir) as in R3
        r["new_values"] = {k: Pn[k] for k in sorted(K | RO_KEYS | LEN_KEYS | {"tag", "routing_plan_detach_pool", "use_gumbel_softmax",
                                                                      "hash_target_mode", "num_semantic_parts", "random_seed", "free_router"})}
        r["ok"] = all(r[f"R{i}"] for i in range(1, 7)); ok_all &= r["ok"]; rep["datasets"][ds] = r
        print(f"{ds}: {'PASS' if r['ok'] else 'FAIL'} " + " ".join(f"R{i}={r[f'R{i}']}" for i in range(1, 7)) + f"  K_cpdt={sorted(K)}  D0={sorted(D0)}")
    rep["ok"] = ok_all
    with open(out, "x") as f:
        json.dump(rep, f, indent=1)
    print("args_diff", "PASS" if ok_all else "FAIL"); return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
