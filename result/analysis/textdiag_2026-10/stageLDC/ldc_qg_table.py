import json, sys
r = json.load(open(sys.argv[1])); N = {"crovca": "CroVCA", "sdc_paper": "SDC", "oh": "OH", "cibhash": "CIBHash", "bihalf": "BiHalf", "cimon": "CIMON", "mls3rduh": "MLS3RDUH", "greedyhash": "GreedyHash", "hhch": "HHCH"}
for ds, res in r.items():
    a = next(iter(res.values()))
    print(f"\n## {ds.upper()}  (Q {a['Q']} x G {a['G']} = {a['pairs']:,} ordered pairs; label-disjoint {a['pairs_disjoint']:,}; shared {a['pairs_shared']:,}; with an unlabelled image {a['pairs_unlabelled']:,})\n")
    print("| code | total_collision (num / den) | C_disjoint (num / den) | C_shared | contamination_all (num / den) | contamination_labelled | unlabelled_share |")
    print("|---|---|---|---|---|---|---|")
    for k, v in res.items():
        f = lambda x, nd=3: "NA" if x is None else f"{x:.{nd}f}"
        print(f"| {N.get(k, k)} | {f(v['total_collision'], 5)} ({v['coll']:,} / {v['pairs']:,}) | {f(v['C_disjoint'], 6)} ({v['coll_disjoint']:,} / {v['pairs_disjoint']:,}) | "
              f"{f(v['C_shared'], 5)} | {f(v['contamination_all'])} ({v['coll_disjoint']:,} / {v['coll']:,}) | {f(v['contamination_labelled'])} | {f(v['unlabelled_share'])} |")
