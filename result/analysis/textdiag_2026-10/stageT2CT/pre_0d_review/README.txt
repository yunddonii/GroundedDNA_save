(2026-11-29 20:55 KST) supervision groundeddna-0d CURB-GPU-QUERY-TIMEOUT-EVIDENCE (validation gap, not a runner defect; runner df02df0b unchanged).
Battery run 2 left 'GPU query without timeout' UNDETECTED (rc 0, 40 passed): the main file's static check accepted gpufree() when ANY of its
first lines had a timeout, so the UUID query's timeout (:63) hid the removed compute-apps timeout (:62).
  supplement test tests/test_t2ct_curb_supp_gpu.py (db0be85b): a fake `timeout` first on PATH records argv and returns 124 at once ONLY for the
    exact `nvidia-smi --query-compute-apps=gpu_uuid` call when a flag is set; all other calls go to /usr/bin/timeout; nvidia-smi stays a fast stub.
    Original runner: 'timeout 60' trace of that call, the forced 124 taken, rc 7, 'GPU query failed', no trainer call, no run dir, no CURB_OK.
    Positive control: same fixture without the flag -> the call is traced under 'timeout 60' and the run ends rc 0 with CURB_OK.
  checker v1 run_curb_supp_gpu_v1_09fc2129.py (kept here) -> supp_gpu_curb_20261129.json, tmux t2ct_curb_supp_gpu_20261129 rc 1 (20:51:25-20:52:09):
    baseline 2 passed; mutant (exactly 1 replacement) -> 2 failed, the designated assertion 'TRACE: the compute-apps query was not called
    under 'timeout 60'' seen, but v1 required EXACTLY '1 failed' -> detected false. My wrong declaration: the positive control ALSO asserts
    the traced 'timeout 60' call and therefore also fails under this mutant.
  checker v2 run_curb_supp_gpu.py (a83b436e) -> supp_gpu_curb_20261129_v2.json, tmux t2ct_curb_supp_gpu_v2_20261129 rc 0 (20:52:56-20:53:43):
    expected failure set declared from the v1 observed output = {forced-timeout test, positive control}; baseline 2 passed; mutant 2 failed,
    FAILED set = exactly those two, designated assertion seen, no error, no pytest timeout -> detected true, pass true.
  Neither v1's record nor battery run 2's record (60/62, rc 1) is rewritten.
