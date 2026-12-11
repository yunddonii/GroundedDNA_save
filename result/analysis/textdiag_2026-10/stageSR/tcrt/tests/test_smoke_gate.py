"""smoke_gate.py on synthetic real-format fixtures (tmp_path only): tmux status / log, smoke_ok, tau evidence, cell log CMD line,
v1 and current PIN lists, smoke run dir with sidecars."""
import hashlib
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import smoke_gate as SG  # noqa: E402

TAGS = ["td1_coco_V6c1fK64apG0PSTC26SMK_s42"] + [f"td1_coco_V6c1fK64apG0PS{a}_N44_s{s}" for s in (42, 43, 44) for a in ("B26", "TC26")]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def write_pins(path, files):
    with open(path, "w") as f:
        for p in files:
            f.write(f"{sha(p)}  {p}\n")


class Fx:
    def __init__(self, root):
        self.root = str(root)
        self.t = os.path.join(self.root, "tcrt")
        os.makedirs(os.path.join(self.t, "cmds"))
        os.makedirs(os.path.join(self.t, "out", "smoke"))
        os.makedirs(os.path.join(self.t, "tests"))
        self.src = os.path.join(self.root, "model_siglip2.py"); open(self.src, "w").write("# model\n")
        self.files = [self.src]
        for name, body in (("gen_tcrt.py", "# gen\n"), ("check_tcrt.py", "# check\n"), ("run_tcrt.sh", "# runner v1\n"),
                           ("tests/test_tcrt.py", "# t\n")):
            p = os.path.join(self.t, name); open(p, "w").write(body); self.files.append(p)
        for t in TAGS:
            p = os.path.join(self.t, "cmds", t + ".cmd"); open(p, "w").write(f"python entry.py -- train_siglip2.py --tag {t}\n"); self.files.append(p)
        self.v1 = os.path.join(self.t, "PINS_TCRT_v1.txt")
        write_pins(self.v1, self.files)
        self.v1sha = sha(self.v1)
        write_pins(os.path.join(self.t, "PINS_TCRT.txt"), self.files)
        self.st = os.path.join(self.root, "smoke.status"); open(self.st, "w").write("rc=0\nseconds=309\nend=x\n")
        self.tl = os.path.join(self.root, "smoke.log")
        open(self.tl, "w").write("TMUX_RUN_START=x\n[tcrt] smoke ok 2026-11-27\nTMUX_RUN_RC=0\nTMUX_RUN_SECONDS=309\n")
        smoke_cmd = open(os.path.join(self.t, "cmds", TAGS[0] + ".cmd")).read().rstrip("\n")
        open(os.path.join(self.t, "out", "smoke", TAGS[0] + ".log"), "w").write(f"GPU=0\nCMD={smoke_cmd}\nHEAD=x\nrc=0\n")
        self.rd = os.path.join(self.root, "run"); os.makedirs(os.path.join(self.rd, "epoch_ckpt", "e004"))
        for p in (os.path.join(self.rd, "model_state_dict.pth"), os.path.join(self.rd, "epoch_ckpt", "e004", "model_state_dict.pth")):
            open(p, "wb").write(b"weights"); json.dump({"checkpoint_sha256": sha(p)}, open(p + ".runtime.json", "w"))
        json.dump({"checks": {"a": True, "b": True}, "guard_s": 7800, "run_dir": self.rd}, open(os.path.join(self.t, "out", "smoke", "smoke_ok.json"), "w"))
        json.dump({"pass": True}, open(os.path.join(self.t, "out", "smoke", "tau_evidence.json"), "w"))

    def run(self):
        return SG.gate(self.t, self.st, self.tl, self.v1, self.v1sha)

    def repin(self):
        os.remove(os.path.join(self.t, "PINS_TCRT.txt")); write_pins(os.path.join(self.t, "PINS_TCRT.txt"), self.files)


@pytest.fixture
def fx(tmp_path):
    return Fx(tmp_path)


def test_pass(fx):
    ok = fx.run()
    assert all(ok.values()), [k for k, v in ok.items() if not v]


def test_launcher_change_is_allowed(fx):
    open(os.path.join(fx.t, "run_tcrt.sh"), "w").write("# runner v2\n")
    open(os.path.join(fx.t, "tests", "test_tcrt.py"), "a").write("# more\n")
    fx.repin()
    assert all(fx.run().values())


@pytest.mark.parametrize("case", ["status_rc12", "status_missing", "status_two_rc", "log_no_ok", "log_rc_nonzero", "check_false",
                                  "guard_low", "guard_bool", "tau_false", "tau_missing", "cmd_line_differs", "two_cmd_lines",
                                  "source_changed", "checker_changed", "cmd_changed", "v1sha_wrong", "pins_stale", "root_changed",
                                  "e004_missing", "smoke_ok_missing"])
def test_fail(fx, case):
    so = os.path.join(fx.t, "out", "smoke")
    if case == "status_rc12":                       # smoke_ok left behind by a post-run PIN failure
        open(fx.st, "w").write("rc=12\nseconds=309\n")
    elif case == "status_missing":
        os.remove(fx.st)
    elif case == "status_two_rc":
        open(fx.st, "w").write("rc=0\nrc=12\n")
    elif case == "log_no_ok":
        open(fx.tl, "w").write("TMUX_RUN_RC=0\n")
    elif case == "log_rc_nonzero":
        open(fx.tl, "w").write("[tcrt] smoke ok\nTMUX_RUN_RC=12\n")
    elif case == "check_false":
        j = json.load(open(os.path.join(so, "smoke_ok.json"))); j["checks"]["b"] = False; json.dump(j, open(os.path.join(so, "smoke_ok.json"), "w"))
    elif case == "guard_low":
        j = json.load(open(os.path.join(so, "smoke_ok.json"))); j["guard_s"] = 600; json.dump(j, open(os.path.join(so, "smoke_ok.json"), "w"))
    elif case == "guard_bool":
        j = json.load(open(os.path.join(so, "smoke_ok.json"))); j["guard_s"] = True; json.dump(j, open(os.path.join(so, "smoke_ok.json"), "w"))
    elif case == "tau_false":
        json.dump({"pass": False}, open(os.path.join(so, "tau_evidence.json"), "w"))
    elif case == "tau_missing":
        os.remove(os.path.join(so, "tau_evidence.json"))
    elif case == "cmd_line_differs":
        open(os.path.join(so, TAGS[0] + ".log"), "w").write("CMD=python other.py\n")
    elif case == "two_cmd_lines":
        p = os.path.join(so, TAGS[0] + ".log"); open(p, "a").write(open(p).read())
    elif case == "source_changed":                  # a trainer source differs from the smoke's, current pins rebuilt (so they verify)
        open(fx.src, "a").write("# edit\n"); fx.repin()
    elif case == "checker_changed":
        open(os.path.join(fx.t, "check_tcrt.py"), "a").write("# edit\n"); fx.repin()
    elif case == "cmd_changed":
        p = os.path.join(fx.t, "cmds", TAGS[3] + ".cmd"); open(p, "a").write("--x 1\n"); fx.repin()
    elif case == "v1sha_wrong":
        fx.v1sha = "0" * 64
    elif case == "pins_stale":                      # a launcher file edited after the current pins were written
        open(os.path.join(fx.t, "run_tcrt.sh"), "a").write("# later\n")
    elif case == "root_changed":
        open(os.path.join(fx.rd, "model_state_dict.pth"), "ab").write(b"x")
    elif case == "e004_missing":
        os.remove(os.path.join(fx.rd, "epoch_ckpt", "e004", "model_state_dict.pth"))
    elif case == "smoke_ok_missing":
        os.remove(os.path.join(so, "smoke_ok.json"))
    assert not all(fx.run().values()), case


def test_cli_writes_once(fx):
    out = os.path.join(fx.root, "gate.json")
    argv = ["--tcrt", fx.t, "--status", fx.st, "--tmuxlog", fx.tl, "--v1pins", fx.v1, "--v1sha", fx.v1sha, "--out", out]
    assert SG.main(argv) == 0 and json.load(open(out))["pass"] is True
    assert SG.main(argv) == 2
    open(fx.st, "w").write("rc=12\n")
    assert SG.main(argv[:-1] + [out + "2"]) == 1
