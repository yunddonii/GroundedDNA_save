"""MAQ config.pt binding (supervision 'MAQ 추가 기술 검토' 2026-11-28). maq_extract reads the run's arguments through
slot_role_probe.parse_args_txt, which restores negative values from a config.pt chosen by dna_utils/args_txt_sign.find_config_pt:
the endpoint dir's config.pt first; only for an epoch_ckpt/eNNN layout the run root's config.pt as fallback. Before that parse, the
file the UNCHANGED helper selects now must be exactly the declared path with the declared sha256; a missing selection, another path
(e.g. a new endpoint config.pt silently taking precedence over a declared root one) or other bytes refuse.
"""
import hashlib
import importlib.util
import os

HELPER = "/home/yschoi/gdna_textdiag/dna_utils/args_txt_sign.py"


class ConfigBindError(RuntimeError):
    pass


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def selected(args_txt, helper=HELPER):
    spec = importlib.util.spec_from_file_location("_maq_args_txt_sign", helper)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.find_config_pt(args_txt)


def check(result_dir, declared_path, declared_sha, helper=HELPER):
    a = os.path.join(result_dir, "args.txt")
    p = selected(a, helper)
    if p is None:
        raise ConfigBindError(f"no config.pt is selected for {a}")
    if os.path.realpath(p) != os.path.realpath(declared_path):
        raise ConfigBindError(f"the selected config.pt {p} is not the declared {declared_path}")
    got = sha(p)
    if got != declared_sha:
        raise ConfigBindError(f"config.pt {p} sha256 {got} != declared {declared_sha}")
    return {"selected": os.path.realpath(p), "sha256": got, "helper": helper, "helper_sha256": sha(helper)}
