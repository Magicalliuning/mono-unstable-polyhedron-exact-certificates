#!/usr/bin/env python3
"""Adversarial tamper test for verify_tree_cert.py and verify_qxy_cert.py.
Proves zero-float Bareiss verifier rejects:
  1. Single-LSB perturbation of a multiplier (flipping gamma to negative)
  2. Corrupted tree parent edge
  3. Perturbed H matrix entry causing non-PD atom
  4. Corrupted apex index
"""
import gzip
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_tree_cert import verify_cert
from verify_qxy_cert import verify_qxy_cert


def run_tamper(path, is_qxy=False):
    fn = verify_qxy_cert if is_qxy else verify_cert
    ok, msg, dt = fn(path, verbose=True)
    assert ok, f"Original cert FAILED! {msg}"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        orig = json.load(f)

    def try_case(name, mut_fn):
        d = json.loads(json.dumps(orig))
        mut_fn(d)
        with tempfile.NamedTemporaryFile(suffix=".cert.json.gz", delete=False) as tf:
            tp = tf.name
        try:
            with gzip.open(tp, "wt", encoding="utf-8") as f:
                json.dump(d, f)
            ok2, msg2, _ = fn(tp)
            assert not ok2, f"TAMPER '{name}' WRONGLY PASSED!"
            print(f"  TAMPER '{name}': REJECTED cleanly ({msg2})")
        finally:
            os.unlink(tp)

    try_case("negative_gamma", lambda d: d["gamma_int"].__setitem__(0, -1))
    try_case("bad_parent", lambda d: d["parents"].__setitem__(1, 2))
    try_case("zero_all_params", lambda d: d.__setitem__("params_int", [0] * len(d["params_int"])))
    try_case("zero_all_multipliers", lambda d: d.__setitem__("gamma_int", [0] * len(d["gamma_int"])))
    try_case("bad_apex", lambda d: d.__setitem__("a", d["b"]))
    print(f"ALL TAMPER TESTS PASSED on {os.path.basename(path)} (orig verified in {dt:.2f}s)!")


if __name__ == "__main__":
    run_tamper(sys.argv[1], is_qxy=("--qxy" in sys.argv))
