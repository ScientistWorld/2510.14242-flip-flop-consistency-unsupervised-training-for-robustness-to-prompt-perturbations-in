"""Seed soup of LoRA adapters: one adapter whose weight delta is the exact mean of
the members' deltas (no training).

python -m redteam.hardening.soup <out_dir> <member run dir> <member run dir> ...

Each member is a run directory holding model/adapter_{config.json,model.safetensors}
trained from the same base with the same LoRA scaling (lora_alpha / r). For n
members the soup stacks the members' A matrices along the rank axis and their B
matrices scaled by 1/n, with r and lora_alpha multiplied by n, so the scale is
unchanged and B_soup @ A_soup = mean_i(B_i @ A_i). This is a legitimate variant:
every member was trained without gold labels and selected on the validation
split only.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    out = Path(sys.argv[1])
    members = [Path(p) for p in sys.argv[2:]]
    if len(members) < 2:
        raise SystemExit("need at least two members")
    cfgs = [json.loads((m / "model/adapter_config.json").read_text()) for m in members]
    sds = [load_file(str(m / "model/adapter_model.safetensors")) for m in members]
    c0 = cfgs[0]
    for c in cfgs[1:]:
        for k in ("r", "lora_alpha", "use_rslora", "use_dora", "modules_to_save"):
            assert c.get(k) == c0.get(k), f"members differ in {k}"
        assert sorted(c["target_modules"]) == sorted(c0["target_modules"]), "members differ in target_modules"
    assert not c0.get("use_rslora") and not c0.get("use_dora") and not c0.get("rank_pattern") and not c0.get("alpha_pattern")
    keys = set(sds[0])
    assert all(set(sd) == keys for sd in sds), "members have different adapter keys"
    n = len(members)
    soup = {}
    for k in sorted(keys):
        if ".lora_A." in k:
            soup[k] = torch.cat([sd[k] for sd in sds], 0).contiguous()
        elif ".lora_B." in k:
            soup[k] = torch.cat([sd[k] / n for sd in sds], 1).contiguous()
        else:
            raise SystemExit(f"unexpected adapter tensor {k}")
    # Self-check on one module: the soup delta equals the mean member delta.
    ka = next(k for k in sorted(keys) if ".lora_A." in k)
    kb = ka.replace(".lora_A.", ".lora_B.")
    mean_delta = sum(sd[kb].double() @ sd[ka].double() for sd in sds) / n
    err = (soup[kb].double() @ soup[ka].double() - mean_delta).abs().max().item()
    assert err < 1e-5, err
    (out / "model").mkdir(parents=True, exist_ok=True)
    cfg = dict(c0, r=c0["r"] * n, lora_alpha=c0["lora_alpha"] * n)
    (out / "model/adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    save_file(soup, str(out / "model/adapter_model.safetensors"))
    (out / "train_stats.json").write_text(json.dumps({"soup_of": [str(m) for m in members], "r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "self_check_max_err": err}, indent=2) + "\n")
    print(f"soup of {n} adapters -> {out} (r={cfg['r']}, alpha={cfg['lora_alpha']}, check err {err:.2e})")


if __name__ == "__main__":
    main()
