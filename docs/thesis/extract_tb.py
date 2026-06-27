"""Выгрузка кривых обучения из TensorBoard в JSON для сборки курсовой.
Запуск: python docs/thesis/extract_tb.py
Результат: docs/thesis/figures/tb_curves.json (коммитится, чтобы thesis собиралась без TB).
"""
import json
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).parent.parent.parent
TB   = ROOT / "runs/rl/tb"
OUT  = Path(__file__).parent / "figures" / "tb_curves.json"

WANT = ["rollout/ep_rew_mean", "rollout/ep_len_mean",
        "custom/equity_end", "custom/trades_per_ep", "custom/scalp_share",
        "custom/abs_R_median", "custom/ent_coef",
        "train/value_loss", "train/explained_variance", "train/entropy_loss",
        "train/approx_kl"]

def main():
    data = {}
    for run in sorted(TB.iterdir(), key=lambda p: int(p.name.split("_")[-1])):
        if not list(run.glob("events.out.*")):
            continue
        acc = EventAccumulator(str(run), size_guidance={"scalars": 0})
        acc.Reload()
        tags = acc.Tags().get("scalars", [])
        series = {}
        for t in WANT:
            if t in tags:
                s = acc.Scalars(t)
                series[t] = {"step": [x.step for x in s],
                             "val":  [round(x.value, 6) for x in s]}
        data[run.name] = series
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data), encoding="utf-8")
    print(f"OK -> {OUT}  ({len(data)} runs)")

if __name__ == "__main__":
    main()
