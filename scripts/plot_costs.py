"""Plot store-serving cost estimates from the generated evaluation results."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
result = json.loads((root / "results" / "evaluation_results.json").read_text(encoding="utf-8"))
rows = result["cost_comparison"]["rows"]
labels = [f"{row['vectors'] // 1_000_000}M" if row["vectors"] >= 1_000_000 else "100K" for row in rows]
local = [row["lancedb_embedded_hosting_usd_month"] for row in rows]
managed = [row["managed_pinecone_p1_x1_usd_month"] for row in rows]

plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=180)
x = np.arange(len(labels))
width = 0.34
bars_local = ax.bar(x - width / 2, local, width, label="LanceDB embedded host", color="#2a9d8f")
bars_managed = ax.bar(x + width / 2, managed, width, label="Managed p1.x1 pods", color="#e76f51")
ax.set_ylabel("Estimated monthly store-serving cost (USD)")
ax.set_xlabel("Vector count")
ax.set_xticks(x, labels)
ax.set_title("Cost comparison under stated, normalized assumptions")
ax.legend(frameon=True)
ax.bar_label(bars_local, fmt="$%.0f", padding=3)
ax.bar_label(bars_managed, fmt="$%.0f", padding=3)
ax.set_ylim(0, max(managed) * 1.18)
fig.text(0.5, 0.01, "Excludes embeddings, LLM tokens, network egress, and engineering labor. See README for assumptions.", ha="center", fontsize=8)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(root / "docs" / "cost_comparison.png", bbox_inches="tight")
print(root / "docs" / "cost_comparison.png")
