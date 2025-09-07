import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIGS = ROOT / "paper" / "figs"

FIGS.mkdir(parents=True, exist_ok=True)

copied = []
for p in OUT.glob("*_rel.png"):
	dst = FIGS / p.name
	shutil.copy2(p, dst)
	copied.append(dst)

print(f"Copied {len(copied)} figures to {FIGS}")

if copied:
	print("\nLaTeX includes (example):\n")
	for img in sorted(copied):
		print("\\begin{figure}[t]")
		print("  \\centering")
		print(f"  \\includegraphics[width=0.45\\textwidth]{{figs/{img.name}}}")
		print(f"  \\caption{{Reliability diagram: {img.stem.replace('_',' ')}}}")
		print(f"  \\label{{fig:{img.stem}}}")
		print("\\end{figure}\n")

	print("Markdown includes (example):\n")
	for img in sorted(copied):
		print(f"![{img.stem}](figs/{img.name})")
