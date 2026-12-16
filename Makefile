# Single entry point for humans and agents. Every target runs through uv.
.PHONY: sync lint format test check data eda baseline expert hybrid tune final probe \
	e1 e2 e3 e4 e5 e6 e7 e8 e9 e10 e11 e12 e13 e14 e15 e16 experiments findings figures notebook paper reproduce

sync:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest

check: lint test

# Pipeline stages. Each reads configs/default.toml and writes to data/ and results/.
data:
	uv run atlas data

eda:
	uv run atlas eda

baseline:
	uv run atlas baseline

expert:
	uv run atlas expert

hybrid:
	uv run atlas hybrid

# C5: TPE search and random control (slow), then the tuned rows of the results table.
tune:
	uv run atlas tune

final:
	uv run atlas final

# Ceiling probe on train and validation only; writes results/study/.
probe:
	uv run atlas probe

# C5c experiments E1 to E7, C6c E8, E9, C7 E10 to E12 and C8 E13 to E16; each writes
# results/study/e<n>.{json,md}.
e1 e2 e3 e4 e5 e6 e7 e8 e9 e10 e11 e12 e13 e14 e15 e16:
	uv run atlas $@

experiments: e1 e2 e3 e4 e5 e6 e7 e8 e9 e10 e11 e12 e13 e14 e15 e16

# C6: review queue and bootstrap intervals from saved per-event outputs (no training).
findings:
	uv run atlas findings

# C6 paper figures from tracked results only (no training).
figures:
	uv run atlas figures

# C7 report script (percent format, opens as a notebook in editors): runs top to bottom from
# the outputs above and writes nothing (D49).
notebook:
	uv run python notebooks/report.py

# C8 paper (D48): paper/paper.tex is local (gitignored, D6). Packs it with the figure PDFs it
# includes into paper/overleaf.zip for upload; builds paper/paper.pdf too if tectonic exists.
PAPER_FIGS = $(shell sed -n 's/.*includegraphics[^{]*{\([^}]*\)}.*/\1/p' paper/paper.tex 2>/dev/null)

paper:
	@test -f paper/paper.tex || { echo "paper: paper/paper.tex not found (kept local, D6)"; exit 1; }
	rm -rf paper/figures paper/overleaf.zip
	mkdir -p paper/figures
	cp $(addprefix results/figures/,$(PAPER_FIGS)) paper/figures/
	cd paper && zip -q -X -r overleaf.zip paper.tex figures
	@if command -v tectonic >/dev/null; then cd paper && tectonic -X compile paper.tex; \
	else echo "paper: wrote paper/overleaf.zip; no tectonic, compile it in Overleaf"; fi

# Rerun every stage and fail if any file under results/ differs from git or is new.
# Enforces the byte-identical invariant; needs data/raw (no download if the checksum matches).
# A stage that adds a target adds it here too.
reproduce: data eda baseline expert hybrid tune final probe experiments findings figures notebook
	@test -z "$$(git status --porcelain -- results/ notebooks/)" || \
		{ git status --short -- results/ notebooks/; echo "reproduce: results/ or notebooks/ differs from git"; exit 1; }
