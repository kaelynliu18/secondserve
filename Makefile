.PHONY: setup test lint results check fit3d twin

# A shell-level VIRTUAL_ENV (e.g. from pyenv) would make uv warn; the project uses .venv.
unexport VIRTUAL_ENV

setup:  ## Install the locked environment (Python 3.11 via uv)
	uv sync --frozen

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

results:  ## Regenerate RESULTS.md from results/*.json
	uv run python scripts/make_results.py

check: setup lint test  ## One command for a fresh clone: install, lint, test, scoreboard current
	uv run python scripts/make_results.py --check

# The two headline measurements, reproducible from a clean checkout with data/public/bath_serve.
# Serve 39 is the development serve; 2, 45, 93 and 108 are held out (drawn by a fixed rule).
LAB_SERVES := 39 2 45 93 108
LAB_ENV := ground_support=true stance_kappa=16 root_bandwidth=12.566370614359172 \
	ct_bandwidth=25.132741 ankle_armature=0.02 support_follows_recording=true \
	own_need_margin=1.2 action_scale=0.3 speed_strength=true

fit3d:  ## Video to 3D: one virtual phone behind, 5 lab serves, scoreboard row 1 (about 6 min a serve)
	for n in $(LAB_SERVES); do \
	  uv run python scripts/m4_synthetic_fit.py --clip bath:$$n --view behind --px 6 \
	    --outliers 0.03 --batch --floor 2000 --serve-prior 20 --init-prior --physics 1 --result \
	    || exit 1; \
	done
	uv run python scripts/make_results.py

twin:  ## Physics twin: 5 lab serves, scoreboard rows 8 and 9 (hours on a laptop CPU)
	for n in $(LAB_SERVES); do \
	  uv run python scripts/optimise_clip.py --clip bath:$$n --ground-ref --env $(LAB_ENV) \
	    --window 0.5 --step 0.2 --knots 7 --gens 300 --smooth-weight 3e-4 --pelvis-weight 3 \
	    --upper-weight 1.5 --workers 8 --tag upper15_speed \
	  && uv run python scripts/score_optim.py runs/optim/bath_$${n}_upper15_speed --write \
	  || exit 1; \
	done
	uv run python scripts/make_results.py
