PY ?= python

.PHONY: test smoke data step0 mac export
test:       ## all unit tests, offline
	$(PY) -m pytest
smoke:      ## tiny random model through every stage, CPU, ~30 s
	PYTHON=$(PY) bash scripts/smoke.sh
data:       ## SQuAD -> data/squad/{train,test}.jsonl
	$(PY) scripts/prepare_data.py --train 2000 --test 200
step0:      ## is there a gap for RL to close? (Mac, inference only)
	bash scripts/mac.sh step0
mac:        ## the whole pipeline on a MacBook
	bash scripts/mac.sh
export:     ## runs/ + results/ -> web/public/data/runs.json
	$(PY) scripts/export_web.py
