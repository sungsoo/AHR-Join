# AHR-Join artifact: tests and result verification.
PYTHON ?= python3
.PHONY: test results numbers reproduce status
test:
	$(MAKE) -C code test-core PYTHON=$(PYTHON)
results:
	@rm -rf /tmp/ahr-results-copy && cp -R results /tmp/ahr-results-copy
	PYTHONPATH=code/src $(PYTHON) code/scripts/verify_reported_numbers.py --results /tmp/ahr-results-copy
numbers:   # regenerate the paper's numbers from results/ and compare with docs/paper_numbers.csv
	@rm -rf /tmp/ahr-numbers && $(PYTHON) tools/make_paper_numbers.py --results results --out /tmp/ahr-numbers >/dev/null
	@cmp -s /tmp/ahr-numbers/numbers.csv docs/paper_numbers.csv && echo 'PAPER NUMBERS MATCH docs/paper_numbers.csv' || { echo 'paper numbers differ: diff /tmp/ahr-numbers/numbers.csv docs/paper_numbers.csv'; exit 1; }
reproduce:
	bash reproduce/run_all.sh
status:
	bash reproduce/run_stage.sh status
