# RARE installer and checks.
#
# The recommended location is a subdirectory of the GRASP2018 tree:
#
#     grasp2018/RARE/      <- this package
#     grasp2018/bin/       <- GRASP executables and the run_atom link
#
#     cd grasp2018/RARE
#     make install
#
# `make install` normalizes line endings, sets execute bits, creates
# ../bin/run_atom, and adds ../bin to ~/.bashrc if it is not there yet.
# Use `make verify` to check the link and the PATH entry.
# Use BINDIR=... to install the link somewhere else.

SHELL   := /bin/bash
PYTHON  ?= python3
BINDIR  ?= $(abspath $(CURDIR)/../bin)
BASHRC  ?= $(HOME)/.bashrc

SCRIPTS := run_atom.sh $(wildcard steps/*.sh)
PYFILES := $(wildcard *.py)

MARK_BEGIN := \# >>> RARE PATH >>>
MARK_END   := \# <<< RARE PATH <<<

.PHONY: all install uninstall path fix check verify doctor

all: check

# Remove CRLF endings (Windows copies) and restore execute bits.
fix:
	@for f in $(SCRIPTS) $(PYFILES); do \
		sed -i 's/\r$$//' "$$f"; \
	done
	@chmod +x run_atom.sh $(wildcard steps/*.sh)
	@echo "line endings normalized; scripts are executable"

install: fix
	@mkdir -p "$(BINDIR)"
	@ln -sf "$(CURDIR)/run_atom.sh" "$(BINDIR)/run_atom"
	@if [ ! -x "$(BINDIR)/run_atom" ]; then \
		echo "ERROR: $(BINDIR)/run_atom is missing or not executable"; \
		exit 1; \
	fi
	@echo "installed: $(BINDIR)/run_atom -> $(CURDIR)/run_atom.sh"
	@if grep -Fq 'export PATH="$(BINDIR):' "$(BASHRC)" 2>/dev/null; then \
		echo "PATH entry already present in $(BASHRC)"; \
	else \
		$(MAKE) --no-print-directory path; \
	fi
	@if command -v run_atom >/dev/null 2>&1; then \
		echo "ok: run_atom is in PATH: $$(command -v run_atom)"; \
	else \
		echo "check: run_atom is not in this shell's PATH yet."; \
		echo "  run: source $(BASHRC)   (or open a new terminal)"; \
		echo "  or use: $(BINDIR)/run_atom"; \
	fi

# Add BINDIR to ~/.bashrc once, with markers so uninstall can remove it.
path:
	@touch "$(BASHRC)"
	@if grep -Fq 'export PATH="$(BINDIR):' "$(BASHRC)"; then \
		echo "$(BINDIR) is already in $(BASHRC)"; \
	else \
		{ echo ""; \
		  echo "$(MARK_BEGIN)"; \
		  echo 'export PATH="$(BINDIR):$$PATH"'; \
		  echo "$(MARK_END)"; } >> "$(BASHRC)"; \
		echo "added $(BINDIR) to $(BASHRC)"; \
		echo "open a new terminal or run: source $(BASHRC)"; \
	fi

uninstall:
	@rm -f "$(BINDIR)/run_atom"
	@if [ -f "$(BASHRC)" ]; then \
		sed -i '/$(MARK_BEGIN)/,/$(MARK_END)/d' "$(BASHRC)"; \
	fi
	@echo "removed $(BINDIR)/run_atom and the RARE PATH block"

check:
	@bash -n run_atom.sh
	@for f in steps/*.sh; do bash -n "$$f"; done
	@$(PYTHON) -m py_compile $(PYFILES)
	@echo "syntax OK"

verify:
	@if [ ! -x "$(BINDIR)/run_atom" ]; then \
		echo "ERROR: $(BINDIR)/run_atom is missing or not executable"; \
		echo "  run: make install"; \
		exit 1; \
	fi
	@found="$$(command -v run_atom 2>/dev/null || true)"; \
	if [ -z "$$found" ]; then \
		echo "ERROR: run_atom is not in PATH."; \
		echo "  run: source $(BASHRC)   (or open a new terminal)"; \
		echo "  or:  export PATH=\"$(BINDIR):\$$PATH\""; \
		exit 1; \
	fi; \
	if [ "$$found" != "$(BINDIR)/run_atom" ]; then \
		echo "WARNING: run_atom resolves to $$found"; \
		echo "         expected $(BINDIR)/run_atom"; \
	fi; \
	echo "ok: run_atom -> $$found"

doctor:
	@echo "python: $$($(PYTHON) -V 2>&1)"
	@$(PYTHON) -c 'import numpy, tensorflow; print("numpy", numpy.__version__); print("tensorflow", tensorflow.__version__)' || true
	@for c in rcsfgenerate rcsfzerofirst rangular_mpi rwfnestimate rmcdhf_mpi; do \
		if command -v $$c >/dev/null 2>&1; then echo "ok: $$c"; \
		else echo "MISSING: $$c"; fi; \
	done
	@if [ -x "$(BINDIR)/run_atom" ]; then echo "ok: $(BINDIR)/run_atom"; \
	else echo "MISSING: $(BINDIR)/run_atom (run make install)"; fi
	@if command -v run_atom >/dev/null 2>&1; then \
		echo "ok: run_atom -> $$(command -v run_atom)"; \
	else echo "MISSING: run_atom not in PATH (source $(BASHRC))"; fi
