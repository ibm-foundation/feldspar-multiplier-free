PAPER_VER      = v0_9_0
EXPO_VER       = v0_9_0
PAPER_TEX      = paper/feldspar-paper-$(PAPER_VER).tex
EXPO_DIR       = exposition/feldspar-exposition-$(EXPO_VER)
# tectonic is the build engine of record (installed via Homebrew);
# fall back to latexmk if tectonic is absent.
TECTONIC       := $(shell command -v tectonic 2>/dev/null)
ifdef TECTONIC
BUILD          = tectonic
else
BUILD          = latexmk -pdf -interaction=nonstopmode -halt-on-error
endif

.PHONY: all paper exposition clean spec-check spec-sync

all: spec-check paper exposition

spec-check:
	tools/track-spec.sh check

spec-sync:
	tools/track-spec.sh sync

paper:
	cd paper && $(BUILD) feldspar-paper-$(PAPER_VER).tex

exposition:
	cd $(EXPO_DIR) && $(BUILD) main.tex && \
	cp main.pdf ../feldspar-exposition-$(EXPO_VER).pdf

clean:
	rm -f paper/feldspar-paper-$(PAPER_VER).pdf \
	      $(EXPO_DIR)/main.pdf \
	      exposition/feldspar-exposition-$(EXPO_VER).pdf
