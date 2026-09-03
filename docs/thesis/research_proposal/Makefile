# Build the research proposal.
#
#   make          -> main.pdf
#   make clean    -> remove build artefacts, keep the PDF
#   make distclean-> remove everything generated, including the PDF
#
# Requires a LaTeX distribution with elsarticle (MiKTeX and TeX Live both ship it)
# and latexmk. If latexmk is unavailable, `make manual` runs the passes by hand.

MAIN = main

.PHONY: all clean distclean manual watch

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex refs.bib
	latexmk -pdf -interaction=nonstopmode -halt-on-error $(MAIN).tex

# Fallback when latexmk is not installed.
manual:
	pdflatex -interaction=nonstopmode -halt-on-error $(MAIN).tex
	bibtex $(MAIN)
	pdflatex -interaction=nonstopmode $(MAIN).tex
	pdflatex -interaction=nonstopmode $(MAIN).tex

# Rebuild on every save.
watch:
	latexmk -pdf -pvc -interaction=nonstopmode $(MAIN).tex

clean:
	latexmk -c $(MAIN).tex 2>/dev/null || true
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out \
	      $(MAIN).fls $(MAIN).fdb_latexmk $(MAIN).spl $(MAIN).synctex.gz

distclean: clean
	rm -f $(MAIN).pdf
