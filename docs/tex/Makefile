TEX := xelatex
BIB := bibtex
MAIN := main

.PHONY: pdf latexmk clean distclean

pdf: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex references.bib sections/*.tex
	$(TEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex
	$(BIB) $(MAIN)
	$(TEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex
	$(TEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex

latexmk:
	latexmk -xelatex -interaction=nonstopmode -halt-on-error $(MAIN).tex

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out \
	      $(MAIN).toc $(MAIN).lof $(MAIN).lot $(MAIN).fls $(MAIN).fdb_latexmk \
	      $(MAIN).synctex.gz

distclean: clean
	rm -f $(MAIN).pdf
