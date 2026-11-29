PDFLATEX = pdflatex -interaction=nonstopmode -halt-on-error

all: report.pdf presentation.pdf

report.pdf: report.tex
	$(PDFLATEX) report.tex
	$(PDFLATEX) report.tex

presentation.pdf: presentation.tex
	$(PDFLATEX) presentation.tex
	$(PDFLATEX) presentation.tex

clean:
	rm -f *.aux *.log *.out *.toc *.nav *.snm *.vrb *.fls *.fdb_latexmk

distclean: clean
	rm -f report.pdf presentation.pdf

.PHONY: all clean distclean
