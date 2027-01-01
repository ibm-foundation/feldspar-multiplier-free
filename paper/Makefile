# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

.PHONY: pdf part1 part2 part3 part4 clean

pdf: part1.pdf part2.pdf part3.pdf part4.pdf

part1: part1.pdf
part2: part2.pdf
part3: part3.pdf
part4: part4.pdf

part1.pdf: part1.tex scholium.cls references.bib $(wildcard figures/*.tex)
	latexmk -xelatex -interaction=nonstopmode part1.tex

part2.pdf: part2.tex scholium.cls references.bib $(wildcard figures/*.tex)
	latexmk -xelatex -interaction=nonstopmode part2.tex

part3.pdf: part3.tex scholium.cls references.bib $(wildcard figures/*.tex)
	latexmk -xelatex -interaction=nonstopmode part3.tex

part4.pdf: part4.tex scholium.cls references.bib $(wildcard figures/*.tex)
	latexmk -xelatex -interaction=nonstopmode part4.tex

clean:
	latexmk -C part1.tex part2.tex part3.tex part4.tex
	rm -f part1.{aux,bbl,blg,fdb_latexmk,fls,log,out,pdf,toc,xdv} \
	      part2.{aux,bbl,blg,fdb_latexmk,fls,log,out,pdf,toc,xdv} \
	      part3.{aux,bbl,blg,fdb_latexmk,fls,log,out,pdf,toc,xdv} \
	      part4.{aux,bbl,blg,fdb_latexmk,fls,log,out,pdf,toc,xdv}
