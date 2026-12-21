.PHONY: all graph pdf pdf-zh pdf-en primer primer-zh primer-en site clean

all: graph pdf primer site

site:
	python3 scripts/build_site.py

graph:
	python3 scripts/build_graph.py graph

pdf: pdf-zh pdf-en

pdf-zh:
	latexmk -xelatex -interaction=nonstopmode main.tex
	cp main.pdf nlp-lecture-notes.pdf

pdf-en:
	cd en && latexmk -xelatex -interaction=nonstopmode main.tex
	cp en/main.pdf nlp-lecture-notes-en.pdf

primer: primer-zh primer-en

primer-zh:
	cd math-primer/zh && latexmk -xelatex -interaction=nonstopmode main.tex
	cp math-primer/zh/main.pdf math-primer-zh.pdf

primer-en:
	cd math-primer/en && latexmk -xelatex -interaction=nonstopmode main.tex
	cp math-primer/en/main.pdf math-primer-en.pdf

clean:
	latexmk -C
	cd en && latexmk -C
	cd math-primer/zh && latexmk -C
	cd math-primer/en && latexmk -C
