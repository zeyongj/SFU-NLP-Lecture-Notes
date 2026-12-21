.PHONY: all graph pdf pdf-zh pdf-en clean

all: graph pdf

graph:
	python3 scripts/build_graph.py graph

pdf: pdf-zh pdf-en

pdf-zh:
	latexmk -xelatex -interaction=nonstopmode main.tex
	cp main.pdf nlp-lecture-notes.pdf

pdf-en:
	cd en && latexmk -xelatex -interaction=nonstopmode main.tex
	cp en/main.pdf nlp-lecture-notes-en.pdf

clean:
	latexmk -C
	cd en && latexmk -C
