.PHONY: all graph pdf clean

all: graph pdf

graph:
	python3 scripts/build_graph.py graph

pdf:
	latexmk -xelatex -interaction=nonstopmode main.tex
	cp main.pdf nlp-lecture-notes.pdf

clean:
	latexmk -C
