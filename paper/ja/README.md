# 論文の LaTeX ソース

[`../BRD_JA_1224.pdf`](../BRD_JA_1224.pdf) のソースです。MIRU の公式クラス(`miru2025j.cls`、変更なし)を使います。

`latexmk main.tex` で組めます(pLaTeX、pBibTeX、dvipdfmx。設定は `latexmkrc`)。Overleaf では、コンパイラに LaTeX を選びます。

| ファイル | 内容 |
|---|---|
| `main.tex`, `preamble.tex` | 題名、図1、パッケージとマクロ |
| `sec1.tex` – `sec5.tex` | 概要と1–2節、3–4節、5節、6節、7–8節 |
| `supp.tex` | 付録 |
| `tab_*.tex` | 表の中身。もとの数値は [`../../code/results`](../../code/results) にあります |
| `figs/*.tex`, `figs/pdf/*.pdf` | 図の TikZ ソースと、組版済みの図。`figs/pdf` がなければ、ソースから組みます |
| `refs.bib` | 参考文献 |
