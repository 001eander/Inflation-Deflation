# Reference paper

- `2105.12152.pdf`: Horvat & Pfister, “Density estimation on low-dimensional manifolds: an inflation-deflation approach”, arXiv:2105.12152v3.
- `img/page-NNN.png`: one page image per PDF page, rendered at 150 DPI.
- `text/page-NNN.txt`: per-page text with the original layout preserved.
- `text/paper.txt`: full text with the original layout preserved.

The paper is the reference for the sphere / correlated baseline. Page 18 contains
Fig. 5; the row-2 table is the source of the target values in the reproduction
spec: NID 0.00231, IID 0.01257, FOM 0.01127.

## Regenerate the derived files

Install `poppler-utils` and run from the repository root:

```bash
for page in $(seq 1 37); do
    n=$(printf '%03d' "$page")
    pdftoppm -f "$page" -l "$page" -r 150 -png -singlefile \
        docs/ref/2105.12152.pdf "docs/ref/img/page-${n}"
    pdftotext -layout -f "$page" -l "$page" \
        docs/ref/2105.12152.pdf "docs/ref/text/page-${n}.txt"
done
pdftotext -layout docs/ref/2105.12152.pdf docs/ref/text/paper.txt
```
