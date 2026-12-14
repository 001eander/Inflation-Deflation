# 论文参考资料

- `2105.12152.pdf`：Horvat & Pfister，“Density estimation on low-dimensional manifolds: an inflation-deflation approach”，arXiv:2105.12152v3。
- `img/page-NNN.png`：按 PDF 页码生成的逐页图片，分辨率 150 DPI。
- `text/page-NNN.txt`：逐页文本，保留原始排版。
- `text/paper.txt`：全文文本，保留原始排版。

本目录是 sphere / correlated baseline 的参考论文。第 18 页包含 Fig. 5；
第 2 行表格是复现 spec 中目标值的来源：NID 0.00231、IID 0.01257、FOM 0.01127。

## 重新生成派生文件

安装 `poppler-utils` 后，在仓库根目录执行：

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
