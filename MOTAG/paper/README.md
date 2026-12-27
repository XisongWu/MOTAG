# MOTAG manuscript figures and tables

See index.csv for all 32 items. Run reproduce.py with Python 3.8, NumPy, pandas, SciPy, Matplotlib 3.7, Pillow, lxml and Arial fonts. Use a new output directory for each run.

    & $py -B ./paper/reproduce.py --inputs /path/to/inputs --out /path/to/new-output
    & $py -B ./paper/reproduce.py --inputs /path/to/inputs --out /path/to/subset --only Fig3 FigS1 TableS8

These commands illustrate arguments. Set $py to the absolute path of the reference interpreter. The complete input bundle is needed even for a subset because the runner checks lock.json before drawing. Its default location is ../_local/phase7/inputs. Distribution of the data is pending review. A checkout without the bundle cannot render these exhibits. Preserve file bytes when unpacking.

The runner uses temporary copies and exports PDF, PNG and available SVG files, plus CSV and HTML tables. Fig1 is a reference PDF. Fig2 uses the pre-edit layout with a different panel d icon and PNG resolution. FigS4–S7 use the final numbering. The remaining charts are drawn from archived intermediate results. Some labels, summaries and annotations are embedded in the historical plotting scripts. The runner does not train models or independently recompute all experimental statistics.

The cells.csv source column marks extracted labels, manuscript-only values, previously checked experimental values and missing entries. Table2 and TableS1 retain submitted averages. TableS1 also retains submitted driver percentages. TableS8 computes percentage-point differences from paired fold scores. Tables S9–S11 use the phase 6 outputs ordered to match the manuscript. Word styling, captions and footnotes are outside the CSV comparison.

For local review only, run verify.py with the full output directory as its positional argument. It writes ../_local/phase7/verification.csv and requires the private references. It checks PNG pixels, the Fig1 PDF hash and CSV cells. Known exceptions are separately flagged. Fig2 is checked against a previously reviewed redraw. The number-region test checks the RGB difference bounds and all SVG text. PDF hashes are recorded for provenance. PDF timestamps and embedded metadata can vary.



For a separate checkout, pass --reference-root with the directory containing reference, expected and baseline.json, and --report with a writable CSV destination. Use a new report for each run.
