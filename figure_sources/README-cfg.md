# CFG figures8 and9: editable sources

Fig8 uses the exact saved water-jug SiT-B/2 Euler20 interpolation. Only w1 and
w8 are shown,with no metric panels or extra captions. All17 original positions
for each row are bundled unchanged;INDICES in cfg_lowje_interpolation.py
selects nine uniformly spaced positions for legibility at one-column width.
Edit INDICES,ROW_WEIGHTS,EDGE_IN,GAP_IN and ROW_GAP_IN to adjust the grid.

Fig9 uses all10,000 paired independent noises,with w2 and w4 only. The raw
JE1 and final-displacement arrays are in data/cfg-final-intervention.npz.
It keeps the same empirical JE1-percentile coordinates,20 equal-count bins,
raw-y means/medians and interquartile bands as the research report. No
measurements or outliers are removed. Edit SCALES,COLOR_OVERRIDE,AXES,HEIGHT
and the render() line/scatter calls to change appearance. Colors preserve
the fixed sequential viridis encoding. Huge report titles,correlation
annotations,footnotes and repeated labels are deliberately omitted.

Both figures import the current manuscript tools/paper_fonts.py,register
the bundled Computer Modern fonts,and draw at the exact printed column
width. No original model,dataset,GPU or machine-specific paths are required.

Install: python -m pip install -r figure_sources/requirements-cfg.txt
Rebuild: python make_figures.py cfg-lowje-interpolation
         python make_figures.py cfg-final-intervention
Direct: python figure_sources/cfg_lowje_interpolation.py --output figures
        python figure_sources/cfg_final_intervention.py --output figures

## Native-resolution export and readable notation

Water-jug PDF/SVG tiles use interpolation="none",resample=False,so all256x256
original RGB pixels are embedded instead of a screen-DPI thumbnail. Preview
PNG is1200dpi. No left gutter is reserved:LABEL_PT=6 places each row tag in
its upper-left corner. Final-intervention axes use x_CFG(z),x_noCFG(z),and
Provided JE(z) percentile;the scatter raster layer is600dpi. Raw samples,
metric arrays,bin membership and statistics are unchanged.

## Current low-JE interpolation example (16 November 2026)

The active fig:noise-interpolation-cfg panel is now the user-selected leopard
example:SiT-B/2 EMA2M seed3279,Euler20,w1/w8,noise28807→28801.
Run `python make_figures.py cfg-lowje-interpolation`. Edit
`cfg_lowje_interpolation.py`;minimal original images and metadata are in
`data/cfg-lowje-interpolation.json` and `data/cfg-leopard/`. All17 positions
are bundled;the printed panel uses8 saved positions per row,nearest to uniform spacing.
Original RGB pixels are preserved at256x256;small labels occupy the upper-left
corner. Historical water-jug files remain available as provenance.
The scatter panel carries a common median/mean/interquartile-range legend.
