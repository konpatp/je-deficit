D.1.1 NORMALIZED PATH STRETCH ILLUSTRATION

Run from the paper root in the lipdiff environment:
  python make_figures.py path-stretch-geometry
or:
  python figure_sources/d1_sensitivity_illustration.py --output figures

The figure is one column wide. The supplied illustration is embedded intact,
at its native pixel resolution. Its original raster artwork is preserved in
data/d1-sensitivity-illustration.png; no models or datasets are needed.

Edit titles and positions in data/d1-sensitivity-layout.json. The Python source
controls the column-width canvas and the artwork placement. To change the
interior artwork, replace the supplied PNG or provide a revised vector source.

Top: latent distributions and successive interpolation points.
Middle: illustrative corresponding decoded images.
Bottom: the corresponding points in Inception feature space.
The left example moves between semantic classes; the right stays within one
class. The schematic illustrates high versus low normalized path stretch;
the distributions and image correspondences are not empirical measurements.
