LABELS = {}
XLIMS = {"intervention": [(0.08, 1500), (0.12, 900)], "family": [(0.13, 30), (1.7, 900)]}
YLIM = (0.205, 0.465)
LEFT_A = {
 "iMF-B/2|train#n": (8, 6, "left", 0), "iMF-XL/2|base#n": (-9, 0, "right", 0), "GAT-S/2|train#n": (9, 4, "left", -1),
 "GAT-B/2|train#n": (0, -12, "center", -1), "GAT-XL/2|base#n": (-9, -9, "right", 0), "Drifting-B|base#n": (-4, 10, "left", 0),
 "Drifting-L|base#n": (4, -13, "left", 0), "SiT-S/2|train#n": (-7, 3, "right", -1), "SiT-B/2|train#n": (-7, -6, "right", -1),
 "SiT-XL/2|base#n": (-9, 0, "right", 0)}
RIGHT_A = {
 "iMF-B/2|cfg#n": (4, 11, "left", 0), "iMF-B/2|cfg": (6, -9, "left", 1), "iMF-XL/2|cfg#n": (9, 7, "left", 0), "iMF-XL/2|cfg": (6, 11, "left", 1),
 "GAT-XL/2|truncation#n": (8, 6, "left", 0), "GAT-XL/2|truncation": (8, -2, "left", 1),
 "SiT-XL/2|correction#n": (3, -11, "center", 4), "SiT-XL/2|correction": (3, -22, "center", 4),
 "SiT-S/2|steps#n": (8, 3, "left", 4), "SiT-S/2|steps": (8, 0, "left", 0), "SiT-B/2|steps#n": (8, -1, "left", 4),
 "SiT-XL/2|cfg#n": (7, 9, "left", 0), "SiT-XL/2|cfg": (7, -1, "left", 0)}
LABELS[("intervention", "full")] = {"Training longer & model size": LEFT_A, "Inference tricks": RIGHT_A}
LEFT_B = {k: v for k, v in RIGHT_A.items() if k.startswith("SiT")}
RIGHT_B = {
 "iMF-B/2|train#n": (6, 9, "left", 0), "iMF-XL/2|cfg#n": (15, -20, "left", 0), "iMF-XL/2|cfg": (0, -11, "center", 1),
 "iMF-B/2|cfg": (7, -3, "left", 1), "GAT-S/2|train#n": (9, 4, "left", -1), "GAT-B/2|train#n": (9, 0, "left", -1),
 "GAT-XL/2|truncation#n": (9, -8, "left", 0), "GAT-XL/2|truncation": (8, -2, "left", 1),
 "Drifting-B|base#n": (5, 10, "left", 0), "Drifting-L|base#n": (8, -4, "left", 0)}
LABELS[("family", "full")] = {"SiT": LEFT_B, "iMF, GAT and Drifting": RIGHT_B}
WIDTH_RATIOS = {}
STACK_HEIGHT = {"intervention": 6.0, "family": 5.8}   # added lower-panel room for the released XL CFG trail
STACK_RATIO = {"intervention": (1, 1.66), "family": (1, 1)}   # keeps the top panel's physical height while enlarging the lower panel

# ---- one column, stacked (half a page). Each panel has its own x range. ----
XLIMS[("intervention", "col")] = [(0.06, 2200), (0.09, 900)]
XLIMS[("family", "col")] = [(0.13, 30), (2.0, 700)]
_A_TOP = {
 "iMF-B/2|train#n": (8, 6, "left", 0), "iMF-XL/2|base#n": (-9, 0, "right", 0), "GAT-S/2|train#n": (9, 4, "left", -1),
 "GAT-B/2|train#n": (6, 4, "left", -1), "GAT-XL/2|base#n": (-9, -9, "right", 0), "Drifting-B|base#n": (-4, 10, "left", 0),
 "Drifting-L|base#n": (7, -8, "left", 0), "SiT-S/2|train#n": (-8, 0, "right", -1), "SiT-B/2|train#n": (-8, 0, "right", -1),
 "SiT-XL/2|base#n": (-9, 0, "right", 0)}
_A_BOT = {
 "iMF-B/2|cfg#n": (4.0, 11.0, 'left', 0),
 "iMF-XL/2|cfg#n": (9.0, 7.0, 'left', 0),
 "GAT-XL/2|truncation#n": (8.0, 6.0, 'left', 0),
 "GAT-XL/2|truncation": (7.727, -2.071, 'left', 1),
 "SiT-S/2|steps#n": (7.0, 12.124, 'left', 4),
 "SiT-S/2|steps": (15.455, 4.141, 'left', 0),
 "SiT-B/2|steps#n": (-6.0, -18.0, 'right', 4),
 # the two SiT-XL/2 trails are each named AT their own trail (solid released-CFG trail on its left, dotted correction trail on its right), no shared leaders
 "SiT-XL/2|cfg#n": (-22.0, 5.0, 'right', 2),
 "SiT-XL/2|cfg": (-22.0, -5.5, 'right', 2),
 "SiT-XL/2|correction#n": (16.0, -17.0, 'left', 4, 'leader'),
 "SiT-XL/2|correction": (16.0, -28.0, 'left', 4),
}
# per-dot setting values of the inference-trick trails (key "name|kind@dot index": dx, dy, ha); placed with a character of air by a search
# that also requires each label's nearest mark to be its own dot, then frozen here
_A_BOT_VAL = {
 "iMF-B/2|cfg@1": (5.0, 0.0, 'left'),
 "iMF-XL/2|cfg@1": (2.071, 7.727, 'left'),
 "SiT-S/2|steps@1": (3.536, 3.536, 'left'),
 "SiT-B/2|steps@1": (-5.0, 0.0, 'right'),
 "GAT-XL/2|truncation@0": (-2.071, -7.727, 'right'),
 "GAT-XL/2|truncation@1": (-5.657, 5.657, 'right'),
 "SiT-XL/2|correction@0": (5.5, 0.0, 'left'),
 "SiT-XL/2|correction@1": (4.83, 1.294, 'left'),
 "SiT-XL/2|correction@2": (5.196, 3.0, 'left'),
 "SiT-XL/2|correction@3": (6.062, 3.5, 'left'),
 "SiT-XL/2|correction@4": (5.196, 3.0, 'left'),
 "iMF-B/2|cfg@0": (-3.464, 2.0, 'right'),
 "iMF-XL/2|cfg@0": (13.856, -8.0, 'left'),
 "SiT-S/2|steps@4": (5.0, 0.0, 'left'),
 "SiT-S/2|steps@0": (4.6, 2.0, 'left'),
 "SiT-B/2|steps@0": (-4.33, -2.5, 'right'),
 "SiT-B/2|steps@4": (5.5, 1.0, 'left'),
 "SiT-XL/2|cfg@0": (-3.0, 10.0, 'center'),
 "SiT-XL/2|cfg@1": (-5.5, 0.0, 'right'),
 "SiT-XL/2|cfg@2": (-5.5, 0.0, 'right'),
 "SiT-XL/2|cfg@3": (-5.5, 0.0, 'right'),
 "SiT-XL/2|cfg@4": (-6.0, -4.5, 'right'),
}
LABELS[("intervention", "col")] = {"Training longer & model size": _A_TOP, "Inference tricks": {**_A_BOT, **_A_BOT_VAL}}
RIGHT_B_COL = {**RIGHT_B, "iMF-XL/2|cfg#n": (15, -19, "left", 0)}   # below-right of its own dot, under the dashed link; the white halo keeps it readable where the link grazes it
RIGHT_B_COL["GAT-B/2|train#n"] = (9, 0, "left", -1)
LABELS[("family", "col")] = {"SiT": LEFT_B, "iMF, GAT and Drifting": RIGHT_B_COL}
YLIM_STACK = {"intervention": [(0.285, 0.43), (0.205, 0.475)], "family": [YLIM, (0.235, 0.425)]}   # the stacked left panel of A is tightened to its data
