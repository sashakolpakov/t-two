.. Generated from manuscript/balanced-products.tex by docs/generate.py

19. What the comparisons tell us
================================

We began by asking when to spend additions twice. At order 10240 the useful distinction was between a sum that draws on most of the input and one that can be rebuilt from a few nearby blocks. Storing the first kind let us leave the output whole. Rebuilding the second cost 5000 operations per position in the input maps. That was less than a third of the extra work of four horizontal strips. The product kernel itself did not have to change.

The six-torsor calculation answers a related question at an earlier stage. There we accepted eight mixed terms when two would have sufficed. In return, two partial sums sufficed in each slot. The common issue is where intermediate sums can be shared. The evidence differs. The partition count is exact in its stated model. The time advantage was measured on one device, at one large order, against the particular implementations described above. The small-order reversal and the larger numerical error give two reasons to keep the choice of algorithm open.
