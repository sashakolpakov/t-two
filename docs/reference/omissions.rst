.. Generated from manuscript/balanced-products.tex by docs/generate.py

.. _pairlimit:

11. Why three labels stop at a pair
===================================

One label per matrix index gives three labels. Splitting every index into two ordered digits gives six. We now ask what prevents the smaller grid from doing more work per point. The restriction below applies to a single, separable evaluation grid. It allows different sections in every occurrence of every label.

Model.
^^^^^^

Fix :math:`t\ge2`. For each task use one permutation of three labels as the omissions in the left, right and test slots. The other two labels in each slot index its two independent matrix digits. Each label has :math:`m=t+1` points and a fixed nonsingular diagonal matrix of real weights :math:`W`. Omitted sections are constant one. Every active occurrence has a real :math:`m` by :math:`t` matrix of sections. For each matched pair :math:`U,V` on a diagonal task require :math:`U^T W V=I_t`. Take tensor products over the active labels, sum the tasks in each slot, then contract the three sums with the product weights. Count one block product at every point where all three slot forms are nonzero. This counts a particular evaluation rule and allows no additional corrections or subsequent decomposition of its terms.

.. container:: theorem
   :name: pairsharp

   **Theorem 7**. At most two independent products fit this model. For two, the minimum number of live points is

   .. math:: (t+1)^3-3(t+1)=t^3+3t^2-2.

   The minimum also holds for any pair of distinct terms from one standard Strassen split. At every :math:`t=2^d`, :math:`d\ge1`, this number strictly exceeds the :math:`2\cdot7^d` equal-size leaf products of two standard trees.

.. container:: proof

   *Proof.* For fixed task choices in the three slots the coefficient tensor, up to reordering digits, factors over the labels. Two active occurrences on a label give a pairing of rank at least :math:`2t-m=t-1`, by the rank inequality for a product of matrices. Thus a triple whose omissions partition the labels always survives. For independent tasks every mixed triple must vanish separately. If two tasks agree on an omission in a slot, exchanging that slot produces a mixed partition. So any two omission permutations must differ everywhere. Three such permutations, if present, give a Latin square of order three. After renaming, they are :math:`012,120,201`. Taking respectively the first, second and third slots of these rows gives the mixed partition :math:`021`.

   Now fix a pair. Each label has a common slot, active in both tasks, and two partners, each active in just one. A mixed triple has labels with one, two and three active slots. On the last, two sections :math:`U,V` come from the same task. Write :math:`u_p,v_p` for their rows. The matrices :math:`u_p^Tv_p` span at least :math:`t` dimensions, since their weighted sum is :math:`I_t` and each has rank at most one. Indeed a spanning subset of fewer than :math:`t` such matrices would be insufficient. If the three-way factor vanished, every vector of entries :math:`((u_p^Tv_p)_{ab})_p` would be orthogonal under :math:`W` to all :math:`t` columns of the third map. This confines these vectors to dimension one, a contradiction. The two-active factor is also nonzero. Hence the singleton must have weighted mean zero.

   Each of the six occurrences in common slots is a singleton for one mixed triple. Its columns therefore span the weighted mean-zero hyperplane. No row of such a map is zero, since every weight is nonzero. A partner has rank :math:`t`, so at most one row can vanish. Independence of the two task forms in each slot means that slot vanishes only if both its partners vanish, at fixed values of two different labels. Each slot can therefore remove at most one line of :math:`m` points.

   To attain the bound use unweighted points :math:`0,\ldots,t`. Both common maps have columns :math:`e_i-e_0` for :math:`1\le i\le t`. Use :math:`e_i` for the first task’s partner and :math:`e_i-\mathbf1_{i=1}\mathbf1` for the other’s. Both pair to the identity, and all singletons sum to zero. The partners vanish at 0 and 1 respectively. Two deleted lines assign different values to their shared fixed label, so the three lines are disjoint. Distinct Strassen terms are independent in each slot as a pair, giving the same argument by linear projection. Finally the excess at :math:`d=1,\dots,5` is respectively :math:`4,12,16,60,2224`, and :math:`8^6>2\cdot7^6` settles all :math:`d\ge6`. ◻

.. container:: theorem

   **Theorem 8**. Even a choice of three distinct terms from a single standard Strassen split cannot be evaluated together in the model above.

.. container:: proof

   *Proof.* For every choice of three, the corresponding outer forms are linearly independent in at least two slots. All pairs are independent in every slot. Both statements follow by row reduction on the seven forms in Section 1, including the output coefficients as test forms. Call the independent slots :math:`A,B` and the third :math:`C`. Let :math:`T_{ijl}` be the digit tensor for choices :math:`i,j,l` in the three slots. Project on the outer forms :math:`A_i,B_i` and subtract the correct diagonal. Independence of the other two :math:`C` forms gives :math:`T_{iil}=0` for :math:`l\ne i`. Thus the omissions in :math:`C` must all be different, since a partition cannot vanish. Rename labels so that they are :math:`i` in row :math:`i`. Write :math:`(\alpha_i,\beta_i,i)` for that row.

   In :math:`T_{iil}` with :math:`l=\alpha_i` the singleton is :math:`B_i` on :math:`\alpha_i`. The other factors are nonzero by the previous proof. Thus :math:`B_i` is centered there, meaning its columns have weighted mean zero. Likewise :math:`A_i` is centered on :math:`\beta_i`. For :math:`i\ne j` with :math:`\alpha_i\ne\beta_j` there is a unique :math:`k` completing the partition, so :math:`T_{ijk}\ne0`. Projecting onto :math:`A_i,B_j` gives :math:`\sum_l C_l\otimes T_{ijl}=0`. This is impossible if the :math:`C` forms are independent. Otherwise their only dependence up to scale has all three coefficients nonzero. The three tensors :math:`T_{ijl}` must therefore be nonzero and proportional.

   If :math:`\alpha_i=\alpha_j`, then :math:`\alpha_i\ne\beta_j` but :math:`T_{ij,\alpha_i}=0` by centering of :math:`B_j`. The same argument with :math:`A_i` rules out :math:`\beta_i=\beta_j`. Hence :math:`\alpha,\beta` are the two opposite three-cycles. Take :math:`j=\alpha_i` and :math:`k=\beta_i`. Then :math:`\beta_j=i` and :math:`\alpha_j=k`. Both :math:`A_i` and :math:`B_j` are centered on :math:`k`. Flatten the tensor with their two :math:`k` digits on one side and all remaining digits on the other. For :math:`T_{ijk}` this gives rank one, since :math:`C_k` omits :math:`k`. For :math:`T_{iji}` all three maps are active on :math:`k`.

   The :math:`t+1` row outer products of the two centered maps are independent. In each map the first :math:`t` rows are a basis and the last is a linear combination with every coefficient nonzero. In these bases the first :math:`t` outer products are diagonal units and the last has nonzero off-diagonal entries. Contracting their full-column-rank matrix with :math:`W` and the third map gives flattening rank :math:`t`. The factors on the other labels are nonzero by the required proportionality. This contradicts rank one. ◻

What the restriction leaves open.
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The two-task minimum at :math:`t=8` is 702 instead of 704, giving 2449 leaves with the remainder, still above 2401. Increasing the number of labels changes the combinatorics. For example, six independent tasks on two digits per index can use the omission rows

.. math::

   \begin{array}{ccc@{\quad}ccc}
   01&23&45&02&14&35\\
   03&25&14&12&45&03\\
   23&15&04&34&02&15
   \end{array}

where each half-row is a task. Only diagonal triples partition the six labels, as checking :math:`6^3` choices shows. With the :math:`t+2` point sections of Section :ref:`7 <sixcase>`, repeated omissions vanish. This is a different grid from the eight dependent tasks of that section. The restriction proves no general minimum on the number of torsors. The integer checker ``check_pair_limit.py`` expands the split-pivot construction through :math:`t=6` and verifies the finite omission and independence checks.

.. _why-six:

Why six labels for eight block products?
----------------------------------------

In Section :ref:`7 <sixcase>` we assigned two digits to each of three indices. That explains where the number six came from. It leaves open whether a more economical assignment would have worked just as well. We can answer a precise version of this question before choosing any weights.

Take eight indexed rows. In each row partition the same set of labels into three nonempty omission sets of sizes :math:`a,b,c`, fixed across rows. Choose a row separately for each slot. Write :math:`P` for the number of the :math:`8^3` ordered choices whose three selected sets partition the labels. Rows may coincide. The eight diagonal choices always count. A choice counted by :math:`P` may still cancel against another one. Thus :math:`P-8` counts the mixed terms we have left to deal with.

.. container:: theorem
   :name: partition-min

   **Theorem 9**. The following minima hold, up to permutation of the slots. In the last row the eight edges in each slot must be distinct and two vertices must meet every edge of that slot. The vertices may differ between slots.

   .. container:: center

      ======================================== ================= ===========
      Omission sizes                           Minimum :math:`P` Mixed terms
      ======================================== ================= ===========
      :math:`1,1,1`                            116               108
      :math:`1,1,2`                            64                56
      :math:`1,1,3`                            40                32
      :math:`1,2,2`                            26                18
      :math:`2,2,2`                            10                2
      :math:`2,2,2` with two covering vertices 16                8
      ======================================== ================= ===========

.. container:: proof

   *Proof.* Here is a finite enumeration, including the reductions needed to repeat it. With at most five labels one slot is a singleton. Put it first. Rename labels so their multiplicities :math:`m_i` in that slot decrease weakly. For each partition of 8 into that many nonnegative parts, choose, separately for each :math:`i`, a multiset of :math:`m_i` subsets of size :math:`b` of the other labels. These are the second omissions. Take complements of their unions with :math:`\{i\}` for the third. Every table occurs up to row and label permutations.

   Let :math:`B_j,C_k` be the resulting multiplicities of sets in the last two slots. For disjoint :math:`j,k`, put :math:`W_{jk}=m_i` for the unique remaining label :math:`i`. Put :math:`W_{jk}=0` otherwise. The choice of rows is independent, so :math:`P=B^TWC`. To make the count reproducible, start with a bound of 513. List the weakly increasing frequency tuples in lexicographic order, reverse each tuple to get :math:`(m_i)`, and skip a tuple when :math:`\sum_i m_i^2` reaches the current bound. Indeed, choosing the same row twice in the last two slots already gives that many choices. Minimize over the remaining multisets. The four rows of the table require respectively 292, 7629, 89058 and 1613820 evaluations. For example, a minimizer for :math:`(1,2,2)` uses the following rows with the indicated multiplicities.

   .. math::

      \begin{array}{c|ccccc}
      \text{first}&0&1&2&3&4\\
      \text{second}&12&03&04&14&23\\
      \text{third}&34&24&13&02&01\\
      \text{multiplicity}&2&2&2&1&1
      \end{array}

   Now take six labels with omissions of size two. Repeating an edge in any slot produces two mixed choices by exchanging that slot between the two rows. To exclude :math:`P<10` we can therefore take eight distinct edges per slot. Form all :math:`\binom{15}{8}=6435` families of eight edges. For the first family keep only the lexicographically least member of each orbit under the 720 label permutations. This leaves 24 representatives. Try every second family for each of them.

   For a disjoint pair :math:`x,y` of edges from the first two families, enter :math:`(x,y)` on the list for the complementary edge :math:`z`. Choosing eight third edges gives a cost equal to the sum of their list lengths. To form the diagonal rows we must select one pair per list, using each first and second edge exactly once. A cost below ten requires seven lists of length one. For each choice of seven such lists discard it if either coordinate repeats. The remaining first and second edges must be disjoint and the list for their complement must have length at most two. None of the :math:`24\cdot6435` cases admits such a completion.

   For the upper bound use the following table. Codes are written as :math:`c_0+2c_1+4c_2` in the notation of Section :ref:`7 <sixcase>`.

   .. math::

      \begin{array}{c|rrrrrrrr}
      \text{row}&0&1&2&3&4&5&6&7\\
      \hline
      O_0&01&02&12&03&13&34&25&45\\
      O_1&23&14&34&15&25&05&04&01\\
      O_2&45&35&05&24&04&12&13&23\\
      \text{code}&0&1&2&5&3&4&6&7
      \end{array}

   The only mixed choices are :math:`(2,6,1)` and :math:`(4,5,3)`. Their codes differ in each slot precisely in the bit ignored by that slot. The permutation :math:`(2\ 3)(4\ 5)` carries the three omission sets of each source row to those of the corresponding target row. Order the digits increasingly in each source row and carry this order to its target. Negating both input contributions of row 2 preserves the diagonal and reverses one mixed sign. Thus the ten-term example also gives a matrix product.

   Finally, two covering vertices meet nine edges in all. Deleting one leaves two types up to relabeling, according as we delete the edge joining the vertices or an edge to an outside vertex. Form the 135 distinct families by trying every pair of vertices and every deletion. Fix either type in the first slot and try all :math:`135^2` choices for the other two. For each choice sort the eight lists above by length. Visit them in that order, branching over every pair that uses neither a previously used first edge nor a previously used second edge. Keep the sum of the list lengths only if all eight lists can be visited. The least sum is 16, attained by Section :ref:`7 <sixcase>`. ◻

Why accept eight mixed terms when we can get away with two? A sum of leaves omitting a common label is independent of the coordinate at that label. Two covering vertices let us form two such sums and combine them only at the end. The extra mixed terms buy this freedom in the linear maps. The theorem concerns the partition test. It gives no lower bound on tensor rank.

.. _seventh:

What does the seventh label buy?
--------------------------------

The ten-term example still needed two of its terms to cancel. Suppose we want to change the eight products independently. Now every mixed choice must fail the partition test. How many labels do we need?

.. container:: theorem

   **Theorem 10**. For eight rows with fixed positive omission sizes, the smallest number of labels giving exactly eight partitions is seven. If each column must also admit a two-vertex cover, the minimum is eight.

.. container:: proof

   *Proof.* A repeated omission in a column lets us substitute one row for another in a diagonal choice. Thus all eight omissions in each column must be distinct. A singleton column is impossible on fewer than eight labels. Theorem :ref:`9 <partition-min>` rules out the remaining case on six. The following two witnesses use seven and eight labels respectively. Each vertical column is one row of the omission table.

   .. math::

      \begin{array}{c|rrrrrrrr}
       O_0&12&13&14&15&23&26&34&35\\
       O_1&34&06&03&36&45&35&05&46\\
       O_2&056&245&256&024&016&014&126&012\\ \hline
       O'_0&23&24&26&27&35&45&56&57\\
       O'_1&145&015&457&045&467&067&014&146\\
       O'_2&067&367&013&136&012&123&237&023
      \end{array}

   Checking all :math:`8^3` triples in each table leaves only the diagonal. The primed columns have covers :math:`25,04,03`, in order.

   It remains to exclude two covers on the pair columns of a :math:`(2,2,3)` table on seven labels. Normalize a first cover to :math:`01`. Choose eight of the eleven incident edges and keep one family per orbit under the :math:`2!\,5!` permutations preserving this pair. There are six representatives. In the second column try all :math:`\binom72\binom{11}8=3465` choices of cover and family.

   For each pair of families form an eight by eight zero-one array. Mark :math:`(x,y)` if the edges are disjoint and their union occurs exactly once among all disjoint pairs. A diagonal row must use a marked entry. Otherwise its complementary triple would also complete another pair, giving a mixed partition. Conversely a perfect matching of marked entries supplies the required eight triples by complementation. None of the 20790 arrays has one. For a short exhaustive check start with the empty set of used columns. For each successive row replace every current set :math:`S` by all :math:`S\cup\{j\}` with :math:`j\notin S` marked in that row. The collection is empty after eight rows in every case. ◻

.. _nine-grid:

Using nine labels for a larger block split
------------------------------------------

The preceding result solves a problem about eight products. It also suggests a reason to change the problem. With nine labels we can split each index into three blocks and put all 27 ordinary block products on the same grid. This makes each individual product smaller. Whether it pays depends on the cost of forming the sums.

Use the following omission triples. Read from left to right across each line, three rows of the support per line.

.. math::

   \begin{array}{ccc|ccc|ccc}
   027&135&468&234&167&058&368&147&025\\
   578&016&234&138&456&027&024&157&368\\
   178&025&346&567&034&128&026&578&134\\
   048&125&367&235&078&146&135&278&046\\
   018&267&345&067&458&123&034&156&278\\
   124&378&056&245&038&167&167&045&238\\
   246&035&178&357&246&018&458&236&017\\
   267&013&458&347&068&125&356&478&012\\
   014&237&568&038&146&257&145&238&067
   \end{array}

Number these rows :math:`c+3r+9h` from zero. Row :math:`(c,r,h)` reads :math:`A_{rh},B_{hc},Z_{rc}`. The three omissions specify respectively the column, row and inner digits, in increasing order within a triple. Give each label the even-:math:`t` weighted sections of Section :ref:`7 <sixcase>`. A check of the :math:`27^3` unions finds 27 partitions. The same zero-mean argument therefore gives exactly the desired contraction, with all row signs positive. For a fixed slot and a fixed index the omitted slot determines the section. Thus all occurrences of a given block can use one transform, regardless of where its digits land. There are nine such transforms per slot.

Here are the counts needed to repeat the construction. Write :math:`z=t-1`. A point has either an ordinary value on a label, with multiplicity :math:`z`, or one of the three exceptional values :math:`s`. In slot :math:`s` a row is present if its omission contains all labels at value :math:`s`. Keep the point if every slot has a present row. Let :math:`R` count kept points and :math:`H_s` count additions joining the transformed blocks in slot :math:`s`.

In the three slots use the covers :math:`0347,3567,1256`, respectively. Assign each row to the first member of its cover that it omits. Within a group split off the rows omitting the most frequent label that occurs in some but not all remaining omissions, breaking ties by smaller label. Recurse on both children until singletons. Combine the four groups from left to right. At each join intersect the omissions of all descendant rows to obtain :math:`O`. Count an addition when both children have a present row at a kept point, filling the coordinates of :math:`O` with ordinary values. Since this filling can only increase availability, it tests exactly whether the projected address has a completion. A pattern with :math:`d` ordinary values then contributes :math:`z^{d-|O|}` to the join and :math:`z^d` to :math:`R`. Enumerating the :math:`4^9` patterns gives the following coefficients in ascending powers of :math:`z`.

.. container:: center

   =========== == ==== ==== ===== ===== ===== ==== === == =
   \           0  1    2    3     4     5     6    7   8  9
   =========== == ==== ==== ===== ===== ===== ==== === == =
   :math:`R`   27 1403 7988 16045 14842 7280  2013 318 27 1
   :math:`H_0` 0  607  7386 22340 27104 16027 5080 883 80 3
   :math:`H_1` 0  590  7377 23006 28573 17121 5456 943 84 3
   :math:`H_2` 0  631  7716 23689 28904 17031 5354 919 82 3
   =========== == ==== ==== ===== ===== ===== ==== === == =

The six axes of each transformed block cost :math:`t-1` additions per fibre. Thus the three forward charges are :math:`F_s=H_s+9(t-1)((t+1)^6-t^6)`. Reversing the test map adds :math:`R-9t^6` by the edge count of Section :ref:`7 <sixcase>`. For order :math:`n`, pad to :math:`3t^3m` with :math:`m=\lceil n/(3t^3)\rceil`. If :math:`C` is the point product cost, the resulting bound is

.. math:: R C(m)+m^2(F_0+F_1+F_2+R-9t^6).

.. _crossover:

Where nine beats six
--------------------

We give both constructions the option to apply standard Strassen before the grid and at its points. Define :math:`C(1)=1` and for :math:`u>1` put :math:`v=\lceil u/2\rceil` and

.. math:: C(u)=\min\{(2u-1)u^2,\;7C(v)+18v^2\}.

A path may visit at most one grid. The six-label comparator uses the full cycle of Section :ref:`7 <sixcase>` with any integer :math:`t\ge2`, one common digit length, the stated exceptional values and no deletions. It pads to :math:`2t^2m`, :math:`m=\lceil n/(2t^2)\rceil`. We even discount its linear maps as follows.

Let :math:`R_6` be the point count for that cycle. For one slot there are

.. math:: Q=28z^2+64z^3+46z^4+12z^5+z^6

kept addresses with all eight rows present. This follows by the same pattern count, forbidding that slot’s exceptional value. A binary addition tree on the eight leaves has seven joins. At its root no label is omitted in common. At any other join at most one label is omitted in common, since the edges are distinct. The :math:`Q` addresses therefore require :math:`Q` root additions and at least :math:`\lceil Q/(t+2)\rceil` additions at each other join under the projected counting rule. We give away the transforms and subtract a further allowance for shared pair sums. Our discounted forward charge in each slot is

.. math:: D=Q+6\lceil Q/(t+2)\rceil-2(t-1)^2((t+1)^2-2).

The comparison concerns this explicit charge. It does not assert a lower bound for unrestricted circuits sharing work across joins.

.. container:: theorem
   :name: ninewins

   **Theorem 11**. For every power of two :math:`n\ge2^{18}` the nine-label construction saves at least :math:`1\%` of real operations against the discounted six-label recurrence below. The guarantee rises to :math:`5\%` at :math:`2^{19}` and :math:`14\%` at :math:`2^{24}`.

.. container:: proof

   *Proof.* For :math:`n=2^e` let :math:`B_e` be the minimum of :math:`C(n)`, the outer split :math:`7B_{e-1}+18(n/2)^2` when :math:`e>0`, and all

   .. math:: G(n,t)=R_6 C(m)+(3D+R_6-4t^4)m^2 .

   The last term retains the test transposition adjustment. The adjusted cost :math:`B_e+6n^2` multiplies by seven under an outer split. For :math:`e\ge14` we claim

   .. math:: B_e+6\cdot4^e=7^{e-14}(1841630088640+6\cdot4^{14}).

   Here are finite instructions and bounds for checking the claim. For :math:`e=0,\ldots,34` evaluate the recurrence in order, trying :math:`t=2,\ldots,4095`. Use

   .. math:: R_6=16+168z+372z^2+312z^3+114z^4+18z^5+z^6 .

   At :math:`e=14` the minimizing grid has :math:`t=32`. Each subsequent minimum through :math:`e=34` is attained by the outer split. To check that the search ends, put :math:`p=\log_2 7`, so :math:`14/5<p<45/16`. Induction gives :math:`C(m)\ge m^p` and :math:`C(m)+6m^2\ge(19/5)m^p`. For the latter, the classical case follows by minimizing :math:`(2m+5)/m^{13/16}` over positive integers. The derivative changes sign at :math:`65/6`, so check 10 and 11. For a padded split :math:`m\le2v`, use :math:`7C(v)+18v^2+6m^2\ge(19/5)(2v)^p-6((2v)^2-m^2)`. The right side is at least :math:`(19/5)m^p` for :math:`m\ge2`, by monotonicity of :math:`(19/5)x^p-6x^2` there.

   For :math:`t\ge4096` the ratio :math:`(t-1)^6/(2t^2)^{45/16}` is increasing and already exceeds :math:`2.8`. This excludes those grids for :math:`e\ge14`. For smaller orders their point count alone exceeds the classical bill. For :math:`2\le t<4096` verify the integer inequalities :math:`(1000R_6)^{16}\ge734^{16}(2t^2)^{45}` by substitution. When :math:`e\ge35` we have :math:`m\ge1024`, so even the point products alone cost at least

   .. math:: 0.734(19/5-6/256)n^p>2.77n^p.

   The claimed adjusted cost divided by :math:`7^e` is less than :math:`2.72`. The two bounds exclude every new grid, and the bound on :math:`C` excludes a new classical or pure Strassen minimum. This proves the claim.

   Finally use the following three nine-label schedules. The last column is the full cost before adding :math:`6n^2`.

   .. container:: center

      ========= ========= ========= ============ =====================
      :math:`e` :math:`t` :math:`m` :math:`C(m)` Operations
      ========= ========= ========= ============ =====================
      18        18        15        6525         4344211103721075
      19        18        30        49725        29134234163625300
      24        26        319       41403100     442952113927091213723
      ========= ========= ========= ============ =====================

   Adding :math:`6n^2` to both sides still leaves the three stated percentage margins. Repeating the outer split preserves the adjusted ratios, and removing the common positive adjustment can only improve the savings. ◻

The larger grid wins here because it carries more products. The theorem says nothing about how much memory a device would need for its intermediate sums. The following GPU experiments use much smaller matrices.
