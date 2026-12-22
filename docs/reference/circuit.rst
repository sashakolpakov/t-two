.. Generated from manuscript/balanced-products.tex by docs/generate.py

.. _cert:

A. The order-four circuit
=========================

For each slot :math:`A,B,C` start with wires 1 through 16 in row-major order. Each token before the equals sign creates one new wire, starting at 17. For example ``-17+9`` adds the negative of wire 17 to wire 9. The prefixes ``h`` and ``t`` multiply a wire by :math:`1/2` and 3. After the equals sign read 48 signed wire numbers in term order. Thus the following lists define the coefficient matrices without any external tensor file.

::

   A
   2+11 8-13 9+15 7-12 1+14 17-18 4-6 4+6 9-15 17+18
   1-14 7+12 12-15 7-9 9-14 4+14 4+7 6-12 1+15 1+6
   11+13 8-11 11-16 20-21 2-8 5-11 10-13 2+16 24+25 3+8
   8-10 3+13 27+28 8+11 2+5 2+8 19+23 2-13 11-13 2+13
   h19 h37 57-58 h20 h38 60+61 29-39 h22 h40 64+65
   h23 h41 -67-68 h30 h42 70+71 -31+43 32+44 h26 h45
   -75+76 h33 h46 -78-79 34+47 h35 -33+46 -60+61 h29 h48
   -82-86 h49 75+88 30-42 -34+47 h28 h50 92-93 h32 h36
   h51 -96+97 h24 h52 -99+100 h53 64+102 67-68 h27 h54
   -105-106 -64+102 h25 h55 109-110 h21 h56 -112+113 -112-113 h34
   57+58 75-88 -75-76 h44 -95+120 -36-51 31+43 -64+65 35-48 -105+106
   h39 85+127 109+110 -99-100 92+93 h31
   =
   59 62 63 66 69 72 73 74 77 80
   81 82 83 84 85 87 89 90 70 91
   94 -95 98 101 103 104 107 108 111 114
   115 -116 117 118 119 121 122 -96 123 124
   125 126 128 -78 129 130 131 132

::

   B
   12-16 1-9 2+6 7+15 4-8 5-13 10+14 3+11 7-15 17-21
   18+22 19-23 2-6 20-24 1+9 19+23 12+16 20+24 18-22 17+21
   3-11 25+26 29-30 5+13 31-32 25-28 10-14 33-34 29+35 4+8
   27+33 31+36 h37 h38 49-50 h27 h28 52+53 -14+15 h17
   h39 56-57 h40 h41 59+60 1+2 h6 h7 -63+64 -13+16
   h18 h42 67+68 9+12 -5-6 12+67 h24 72-73 -9+10 h43
   57+76 -15+56 h23 78+79 9-12 h19 h44 -82+83 2+3 2+67
   86+73 -63-64 h45 76-89 h20 16-91 h22 92+93 1-2 52-53
   91+60 h26 h35 -98+99 h46 -83-101 -67+50 -49-68 h30 h36
   105+106 h47 -101+108 -6-91 110-93 h32 h34 -112+113 -56-89 h48
   91-116 15-16 1+4 -1+82 h21 120-121 7+8 -82-108 -11+12 -98-99
   15+16 9+56 128-79 -105+106 -59+116 112+113 7-82 133-121
   =
   51 54 55 58 61 62 65 66 69 70
   71 74 75 77 80 81 84 85 87 88
   90 94 95 96 97 100 102 103 104 107
   109 111 114 115 117 118 119 122 123 124
   125 126 127 129 130 131 132 134

::

   C
   1+5 4+16 8+12 9+13 2-14 3-7 6-10 11-15 2+14 3+7
   6+10 11+15 17+20 18+19 21-23 22+24 21+23 18-19 22-24 4-16
   17-20 9-13 1-5 8-12 9+10 25+27 26+28 29+30 5-8 31+32
   1-4 2+3 9-10 34+35 14+15 29-30 5+8 25-27 38-39 33-37
   34-35 36-40 38+39 14-15 26-28 36+40 31-32 33+37 11-12 65-41
   h42 h43 -67+68 h44 69+70 h46 45-72 -47+48 h50 -49+75
   t9 -77-13 78+17 79-19 80-36 -6-7 82-45 t8 -84-12 85-18
   86-22 87-28 h52 51-89 t10 -6+91 92-21 93-24 94-26 6-7
   96+53 t4 -98-16 99+17 100+19 101+38 h54 75-103 h55 104-105
   3+4 h56 107+108 103-105 h57 110+111 13-16 113-51 -41+111 -11-12
   116-49 h58 72-118 h59 119+120 13+16 122-60 t3 124-7 125+21
   126-24 127+27 h61 -108-129 h62 130-131 h63 53-133 3-4 h64
   135+136 t14 2-138 139+20 140-23 141+39 70-60 118+120 144+133 t5
   1+146 147+20 148+23 149-25 -129+131 151-136 47+48 67+68 154-89 t15
   11-156 157-18 158+22 159+40
   =
   66 71 -8 73 74 33 32 -4 76 -29
   3 81 5 83 88 -37 90 -10 95 -35
   97 102 31 106 109 112 114 115 117 121
   123 128 132 134 137 -34 -14 142 15 143
   9 145 -30 150 152 153 155 160

Finite certificate.
^^^^^^^^^^^^^^^^^^^

Let :math:`X_{si}` be twice the coefficient matrix of output :math:`i` of program :math:`s`, and :math:`N_{si}=\sum_{ab}(X_{si})_{ab}^2`. The following integer identities can be checked by substitution. Use doubled coordinate vectors for the initial wires and exact integer halving for ``h``. For all :math:`1\le a,b,c,d,e,f\le4` the 4,096 entries satisfy

.. math::

   \sum_{i=1}^{48}(X_{0i})_{ab}(X_{1i})_{cd}(X_{2i})_{ef}
    =8\delta_{bc}\delta_{de}\delta_{fa}.

This proves the trace identity coefficient by coefficient. Put :math:`W_i=N_{0i}N_{1i}N_{2i}`. There are 32 values :math:`512` and 16 values :math:`1024`, so :math:`\sum_i W_i/64=512`. For each :math:`s` the two matrix sums

.. math::

   \sum_i (W_i/N_{si}) X_{si}X_{si}^T
    =\sum_i (W_i/N_{si}) X_{si}^T X_{si}=8192 I_4

give the stated Grams on division by 64. For slot :math:`A`, terms :math:`3,14,5,10` have rank one and column lines generated respectively by :math:`e_3+e_4,e_2+e_3,e_1-e_2,e_1+e_2`. For :math:`B` take :math:`3,10,7,6,5`, and for :math:`C` take :math:`27,1,3,5,2`. Both latter lists give the lines of :math:`e_4,e_3,e_2,e_1,\sum_j e_j` in that order. These sets span and are connected by nonorthogonality as used in Theorem :ref:`2 <orbit>`.

Cost.
^^^^^

The three programs use respectively :math:`(80,36),(88,30),(120,24)` sums and scales. For the test program with :math:`a` sums and :math:`s` scales, reverse accumulation sends :math:`2a+s+48` contributions to :math:`16+a+s` live wires. All wires occur, and the first contribution to each is free, so the transpose uses :math:`a+32` sums and :math:`s` scales. Transposing the final index pair is a permutation. The combined cost is :math:`116+118+144+32=410`.
