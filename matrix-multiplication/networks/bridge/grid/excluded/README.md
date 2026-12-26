# Excluded dense trial

At 10,240 the finite selector returns one grid with digit length 32, weight parameter 5 and leaf side 5. This experimental prefix instead used a signed split above seven grids with digit length 16, weight parameter 3 and leaf side 10. The resulting circuit meets the scalar inequality but changes the prescribed products.

The entire session is excluded from the selected comparisons and the all-orders table, including the apparent 27.71% saving over ten signed levels. The [raw record](prefix-10240.json) and [source snapshot](prefix.py.txt) document the substitution. The [audit](../replay.py) checks the archived source hash and verifies the discrepancy. The source snapshot is kept as text. Fresh runs use the selector in the parent directory.
