# Failed matrix offset check

The first blocked MPS trial used the column as the first coordinate
of the matrix origin. All three blocked products failed the full
reference check. The eight-method run is excluded from performance
comparisons. Its original receipt and the failed offset implementation
are retained here. The other source hashes refer to files one directory
up. The corrected implementation orders the indices as row and column.
Its new receipts and the other measured methods are described in
[the GPU comparison](../vendor-check.md).
