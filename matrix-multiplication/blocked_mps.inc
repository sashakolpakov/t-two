// Optional classical blocking of contiguous square matrices in native_runner.mm.
// One MPS call per triple. All offsets refer to the original row stride.
    if (shape.count == 5) {
        check(args.count == 3, @"Expected three contiguous GEMM buffers");
        NSUInteger n = positive(shape[0]), t = positive(shape[1]);
        NSUInteger i = positive(shape[2])-1, j = positive(shape[3])-1, h = positive(shape[4])-1;
        check(n%t==0 && i<t && j<t && h<t, @"Invalid GEMM tile");
        NSUInteger m = n/t;
        auto a = matrix(args[0], n, n, 1);
        auto b = matrix(args[1], n, n, 1);
        auto c = matrix(args[2], n, n, 1);
        auto op = [[MPSMatrixMultiplication alloc] initWithDevice:device
                      transposeLeft:NO transposeRight:NO resultRows:m resultColumns:m
                      interiorColumns:m alpha:1.0 beta:(h==0 ? 0.0 : 1.0)];
        check(op != nil, @"Cannot create tiled MPSMatrixMultiplication");
        op.options = MPSKernelOptionsNone;
        op.batchSize = 1;
        // Use (row, column, 0). A complete matrix product checks these offsets.
        op.leftMatrixOrigin = MTLOriginMake(i*m,h*m,0);
        op.rightMatrixOrigin = MTLOriginMake(h*m,j*m,0);
        op.resultMatrixOrigin = MTLOriginMake(i*m,j*m,0);
        return ^(id<MTLCommandBuffer> cb) {
            [op encodeToCommandBuffer:cb leftMatrix:a rightMatrix:b resultMatrix:c];
        };
    }
