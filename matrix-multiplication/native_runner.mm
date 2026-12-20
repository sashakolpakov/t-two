// Read plan.json from the working directory. Each recorded sample spans
// one complete, serially submitted method on the GPU command-buffer clock.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

using Buffer = id<MTLBuffer>;
using Encoder = void (^)(id<MTLCommandBuffer>);

static void check(bool ok, NSString *context, NSError *error = nil) {
    if (!ok)
        [NSException raise:@"RunnerError" format:@"%@%@", context,
         error ? [NSString stringWithFormat:@": %@", error] : @""];
}

static NSUInteger positive(NSNumber *value) {
    if (![value isKindOfClass:NSNumber.class] || value.longLongValue < 1 ||
        value.doubleValue != value.longLongValue)
        [NSException raise:@"PlanError" format:@"Expected a positive integer, got %@", value];
    return value.unsignedIntegerValue;
}

// Pack each stage once. Metal copies the constant bytes when encoding.
static NSData *packParams(NSArray<NSNumber *> *values) {
    if (!values) return nil;
    check([values isKindOfClass:NSArray.class] && values.count <= 4096 / sizeof(uint32_t),
          @"Expected a uint32 parameter array of at most 4096 bytes");
    auto data = [NSMutableData dataWithLength:values.count * sizeof(uint32_t)];
    auto words = static_cast<uint32_t *>(data.mutableBytes);
    for (NSNumber *value in values) {
        check([value isKindOfClass:NSNumber.class] &&
              CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID() &&
              !CFNumberIsFloatType((__bridge CFNumberRef)value) &&
              value.unsignedLongLongValue <= UINT32_MAX, @"Expected a uint32 parameter");
        *words++ = value.unsignedIntValue;
    }
    return data;
}

static NSData *readFile(NSString *path) {
    NSError *error = nil;
    NSData *data = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:&error];
    check(data.length > 0, [@"Cannot read nonempty file " stringByAppendingString:path], error);
    return data;
}

static void writeFile(NSString *path, NSData *data) {
    NSError *error = nil;
    BOOL ok = [data writeToFile:path options:NSDataWritingAtomic error:&error];
    check(ok, [@"Cannot write " stringByAppendingString:path], error);
}

static MPSMatrix *matrix(Buffer buffer, NSUInteger rows, NSUInteger cols, NSUInteger batch) {
    check(buffer.length / sizeof(float) / rows / cols >= batch,
          [@"Insufficient GEMM storage in " stringByAppendingString:buffer.label]);
    auto desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols matrices:batch
                     rowBytes:cols*sizeof(float) matrixBytes:rows*cols*sizeof(float)
                     dataType:MPSDataTypeFloat32];
    auto mat = [[MPSMatrix alloc] initWithBuffer:buffer descriptor:desc];
    check(mat != nil, [@"Cannot create matrix for " stringByAppendingString:buffer.label]);
    return mat;
}

static Encoder makeGemm(id<MTLDevice> device, NSArray *shape, NSArray<Buffer> *args) {
    check(shape.count == 4 && args.count == 3, @"Expected GEMM [m,k,n,batch] and three buffers");
    NSUInteger m = positive(shape[0]), k = positive(shape[1]);
    NSUInteger n = positive(shape[2]), batch = positive(shape[3]);
    auto x = matrix(args[0], m, k, batch);
    auto y = matrix(args[1], k, n, batch);
    auto z = matrix(args[2], m, n, batch);
    auto gemm = [[MPSMatrixMultiplication alloc] initWithDevice:device
                   resultRows:m resultColumns:n interiorColumns:k];
    check(gemm != nil, @"Cannot create MPSMatrixMultiplication");
    gemm.options = MPSKernelOptionsNone;
    gemm.batchSize = batch;
    return ^(id<MTLCommandBuffer> cb) {
        [gemm encodeToCommandBuffer:cb leftMatrix:x rightMatrix:y resultMatrix:z];
    };
}

struct Kernels {
    id<MTLDevice> device;
    NSMutableDictionary *libraries = [NSMutableDictionary dictionary];
    NSMutableDictionary *pipelines = [NSMutableDictionary dictionary];

    Encoder make(NSDictionary *stage, NSArray<Buffer> *args) {
        NSString *path = stage[@"source"], *name = stage[@"name"];
        NSUInteger threads = positive(stage[@"threads"]);
        NSData *params = packParams(stage[@"params"]);
        check(args.count + (params.length > 0) <= 31, @"Too many Metal buffer arguments");
        NSArray *key = @[path, name];
        id<MTLComputePipelineState> pipeline = pipelines[key];
        if (!pipeline) {
            NSError *error = nil;
            id<MTLLibrary> lib = libraries[path];
            if (!lib) {
                auto options = [MTLCompileOptions new];
                if (@available(macOS 15.0, *)) {
                    options.mathMode = MTLMathModeSafe;
                    options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
                }
#if __MAC_OS_X_VERSION_MIN_REQUIRED < 150000
                else {
                    options.fastMathEnabled = NO;
                }
#endif
                auto src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding
                                                        error:&error];
                check(src != nil, [@"Cannot read " stringByAppendingString:path], error);
                lib = [device newLibraryWithSource:src options:options error:&error];
                check(lib != nil, [@"Compilation failed for " stringByAppendingString:path], error);
                libraries[path] = lib;
            }
            auto fn = [lib newFunctionWithName:name];
            check(fn != nil, [NSString stringWithFormat:@"Missing %@ in %@", name, path]);
            pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
            check(pipeline != nil, [@"Cannot build pipeline " stringByAppendingString:name], error);
            check(pipeline.maxTotalThreadsPerThreadgroup >= 256,
                  [@"Cannot dispatch 256 threads per group for " stringByAppendingString:name]);
            check(pipeline.threadExecutionWidth == 32 &&
                  pipeline.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength,
                  [@"Unsupported GPU for " stringByAppendingString:name]);
            pipelines[key] = pipeline;
        }
        return ^(id<MTLCommandBuffer> cb) {
            auto encoder = [cb computeCommandEncoder];
            check(encoder != nil, @"Cannot create compute encoder");
            encoder.label = name;
            [encoder setComputePipelineState:pipeline];
            NSUInteger index = 0;
            for (Buffer arg in args) [encoder setBuffer:arg offset:0 atIndex:index++];
            if (params.length) [encoder setBytes:params.bytes length:params.length atIndex:index];
            [encoder dispatchThreads:MTLSizeMake(threads,1,1)
               threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [encoder endEncoding];
        };
    }
};

struct Timing { double gpuMs, submitMs; };

static Timing submit(id<MTLCommandQueue> queue, NSString *label, NSArray<NSArray<Encoder> *> *method) {
    using Clock = std::chrono::steady_clock;
    NSMutableArray<id<MTLCommandBuffer>> *commands = [NSMutableArray arrayWithCapacity:method.count];
    auto begin = Clock::now();
    // Commit in order on the same serial queue. Include any gaps between
    // chunks in the GPU interval and wait on the CPU only after the last.
    for (NSArray<Encoder> *chunk in method) @autoreleasepool {
        auto cb = [queue commandBuffer];
        check(cb != nil, @"Cannot create command buffer");
        cb.label = label;
        for (Encoder encode in chunk) @autoreleasepool { encode(cb); }
        [commands addObject:cb];
        [cb commit];
    }
    [commands.lastObject waitUntilCompleted];
    double wall = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    for (id<MTLCommandBuffer> cb in commands) {
        check(cb.status == MTLCommandBufferStatusCompleted,
              [@"Command buffer failed for " stringByAppendingString:label], cb.error);
        double start = cb.GPUStartTime, end = cb.GPUEndTime;
        check(start > 0 && end >= start && std::isfinite(end),
              [@"Invalid GPU timestamps for " stringByAppendingString:label]);
    }
    double gpu = (commands.lastObject.GPUEndTime - commands.firstObject.GPUStartTime) * 1000.0;
    check(gpu >= 0 && std::isfinite(gpu) && wall > 0 && std::isfinite(wall),
          [@"Invalid method timing for " stringByAppendingString:label]);
    return {gpu, wall};
}

static void run() {
    NSError *error = nil;
    NSDictionary *plan = [NSJSONSerialization JSONObjectWithData:readFile(@"plan.json")
                                                         options:0 error:&error];
    check([plan isKindOfClass:NSDictionary.class], @"Invalid plan.json", error);
    NSDictionary *specs = plan[@"buffers"], *methods = plan[@"methods"];
    NSArray *order = plan[@"order"];
    NSUInteger warmups = positive(plan[@"warmups"]);
    check([specs isKindOfClass:NSDictionary.class] && specs[@"a"] && specs[@"b"] && specs[@"out"],
          @"Expected buffers a, b and out");
    check([methods isKindOfClass:NSDictionary.class] && methods.count &&
          [order isKindOfClass:NSArray.class], @"Missing methods or order");
    for (NSArray *row in order) {
        check([row isKindOfClass:NSArray.class], @"Expected rows of method labels");
        for (NSString *label in row)
            check(methods[label] != nil, [@"Unknown method " stringByAppendingString:label]);
    }

    auto device = MTLCreateSystemDefaultDevice();
    check(device != nil, @"No Metal device");
    auto queue = [device newCommandQueue];
    check(queue != nil, @"Cannot create Metal command queue");
    NSMutableDictionary<NSString *, Buffer> *buffers = [NSMutableDictionary dictionary];
    auto sizes = [NSMutableDictionary dictionary];
    for (NSString *key in specs) @autoreleasepool {
        id spec = specs[key];
        NSData *data = [spec isKindOfClass:NSString.class] ? readFile(spec) : nil;
        NSUInteger bytes = data ? data.length : positive(spec);
        auto buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        check(buffer != nil, [NSString stringWithFormat:@"Cannot allocate %@ (%lu bytes)", key, bytes]);
        buffer.label = key;
        if (data) std::memcpy(buffer.contents, data.bytes, bytes);
        buffers[key] = buffer;
        sizes[key] = @(bytes);
    }

    Kernels kernels{device};
    auto prepared = [NSMutableDictionary dictionary];
    auto samples = [NSMutableDictionary dictionary];
    auto submitSamples = [NSMutableDictionary dictionary];
    bool split = false;
    NSArray *labels = [methods.allKeys sortedArrayUsingSelector:@selector(compare:)];
    for (NSString *label in labels) @autoreleasepool {
        NSArray *stages = methods[label];
        check(label.length && [label isEqualToString:label.lastPathComponent] &&
              [stages isKindOfClass:NSArray.class] && stages.count, @"Invalid method");
        auto chunks = [NSMutableArray array];
        auto encoders = [NSMutableArray array];
        for (NSDictionary *stage in stages) @autoreleasepool {
            NSNumber *boundary = stage[@"split_after"];
            check(!boundary || CFGetTypeID((__bridge CFTypeRef)boundary) == CFBooleanGetTypeID(),
                  @"Expected a boolean split_after flag");
            check(!stage[@"gemm"] || !stage[@"params"], @"GEMM stages cannot take shader params");
            auto args = [NSMutableArray array];
            for (NSString *key in stage[@"buffers"]) {
                check(buffers[key] != nil, [@"Unknown buffer " stringByAppendingString:key]);
                [args addObject:buffers[key]];
            }
            check(args.count, [@"Missing stage buffers for " stringByAppendingString:label]);
            Encoder encode = stage[@"gemm"] ? makeGemm(device, stage[@"gemm"], args)
                                            : kernels.make(stage, args);
            [encoders addObject:encode];
            if (boundary.boolValue) {
                [chunks addObject:encoders];
                encoders = [NSMutableArray array];
            }
        }
        if (encoders.count) [chunks addObject:encoders];
        split |= chunks.count > 1;
        prepared[label] = chunks;
        samples[label] = [NSMutableArray array];
        submitSamples[label] = [NSMutableArray array];
    }

    // A byte pattern of all ones is NaN in every float32 lane. Only
    // the first warmup result is saved. The host checks it independently.
    Buffer out = buffers[@"out"];
    for (NSString *label in labels) {
        std::memset(out.contents, 0xff, out.length);
        for (NSUInteger i = 0; i < warmups; ++i) @autoreleasepool {
            submit(queue, label, prepared[label]);
            if (i == 0) {
                NSData *data = [NSData dataWithBytesNoCopy:out.contents length:out.length
                                              freeWhenDone:NO];
                writeFile([label stringByAppendingString:@".bin"], data);
            }
        }
    }
    for (NSArray *row in order) {
        for (NSString *label in row) @autoreleasepool {
            Timing ms = submit(queue, label, prepared[label]);
            [samples[label] addObject:@(ms.gpuMs)];
            [submitSamples[label] addObject:@(ms.submitMs)];
        }
    }
    NSDictionary *result = @{
        @"device": device.name, @"samples_ms": samples,
        @"timing": split ? @"Last GPU end minus first GPU start including gaps, milliseconds"
                         : @"GPU command buffer end minus start time, milliseconds",
        @"submit_ms": submitSamples,
        @"submit_timing": @"Monotonic wall milliseconds from command buffer creation through completion",
        @"warmups": @(warmups), @"warmup_order": labels, @"order": order,
        @"threads_per_threadgroup": @256, @"buffer_bytes": sizes,
        @"methods": methods, @"metal_fast_math": @NO,
        @"mps_allow_reduced_precision": @NO,
        @"max_threadgroup_memory_bytes": @(device.maxThreadgroupMemoryLength),
        @"recommended_max_working_set_bytes": @(device.recommendedMaxWorkingSetSize),
        @"os": NSProcessInfo.processInfo.operatingSystemVersionString
    };
    auto json = [NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingSortedKeys
                                                error:&error];
    check(json != nil, @"Cannot serialize results", error);
    writeFile(@"results.json", json);
}

int main() {
    @autoreleasepool {
        @try {
            run();
        } @catch (NSException *error) {
            std::fprintf(stderr, "native_runner: %s\n", error.description.UTF8String);
            return 1;
        }
    }
    return 0;
}
