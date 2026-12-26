// Controlled, checked compute traffic. Logical accesses are known. DRAM bytes are not.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include <cstdint>
#include <cstdio>

static void require(bool tested, NSString *what, NSError *error=nil) {
    if (!tested) [NSException raise:@"Failed" format:@"%@ %@", what, error ?: @""];
}

static id sceneBytes(io_service_t service) {
    if (!service) return NSNull.null;
    NSDictionary *stats = CFBridgingRelease(IORegistryEntryCreateCFProperty(
        service, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0));
    id value = stats[@"TiledSceneBytes"];
    return [value isKindOfClass:NSNumber.class] ? value : NSNull.null;
}

static NSDictionary *trial(id<MTLDevice> d, io_service_t service, id<MTLCommandQueue> queue,
                           id<MTLComputePipelineState> pipeline, id<MTLBuffer> a, id<MTLBuffer> b,
                           id<MTLCounterSet> timestamps, uint32_t passes) {
    const size_t n = a.length/sizeof(uint32_t);
    auto first = static_cast<uint32_t *>(a.contents);
    auto second = static_cast<uint32_t *>(b.contents);
    for (size_t i=0; i<n; ++i) {
        first[i]=uint32_t(i*1664525u+1013904223u);
        second[i]=0;
    }
    NSError *error=nil;
    auto td=[MTLCounterSampleBufferDescriptor new];
    td.counterSet=timestamps;
    td.sampleCount=2*passes;
    td.storageMode=MTLStorageModeShared;
    auto samples=[d newCounterSampleBufferWithDescriptor:td error:&error];
    require(samples!=nil,@"Create timestamp samples",error);
    id<MTLCommandBuffer> cb=[queue commandBuffer];
    uint32_t expected=0;
    for (uint32_t j=0;j<passes;++j) {
        MTLComputePassDescriptor *desc=[MTLComputePassDescriptor computePassDescriptor];
        desc.sampleBufferAttachments[0].sampleBuffer=samples;
        desc.sampleBufferAttachments[0].startOfEncoderSampleIndex=2*j;
        desc.sampleBufferAttachments[0].endOfEncoderSampleIndex=2*j+1;
        auto encoder=[cb computeCommandEncoderWithDescriptor:desc];
        require(encoder!=nil,@"Create compute encoder");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:j%2?b:a offset:0 atIndex:0];
        [encoder setBuffer:j%2?a:b offset:0 atIndex:1];
        uint32_t key=0x7f4a7c15u*(j+1u);
        expected^=key;
        [encoder setBytes:&key length:sizeof(key) atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [encoder endEncoding];
    }
    id before=sceneBytes(service);
    [cb commit];
    [cb waitUntilCompleted];
    id after=sceneBytes(service);
    require(cb.status==MTLCommandBufferStatusCompleted,@"Execute workload",cb.error);
    NSData *raw=[samples resolveCounterRange:NSMakeRange(0,2*passes)];
    require(raw.length==2*passes*sizeof(MTLCounterResultTimestamp),@"Resolve timestamp samples");
    auto times=static_cast<const MTLCounterResultTimestamp *>(raw.bytes);
    NSMutableArray *ticks=[NSMutableArray array];
    for (uint32_t i=0;i<passes;++i) {
        uint64_t start=times[2*i].timestamp, end=times[2*i+1].timestamp;
        require(start!=MTLCounterErrorValue && end!=MTLCounterErrorValue && end>start,
                @"Read stage timestamps");
        [ticks addObject:@(end-start)];
    }
    auto output=passes%2 ? second : first;
    for (size_t i=0;i<n;++i)
        require(output[i]==(uint32_t(i*1664525u+1013904223u)^expected),@"Full output validation");
    [NSThread sleepForTimeInterval:0.25];
    return @{@"passes":@(passes), @"words_verified":@(n),
             @"logical_read_bytes":@(a.length*passes), @"logical_write_bytes":@(a.length*passes),
             @"stage_timestamp_deltas":ticks, @"gpu_ms":@(1000*(cb.GPUEndTime-cb.GPUStartTime)),
             @"TiledSceneBytes":@[before,after,sceneBytes(service)]};
}

int main() {
    @autoreleasepool {
        id<MTLDevice> d=MTLCreateSystemDefaultDevice();
        require(d!=nil,@"Default device");
        id<MTLCounterSet> timestamps=nil;
        for (id<MTLCounterSet> set in d.counterSets)
            if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) timestamps=set;
        require(timestamps!=nil && [d supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary],
                @"Stage timestamps");
        io_service_t service=IOServiceGetMatchingService(kIOMainPortDefault,
                            IORegistryEntryIDMatching(d.registryID));
        NSError *err=nil;
        NSString *src=@"#include <metal_stdlib>\n"
                       "using namespace metal;\n"
                       "kernel void transfer(device const uint* x [[buffer(0)]],"
                       " device uint* y [[buffer(1)]],constant uint& key [[buffer(2)]],"
                       " uint i [[thread_position_in_grid]]) { y[i]=x[i]^key; }";
        auto lib=[d newLibraryWithSource:src options:nil error:&err];
        require(lib!=nil,@"Compile transfer",err);
        auto pipeline=[d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"transfer"]
                                                     error:&err];
        require(pipeline!=nil,@"Create pipeline",err);
        auto queue=[d newCommandQueue];
        auto a=[d newBufferWithLength:64u<<20 options:MTLResourceStorageModeShared];
        auto b=[d newBufferWithLength:64u<<20 options:MTLResourceStorageModeShared];
        require(a!=nil && b!=nil,@"Two 64 MiB buffers");
        NSMutableArray *records=[NSMutableArray array];
        for (NSNumber *count in @[@1,@8,@32])
            [records addObject:trial(d,service,queue,pipeline,a,b,timestamps,count.unsignedIntValue)];
        if (service) IOObjectRelease(service);
        NSDictionary *report=@{@"device":d.name,@"counter_set":timestamps.name,@"cases":records};
        NSData *data=[NSJSONSerialization dataWithJSONObject:report
                     options:NSJSONWritingPrettyPrinted|NSJSONWritingSortedKeys error:&err];
        require(data!=nil,@"Write records",err);
        std::fwrite(data.bytes,1,data.length,stdout);
        std::puts("");
    }
    return 0;
}
