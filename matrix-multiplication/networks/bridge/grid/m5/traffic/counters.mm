// Enumerate public counter sets. No capture session or command submission.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include <cstdio>

static NSDictionary *catalog(io_registry_entry_t item) {
    // Inspect only key names and value types in the device's published statistics.
    id data = CFBridgingRelease(IORegistryEntryCreateCFProperty(
        item, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0));
    if (![data isKindOfClass:NSDictionary.class])
        return @{@"available":@NO};
    NSMutableArray *numeric = [NSMutableArray array], *other = [NSMutableArray array];
    for (id key in data) {
        if (![key isKindOfClass:NSString.class]) continue;
        if ([data[key] isKindOfClass:NSNumber.class])
            [numeric addObject:key];
        else
            [other addObject:key];
    }
    return @{@"available":@YES,
             @"numeric":[numeric sortedArrayUsingSelector:@selector(compare:)],
             @"other":[other sortedArrayUsingSelector:@selector(compare:)]};
}

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) return 1;
        NSMutableArray *sets = [NSMutableArray array];
        for (id<MTLCounterSet> set in device.counterSets) {
            NSMutableArray *names = [NSMutableArray array];
            for (id<MTLCounter> counter in set.counters)
                [names addObject:counter.name];
            [sets addObject:@{@"name":set.name, @"counters":names}];
        }
        NSDictionary *points = @{
            @"stage":@([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]),
            @"dispatch":@([device supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary]),
            @"tile_dispatch":@([device supportsCounterSampling:MTLCounterSamplingPointAtTileDispatchBoundary]),
            @"draw":@([device supportsCounterSampling:MTLCounterSamplingPointAtDrawBoundary]),
            @"blit":@([device supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary])};
        io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault,
                                      IORegistryEntryIDMatching(device.registryID));
        NSDictionary *registry = service ? catalog(service) : @{@"available":@NO};
        if (service) IOObjectRelease(service);
        NSDictionary *result = @{
            @"device":device.name,
            @"os":NSProcessInfo.processInfo.operatingSystemVersionString,
            @"counter_sets":sets, @"sampling_points":points,
            @"matching_registry_service":@(service != 0), @"performance_statistics":registry};
        NSError *error = nil;
        NSData *json = [NSJSONSerialization dataWithJSONObject:result
                       options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&error];
        if (json == nil) return 2;
        std::fwrite(json.bytes, 1, json.length, stdout);
        std::puts("");
    }
    return 0;
}
