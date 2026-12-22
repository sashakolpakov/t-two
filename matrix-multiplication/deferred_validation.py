"""Hash warmups in memory and save matching replays only after all clocks.

Use in place of cycle_native's driver_source and compile_driver. The host
can compare warmup_hashes[label] with the normal FP64 verifier's file hash.
"""
from pathlib import Path
import subprocess


_HELPERS = r'''
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

static NSString *outputHash(Buffer out) {
    CC_SHA256_CTX ctx;
    check(CC_SHA256_Init(&ctx) == 1, @"SHA-256 initialization failed");
    const auto *data = static_cast<const unsigned char *>(out.contents);
    for (NSUInteger pos = 0; pos < out.length;) {
        CC_LONG n = std::min<NSUInteger>(out.length - pos, 1u << 24);
        check(CC_SHA256_Update(&ctx, data + pos, n) == 1, @"SHA-256 update failed");
        pos += n;
    }
    unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
    check(CC_SHA256_Final(bytes, &ctx) == 1, @"SHA-256 finalization failed");
    char text[2 * sizeof(bytes) + 1];
    for (size_t i = 0; i < sizeof(bytes); ++i)
        std::snprintf(text + 2*i, 3, "%02x", static_cast<unsigned>(bytes[i]));
    return [NSString stringWithUTF8String:text];
}

// Keep atomic publication and report whether the filesystem accepted
// F_NOCACHE. The tiny layout probe also uses this path.
static bool saveReplay(NSString *path, Buffer out) {
    NSString *tmp = [path stringByAppendingString:@".partial"];
    int fd = open(tmp.fileSystemRepresentation, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    check(fd >= 0, [@"Cannot create " stringByAppendingString:tmp]);
    bool uncached = false;
#ifdef F_NOCACHE
    if (out.length >= 4096 && out.length % 4096 == 0)
        uncached = fcntl(fd, F_NOCACHE, 1) == 0;
#endif
    const auto *data = static_cast<const unsigned char *>(out.contents);
    NSUInteger pos = 0;
    while (pos < out.length) {
        ssize_t n = write(fd, data + pos, std::min<NSUInteger>(out.length - pos, 1u << 24));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        pos += n;
    }
    bool ok = close(fd) == 0 && pos == out.length &&
              rename(tmp.fileSystemRepresentation, path.fileSystemRepresentation) == 0;
    if (!ok) unlink(tmp.fileSystemRepresentation);
    check(ok, [@"Cannot save replay " stringByAppendingString:path]);
    return uncached;
}
'''

_WARMUP = '''    Buffer out = buffers[@"out"];
    auto warmupHashes = [NSMutableDictionary dictionary];
    for (NSString *label in labels) {
        for (NSUInteger i = 0; i < warmups; ++i) @autoreleasepool {
            std::memset(out.contents, 0xff, out.length);
            submit(queue, label, prepared[label]);
            NSString *digest = outputHash(out);
            if (i == 0) warmupHashes[label] = digest;
            else check([digest isEqualToString:warmupHashes[label]],
                       [@"Warmup mismatch for " stringByAppendingString:label]);
        }
    }
    double measuredStart = std::chrono::duration<double>(
        std::chrono::system_clock::now().time_since_epoch()).count();
'''

_REPLAY = '''    double measuredEnd = std::chrono::duration<double>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    auto uncached = [NSMutableDictionary dictionary];
    for (NSString *label in labels) @autoreleasepool {
        std::memset(out.contents, 0xff, out.length);
        submit(queue, label, prepared[label]);
        check([outputHash(out) isEqualToString:warmupHashes[label]],
              [@"Replay mismatch for " stringByAppendingString:label]);
        uncached[label] = @(saveReplay([label stringByAppendingString:@".bin"], out));
    }
    NSDictionary *result = @{
        @"warmup_hashes": warmupHashes, @"replay_nocache": uncached,
        @"measured_start_unix": @(measuredStart), @"measured_end_unix": @(measuredEnd),
'''


def driver_source(profile=False):
    src = Path(__file__).with_name("native_runner.mm").read_text()
    first = src.index("    // A byte pattern of all ones")
    timing = src.index("    for (NSArray *row in order)", first)
    result = src.index("    NSDictionary *result = @{\n", timing)
    if src.count('@".bin"') != 1 or '@".bin"' not in src[first:timing]:
        raise ValueError("unexpected native warmup writer")
    src = src[:first] + _WARMUP + src[timing:result] + _REPLAY + src[result:].split("\n", 1)[1]
    src = src.replace("struct Timing {", _HELPERS + "\nstruct Timing {", 1)
    if profile:
        # Keep the two interval vectors expected by cycle_trials.profile_times.
        marker = "double start = cb.GPUStartTime, end = cb.GPUEndTime;"
        if src.count(marker) != 1:
            raise ValueError("unexpected native clock")
        src = src.replace("struct Timing {", "static bool logTimes = true;\nstruct Timing {", 1)
        src = src.replace(marker, marker + r'''
        if (logTimes) std::printf("%s %.9f\n", label.UTF8String, 1000.0*(end-start));''')
        src = src.replace("    auto uncached =", "    logTimes = false;\n    auto uncached =", 1)
    return src


def compile_driver(root, profile=False):
    from vendor_gemm import BUILD
    path = root / "native.mm"
    path.write_text(driver_source(profile))
    assert BUILD[-1] == "native_runner.mm"
    subprocess.run(BUILD[:-1] + [str(path), "-o", str(root / "driver")], check=True)
