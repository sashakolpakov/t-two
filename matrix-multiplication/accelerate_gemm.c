/*
 * Standalone CPU cross-check for stream_gemm.py.
 * clang -O3 -std=c11 -DACCELERATE_NEW_LAPACK accelerate_gemm.c -framework Accelerate -o accelerate_gemm
 * Run ./accelerate_gemm N warmups rounds in the directory containing a and b.
 * Input and output matrices use interleaved real/imaginary floats, row-major.
 */
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <complex.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

_Static_assert(sizeof(float complex) == 8, "expected interleaved complex64");

static void fail(const char *message) {
    fprintf(stderr, "accelerate_gemm: %s\n", message);
    exit(EXIT_FAILURE);
}

static int number(const char *s, int minimum) {
    char *end;
    errno = 0;
    long x = strtol(s, &end, 10);
    if (errno || end == s || *end || x < minimum || x > INT_MAX)
        fail("expected N >= 1, warmups >= 1, rounds >= 0");
    return (int)x;
}

static FILE *open_file(const char *name, const char *mode) {
    FILE *fp = fopen(name, mode);
    if (!fp) {
        perror(name);
        exit(EXIT_FAILURE);
    }
    return fp;
}

static void read_matrix(const char *name, float complex *x, size_t bytes) {
    FILE *fp = open_file(name, "rb");
    if (fread(x, 1, bytes, fp) != bytes || fgetc(fp) != EOF || ferror(fp))
        fail("input read failed or size differs from 8*N*N bytes");
    if (fclose(fp)) fail("input close failed");
}

static void multiply(int n, const float complex *a, const float complex *b, float complex *c) {
    const float complex alpha = 1, beta = 0;
    cblas_cgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                &alpha, a, n, b, n, &beta, c, n);
}

static uint64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) fail("monotonic clock failed");
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static void check_output(const float complex *c, size_t count) {
    /* CBLAS has a void return. Detect unwritten or nonfinite components. */
    for (size_t j = 0; j < count; ++j)
        if (!isfinite(crealf(c[j])) || !isfinite(cimagf(c[j])))
            fail("nonfinite output component");
}

int main(int argc, char **argv) {
    if (argc != 4) fail("usage: accelerate_gemm N warmups rounds");
    int n = number(argv[1], 1);
    int warmups = number(argv[2], 1), rounds = number(argv[3], 0);
    if ((size_t)n > SIZE_MAX / 8 / n) fail("matrix size overflow");
    size_t count = (size_t)n * n, bytes = count * sizeof(float complex);
    float complex *a = malloc(bytes), *b = malloc(bytes), *c = malloc(bytes);
    if (!a || !b || !c) fail("matrix allocation failed");
    read_matrix("a", a, bytes);
    read_matrix("b", b, bytes);

    for (size_t i = 0; i < count; ++i) c[i] = NAN + NAN * I;
    multiply(n, a, b, c);
    check_output(c, count);
    FILE *out = open_file("accelerate.bin", "wb");
    if (fwrite(c, 1, bytes, out) != bytes || fclose(out))
        fail("cannot write accelerate.bin");

    FILE *json = open_file("accelerate.json", "w");
    fprintf(json, "{\"api\":\"cblas_cgemm\",\"framework\":\"Apple Accelerate\","
            "\"device\":\"CPU\",\"clock\":\"clock_gettime(CLOCK_MONOTONIC)\","
            "\"dtype\":\"complex64\",\"layout\":\"row-major\","
            "\"n\":%d,\"dimensions\":[%d,%d,%d],\"warmups\":%d,\"rounds\":%d,"
            "\"samples_ms\":[", n, n, n, n, warmups, rounds);
    for (int i = 1; i < warmups; ++i) multiply(n, a, b, c);
    for (int i = 0; i < rounds; ++i) {
        uint64_t start = now_ns();
        multiply(n, a, b, c);
        uint64_t stop = now_ns();
        if (stop <= start) fail("nonpositive timing interval");
        fprintf(json, "%s%.6f", i ? "," : "", (double)(stop - start) / 1e6);
    }
    check_output(c, count);
    fputs("]}\n", json);
    if (ferror(json) || fclose(json)) fail("cannot write accelerate.json");
    free(c);
    free(b);
    free(a);
    return EXIT_SUCCESS;
}
