#include <assert.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "es3_bridge.h"

int es3_enable_native_suffix(es3_session *, const char *, uint32_t, char *, size_t);
int es3_read_fpn1(es3_session *, uint64_t, float *, size_t, char *, size_t);
int es3_run_native_suffix(es3_session *, uint64_t, const float *, size_t, float *, size_t, char *, size_t);

static size_t open_fds(void)
{
    DIR *directory = opendir("/proc/self/fd");
    assert(directory);
    size_t count = 0;
    while (readdir(directory))
        ++count;
    assert(!closedir(directory));
    return count;
}

int main(void)
{
    const size_t original_fds = open_fds();
    es3_session *s = NULL;
    char err[250] = {0};
    assert(es3_create("./libfake_bridge.so", "enc", "neck", "head", 1, &s, err, sizeof(err)) == 0);
    const size_t baseline_fds = open_fds();
    if (getenv("BAD_SUFFIX_LAYOUT") || getenv("FAIL_SUFFIX_IMPORT")) {
        assert(es3_enable_native_suffix(s, "suffix", 1, err, sizeof(err)) != 0);
        assert(strstr(err, getenv("BAD_SUFFIX_LAYOUT") ? "metadata" : "import"));
        assert(open_fds() == baseline_fds);
        assert(es3_destroy(&s) == 0 && !s && original_fds == open_fds());
        puts("suffix rejection cleans up acquired fd aliases, memory and contexts");
        return 0;
    }
    assert(es3_enable_native_suffix(s, "suffix", 1, err, sizeof(err)) == 0);
    assert(es3_enable_native_suffix(s, "suffix", 1, err, sizeof(err)) != 0);
    const size_t plane = 144 * 144, image_n = 1008 * 1008 * 3, fpn2_n = 256 * 72 * 72;
    const size_t seam_n = 256 * plane, pixel_n = 256 * 288 * 288;
    float *image = calloc(image_n, sizeof(float)), *fpn2 = calloc(fpn2_n, sizeof(float));
    float *seam = calloc(seam_n, sizeof(float)), *pixels = calloc(pixel_n, sizeof(float));
    assert(image && fpn2 && seam && pixels);
    image[0] = 1.5f;
    image[1] = -4.5f;
    image[2] = 1.0f + 0x1p-11f;
    image[101] = 0x1p-24f;
    image[image_n - 1] = 65504.0f;
    es3_timing_v1 timing = {0};
    uint64_t generation = 0;
    assert(es3_read_fpn1(s, 0, seam, seam_n, err, sizeof(err)) != 0);
    for (unsigned i = 1; i <= 2; ++i) {
        assert(es3_set_image(s, image, image_n, fpn2, fpn2_n, &generation, &timing, err, sizeof(err)) == 0);
        assert(generation == i);
        assert(es3_read_fpn1(s, generation, seam, seam_n - 1, err, sizeof(err)) != 0);
        assert(es3_read_fpn1(s, generation, seam, seam_n, err, sizeof(err)) == 0);
        assert(seam[0] == i + 1 && seam[9 * plane + 19] == 3.5f && seam[seam_n - 1] == -8.25f);
        seam[9 * plane + 19] = 3.25f;
        seam[seam_n - 1] = -4.5f;
        assert(es3_run_native_suffix(s, generation - 1, seam, seam_n, pixels, pixel_n, err, sizeof(err)) != 0);
        assert(es3_run_native_suffix(s, generation, pixels, seam_n, pixels, pixel_n, err, sizeof(err)) != 0);
        seam[0] = NAN;
        assert(es3_run_native_suffix(s, generation, seam, seam_n, pixels, pixel_n, err, sizeof(err)) != 0);
        seam[0] = 5.25f;
        pixels[0] = -2.25f;
        pixels[pixel_n - 1] = -2.125f;
        int status = es3_run_native_suffix(s, generation, seam, seam_n, pixels, pixel_n, err, sizeof(err));
        if (getenv("FAIL_SUFFIX_GET")) {
            assert(status != 0 && strstr(err, "get native suffix output"));
            assert(pixels[0] == -2.25f && pixels[pixel_n - 1] == -2.125f);
        } else if (getenv("BAD_SUFFIX_POINTER")) {
            assert(status != 0 && strstr(err, "descriptor mismatch"));
            assert(pixels[0] == -2.25f && pixels[pixel_n - 1] == -2.125f);
        } else {
            assert(pixels[0] == i + .25f && pixels[pixel_n - 1] == i + .125f);
            if (getenv("FAIL_SUFFIX_RELEASE"))
                assert(status != 0 && strstr(err, "release native suffix output"));
            else if (getenv("BAD_SUFFIX_OUTPUT") || getenv("BAD_SUFFIX_OWNERSHIP") ||
                     getenv("BAD_SUFFIX_FLOAT") || getenv("BAD_SUFFIX_INDEX"))
                assert(status != 0 && strstr(err, "descriptor mismatch"));
            else
                assert(status == 0);
        }
    }
    assert(es3_destroy(&s) == 0 && !s && original_fds == open_fds());
    free(image);
    free(fpn2);
    free(seam);
    free(pixels);
    puts("two generations, direct FPN0 import, fresh seam, FPN1-only readback and FD cleanup pass");
    return 0;
}
