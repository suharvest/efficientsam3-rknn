/* Reused checked RKNN helpers from the fixed-input native probe. */
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "rknn_api.h"

static double ms(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}


static bool checked_dims(const rknn_tensor_attr *attr)
{
    if (attr->n_dims == 0 || attr->n_dims > RKNN_MAX_DIMS)
        return false;
    uint64_t product = 1;
    for (uint32_t i = 0; i < attr->n_dims; ++i) {
        uint32_t dim = attr->dims[i];
        if (!dim || product > UINT32_MAX / dim)
            return false;
        product *= dim;
    }
    return product == attr->n_elems && product <= UINT32_MAX / sizeof(float);
}

static void show_attr(const char *kind, const rknn_tensor_attr *attr)
{
    printf("%s[%" PRIu32 "] %.*s fmt=%s type=%s dims=[", kind, attr->index,
           (int)sizeof(attr->name), attr->name, get_format_string(attr->fmt),
           get_type_string(attr->type));
    for (uint32_t i = 0; i < attr->n_dims && i < RKNN_MAX_DIMS; ++i)
        printf("%s%" PRIu32, i ? "," : "", attr->dims[i]);
    printf("] elems=%" PRIu32 " bytes=%" PRIu32 " stride=(%" PRIu32 ",%" PRIu32
           ") stride_bytes=%" PRIu32 " qnt=%d zp=%" PRId32 " scale=%g\n",
           attr->n_elems, attr->size, attr->w_stride, attr->h_stride,
           attr->size_with_stride, attr->qnt_type, attr->zp, attr->scale);
}

#define N_IN 6
#define N_OUT 5

static const char *input_names[N_IN] = {"fpn0", "fpn1", "fpn2", "img_pos", "txt_feats", "geo_embeds"};
static const char *output_names[N_OUT] = {"pred_logits", "pred_boxes", "presence", "mask_embeds", "pixel_embeds"};
static const uint32_t fpn_width[3] = {288, 144, 72};
static const uint32_t sequence_length[3] = {5184, 3, 2};
static const uint32_t output_elements[N_OUT] = {200, 800, 1, 200 * 256, 256 * 288 * 288};

static bool name_is(const rknn_tensor_attr *attr, const char *expected)
{
    return strnlen(attr->name, sizeof(attr->name)) < sizeof(attr->name) && strcmp(attr->name, expected) == 0;
}

static bool dims_are(const rknn_tensor_attr *attr, uint32_t count, const uint32_t *dims)
{
    return attr->n_dims == count && memcmp(attr->dims, dims, count * sizeof(*dims)) == 0;
}

static bool logical_input_ok(uint32_t index, const rknn_tensor_attr *attr)
{
    if (!name_is(attr, input_names[index]) || !checked_dims(attr))
        return false;
    if (index < 3) {
        uint32_t s = fpn_width[index];
        const uint32_t nhwc[4] = {1, s, s, 256};
        const uint32_t nchw[4] = {1, 256, s, s};
        return (attr->fmt == RKNN_TENSOR_NHWC && dims_are(attr, 4, nhwc))
            || (attr->fmt == RKNN_TENSOR_NCHW && dims_are(attr, 4, nchw));
    }
    const uint32_t sequence[3] = {sequence_length[index - 3], 1, 256};
    return dims_are(attr, 3, sequence);
}

static bool native_input_ok(uint32_t index, const rknn_tensor_attr *native, const rknn_tensor_attr *logical)
{
    /* This SDK can label ordinary FP16 with identity affine metadata.
     * Scale 1 and zero point 0 leave the numeric values unchanged, so
     * pass-through uses the original FP16 bytes with no dequantization. */
    bool identity_qnt = native->qnt_type == RKNN_TENSOR_QNT_NONE
        || (native->qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC
            && native->zp == 0 && native->scale == 1.0f);
    if (!name_is(native, input_names[index]) || !checked_dims(native) ||
        native->type != RKNN_TENSOR_FLOAT16 || !identity_qnt ||
        native->n_elems != logical->n_elems ||
        native->size != native->n_elems * 2 || native->size_with_stride != native->size)
        return false;
    if (index < 3) {
        uint32_t s = fpn_width[index];
        const uint32_t packed[5] = {1, 32, s, s, 8};
        return native->fmt == RKNN_TENSOR_NC1HWC2 && dims_are(native, 5, packed)
            && (native->w_stride == 0 || native->w_stride == s)
            && (native->h_stride == 0 || native->h_stride == s);
    }
    const uint32_t sequence[5] = {sequence_length[index - 3], 1, 256, 1, 1};
    return native->fmt == RKNN_TENSOR_UNDEFINED && dims_are(native, 5, sequence)
        && native->w_stride == 0 && native->h_stride == 0;
}


static bool copy_sequence_fp16(void *dst, const float *source, uint32_t count)
{
    /* The pinned native rank-5 sequence shape adds only singleton axes. */
    _Static_assert(sizeof(_Float16) == 2, "IEEE half precision storage required");
    _Float16 *half = dst;
    for (uint32_t j = 0; j < count; ++j) {
        if (!isfinite(source[j]) || fabsf(source[j]) > 65504.0f) {
            fprintf(stderr, "sequence value %" PRIu32 " cannot be stored as a finite FP16\n", j);
            return false;
        }
        half[j] = (_Float16)source[j];
    }
    return true;
}


#define IMAGE_SIDE 1008
#define IMAGE_BYTES (IMAGE_SIDE * IMAGE_SIDE * 3 * sizeof(float))
#define LANES 8

struct api {
    __typeof__(&rknn_init) init;
    __typeof__(&rknn_destroy) destroy;
    __typeof__(&rknn_query) query;
    __typeof__(&rknn_set_core_mask) set_core_mask;
    __typeof__(&rknn_create_mem) create_mem;
    __typeof__(&rknn_create_mem_from_fd) create_mem_from_fd;
    __typeof__(&rknn_destroy_mem) destroy_mem;
    __typeof__(&rknn_set_io_mem) set_io_mem;
    __typeof__(&rknn_mem_sync) mem_sync;
    __typeof__(&rknn_inputs_set) inputs_set;
    __typeof__(&rknn_run) run;
    __typeof__(&rknn_wait) wait;
    __typeof__(&rknn_outputs_get) outputs_get;
    __typeof__(&rknn_outputs_release) outputs_release;
};

struct context {
    rknn_context handle;
    bool alive;
    const char *label;
};

static bool check(int code, const char *step)
{
    if (code == RKNN_SUCC)
        return true;
    fprintf(stderr, "%s failed: %d\n", step, code);
    return false;
}

static bool load_symbols(struct api *api, void *lib, bool pair, bool wait_needed)
{
    /* memcpy avoids aliasing or type-punning through a void **. POSIX dlsym
     * supports function pointers on this ARM64 target. */
#define LOAD(field) do {                                                          \
    _Static_assert(sizeof(api->field) == sizeof(void *), "dlsym pointer width");    \
    void *address = dlsym(lib, "rknn_" #field);                                     \
    if (!address) { fprintf(stderr, "rknn_%s: %s\n", #field, dlerror()); return false; } \
    memcpy(&api->field, &address, sizeof(address));                                \
} while (0)
    LOAD(init);
    LOAD(destroy);
    LOAD(query);
    LOAD(set_core_mask);
    LOAD(create_mem);
    LOAD(destroy_mem);
    LOAD(set_io_mem);
    LOAD(mem_sync);
    LOAD(inputs_set);
    LOAD(run);
    if (wait_needed)
        LOAD(wait);
    LOAD(outputs_get);
    LOAD(outputs_release);
    if (pair)
        LOAD(create_mem_from_fd);
#undef LOAD
    return true;
}

static bool close_context(const struct api *api, struct context *ctx)
{
    if (!ctx->alive)
        return true;
    ctx->alive = false;
    return check(api->destroy(ctx->handle), ctx->label);
}

static bool open_context(const struct api *api, struct context *ctx, const char *path,
                         rknn_core_mask core, uint32_t inputs, uint32_t outputs)
{
    const double start = ms();
    if (!check(api->init(&ctx->handle, (void *)path, 0, 0, NULL), ctx->label))
        return false;
    ctx->alive = true;
    rknn_input_output_num io = {0};
    rknn_sdk_version sdk = {0};
    if (!check(api->set_core_mask(ctx->handle, core), "core mask") ||
        !check(api->query(ctx->handle, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)), "I/O counts") ||
        !check(api->query(ctx->handle, RKNN_QUERY_SDK_VERSION, &sdk, sizeof(sdk)), "SDK version"))
        return false;
    printf("context=%s model=%s core=%d runtime=%.*s driver=%.*s init_ms=%.3f in=%" PRIu32 " out=%" PRIu32 "\n",
           ctx->label, path, core, (int)sizeof(sdk.api_version), sdk.api_version,
           (int)sizeof(sdk.drv_version), sdk.drv_version, ms()-start, io.n_input, io.n_output);
    if (io.n_input != inputs || io.n_output != outputs) {
        fprintf(stderr, "%s: model I/O counts differ from fixed contract\n", ctx->label);
        return false;
    }
    return true;
}

static bool require_attr(const struct api *api, const struct context *ctx, const char *label,
                         rknn_query_cmd cmd, uint32_t index, rknn_tensor_attr *attr)
{
    *attr = (rknn_tensor_attr){.index = index};
    if (!check(api->query(ctx->handle, cmd, attr, sizeof(*attr)), label))
        return false;
    show_attr(label, attr);
    return true;
}


static bool read_head_attrs(const struct api *api, const struct context *ctx, rknn_tensor_attr input[N_IN],
                            rknn_output out[N_OUT])
{
    for (uint32_t i = 0; i < N_IN; ++i) {
        rknn_tensor_attr logical;
        if (!require_attr(api, ctx, "head logical input", RKNN_QUERY_INPUT_ATTR, i, &logical) ||
            !logical_input_ok(i, &logical) ||
            !require_attr(api, ctx, "head native input", RKNN_QUERY_NATIVE_INPUT_ATTR, i, &input[i]) ||
            !native_input_ok(i, &input[i], &logical)) {
            fprintf(stderr, "unverified head input %" PRIu32 "\n", i);
            return false;
        }
    }
    for (uint32_t i = 0; i < N_OUT; ++i) {
        rknn_tensor_attr attr;
        if (!require_attr(api, ctx, "head ordinary output", RKNN_QUERY_OUTPUT_ATTR, i, &attr) ||
            !name_is(&attr, output_names[i]) || !checked_dims(&attr) || attr.n_elems != output_elements[i]) {
            fprintf(stderr, "unverified head output %" PRIu32 "\n", i);
            return false;
        }
        out[i] = (rknn_output){.index = i, .want_float = 1};
    }
    return true;
}


static bool compatible(const rknn_tensor_attr *from, const rknn_tensor_attr *to, uint32_t side)
{
    /* The SDK treats zero width/height stride as the logical width/height.
     * normalize the corresponding zero fields only after checking all
     * logical/native dimensions and unpadded sizes independently. */
    return from->fmt == to->fmt && from->type == to->type
        && dims_are(from, to->n_dims, to->dims) && from->n_elems == to->n_elems
        && from->size == to->size && from->size_with_stride == to->size_with_stride
        && (from->w_stride ? from->w_stride : side) == (to->w_stride ? to->w_stride : side)
        && (from->h_stride ? from->h_stride : side) == (to->h_stride ? to->h_stride : side)
        && from->qnt_type == to->qnt_type
        && (to->qnt_type == RKNN_TENSOR_QNT_NONE ||
            (from->zp == to->zp && from->scale == to->scale));
}


static bool blocking_run(const struct api *api, const struct context *ctx)
{
    rknn_run_extend sync = {.non_block = 0, .timeout_ms = 20000, .fence_fd = -1};
    return check(api->run(ctx->handle, &sync), ctx->label);
}


static bool mem_has_zero_offset(const rknn_tensor_mem *mem, uint32_t size)
{
    return mem && mem->virt_addr && mem->size >= size && mem->offset == 0
        && mem->fd >= 0 && fcntl(mem->fd, F_GETFD) >= 0;
}
