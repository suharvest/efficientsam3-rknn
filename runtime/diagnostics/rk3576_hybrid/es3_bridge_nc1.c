#include "bridge_rknn.inc"
#include "es3_bridge.h"

#define PUBLIC __attribute__((visibility("default")))
#define FPN2_N ((size_t)256 * 72 * 72)
#define TRUNK_N ((size_t)1024 * 32 * 32)
#define IMAGE_N (IMAGE_BYTES / sizeof(float))
#define IMAGE_FP16_BYTES (IMAGE_N * sizeof(_Float16))

struct es3_session {
    void *library;
    struct api api;
    struct context encoder, neck, head, suffix;
    rknn_tensor_mem *suffix_input, *suffix_fpn0;
    int suffix_fd;
    rknn_tensor_mem *encoder_image;
    rknn_tensor_attr encoder_outputs[2];
    rknn_tensor_format neck_trunk_format;
    rknn_tensor_mem *neck_input, *neck_outputs[2];
    rknn_tensor_mem *head_inputs[N_IN];
    int fd_alias[2];
    uint64_t generation, last_generation;
};

static int fail(char *err, size_t size, const char *message)
{
    if (err && size)
        snprintf(err, size, "%s", message);
    return -1;
}

static bool identity_fp16(const rknn_tensor_attr *attr)
{
    return attr->type == RKNN_TENSOR_FLOAT16 &&
        (attr->qnt_type == RKNN_TENSOR_QNT_NONE ||
         (attr->qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC
          && attr->scale == 1.0f && attr->zp == 0));
}

static bool format_shape(const rknn_tensor_attr *attr, const char *name, uint32_t c, uint32_t s)
{
    const uint32_t nhwc[4] = {1, s, s, c}, nchw[4] = {1, c, s, s};
    return name_is(attr, name) && checked_dims(attr) &&
        ((attr->fmt == RKNN_TENSOR_NHWC && dims_are(attr, 4, nhwc)) ||
         (attr->fmt == RKNN_TENSOR_NCHW && dims_are(attr, 4, nchw)));
}

static bool neck_attrs(es3_session *s, rknn_tensor_attr *trunk, rknn_tensor_attr fpn[2])
{
    rknn_tensor_attr logical;
    const uint32_t native_dims[4] = {1, 1024, 32, 32};
    const uint32_t packed_dims[5] = {1, 128, 32, 32, 8};
    if (!require_attr(&s->api, &s->neck, "neck logical input", RKNN_QUERY_INPUT_ATTR, 0, &logical) ||
        !format_shape(&logical, "conv2d_74", 1024, 32) ||
        !require_attr(&s->api, &s->neck, "neck native input", RKNN_QUERY_NATIVE_INPUT_ATTR, 0, trunk) ||
        !name_is(trunk, "conv2d_74") || !checked_dims(trunk) || !identity_fp16(trunk) ||
        !((trunk->fmt == RKNN_TENSOR_NCHW && dims_are(trunk, 4, native_dims)) ||
          (trunk->fmt == RKNN_TENSOR_NC1HWC2 && dims_are(trunk, 5, packed_dims))) ||
        trunk->size != TRUNK_N * sizeof(_Float16) || trunk->size_with_stride != trunk->size ||
        (trunk->w_stride != 0 && trunk->w_stride != 32) ||
        (trunk->h_stride != 0 && trunk->h_stride != 32))
        return false;
    for (uint32_t i = 0; i < 2; ++i) {
        if (!require_attr(&s->api, &s->neck, "neck logical FPN", RKNN_QUERY_OUTPUT_ATTR, i, &logical) ||
            !logical_input_ok(i, &logical) ||
            !require_attr(&s->api, &s->neck, "neck native FPN", RKNN_QUERY_NATIVE_OUTPUT_ATTR, i, &fpn[i]) ||
            !native_input_ok(i, &fpn[i], &logical))
            return false;
    }
    return true;
}

static bool encoder_image_attr(es3_session *s, rknn_tensor_attr *image)
{
    return require_attr(&s->api, &s->encoder, "encoder native image", RKNN_QUERY_NATIVE_INPUT_ATTR, 0, image)
        && image->index == 0 && image->fmt == RKNN_TENSOR_NHWC
        && format_shape(image, "image", 3, IMAGE_SIDE) && identity_fp16(image)
        && image->n_elems == IMAGE_N && image->size == IMAGE_FP16_BYTES
        && image->size_with_stride == IMAGE_FP16_BYTES
        && (image->w_stride == 0 || image->w_stride == IMAGE_SIDE)
        && (image->h_stride == 0 || image->h_stride == IMAGE_SIDE);
}

static bool encoder_output_attrs(es3_session *s)
{
    return require_attr(&s->api, &s->encoder, "encoder FPN2", RKNN_QUERY_OUTPUT_ATTR, 0, &s->encoder_outputs[0])
        && format_shape(&s->encoder_outputs[0], "fpn2", 256, 72)
        && require_attr(&s->api, &s->encoder, "encoder trunk", RKNN_QUERY_OUTPUT_ATTR, 1, &s->encoder_outputs[1])
        && format_shape(&s->encoder_outputs[1], "conv2d_74", 1024, 32);
}

static bool destroy_mem(es3_session *s, const struct context *ctx, rknn_tensor_mem **mem)
{
    if (!*mem)
        return true;
    rknn_tensor_mem *owned = *mem;
    *mem = NULL;
    return check(s->api.destroy_mem(ctx->handle, owned), "destroy RKNN tensor");
}

static bool close_alias(int *fd)
{
    int owned = *fd;
    *fd = -1;
    return owned < 0 || fcntl(owned, F_GETFD) < 0 || close(owned) == 0;
}

static bool destroy_suffix(es3_session *s)
{
    bool imported = destroy_mem(s, &s->suffix, &s->suffix_fpn0);
    bool owned = destroy_mem(s, &s->suffix, &s->suffix_input);
    bool context = close_context(&s->api, &s->suffix);
    bool fd = close_alias(&s->suffix_fd);
    return imported && owned && context && fd;
}

static bool destroy_session(es3_session *s)
{
    bool ok = destroy_suffix(s);
    for (uint32_t i = N_IN; i; --i) {
        if (!destroy_mem(s, &s->head, &s->head_inputs[i-1]))
            ok = false;
    }
    if (!close_context(&s->api, &s->head))
        ok = false;
    for (uint32_t i = 0; i < 2; ++i) {
        if (!close_alias(&s->fd_alias[i]))
            ok = false;
        if (!destroy_mem(s, &s->neck, &s->neck_outputs[i]))
            ok = false;
    }
    if (!destroy_mem(s, &s->neck, &s->neck_input))
        ok = false;
    if (!close_context(&s->api, &s->neck))
        ok = false;
    if (!destroy_mem(s, &s->encoder, &s->encoder_image))
        ok = false;
    if (!close_context(&s->api, &s->encoder))
        ok = false;
    if (s->library && dlclose(s->library) != 0)
        ok = false;
    free(s);
    return ok;
}

static bool allocate(es3_session *s, const struct context *ctx,
                     rknn_tensor_attr *attr, bool pass_through, rknn_tensor_mem **mem)
{
    *mem = s->api.create_mem(ctx->handle, attr->size_with_stride);
    if (!mem_has_zero_offset(*mem, attr->size_with_stride))
        return false;
    attr->pass_through = pass_through;
    return check(s->api.set_io_mem(ctx->handle, *mem, attr), "bind owned RKNN tensor");
}

static bool import_fpn(es3_session *s, const struct context *destination, rknn_tensor_mem *from,
                       int *alias, rknn_tensor_mem **out, rknn_tensor_attr *attr)
{
    *alias = fcntl(from->fd, F_DUPFD_CLOEXEC, 3);
    if (*alias < 0)
        return false;
    rknn_tensor_mem *to = s->api.create_mem_from_fd(destination->handle, *alias,
                                                    from->virt_addr, attr->size_with_stride, 0);
    *out = to;
    struct stat a, b;
    if (!to || to->virt_addr != from->virt_addr || to->fd < 0 || to->offset != 0 ||
        to->size < attr->size_with_stride ||
        fstat(from->fd, &a) != 0 || fstat(to->fd, &b) != 0 ||
        a.st_dev != b.st_dev || a.st_ino != b.st_ino)
        return false;
    attr->pass_through = 1;
    return check(s->api.set_io_mem(destination->handle, to, attr), "bind imported FPN");
}

PUBLIC uint32_t es3_abi_version(void) { return 1; }

PUBLIC int es3_create(const char *runtime_lib, const char *encoder, const char *neck,
                      const char *head, uint32_t core, es3_session **session,
                      char *err, size_t err_size)
{
    if (!session || *session || !encoder || !neck || !head || core > INT_MAX)
        return fail(err, err_size, "invalid create arguments or non-NULL output handle");
    es3_session *s = calloc(1, sizeof(*s));
    if (!s)
        return fail(err, err_size, "allocate session");
    s->fd_alias[0] = s->fd_alias[1] = s->suffix_fd = -1;
    s->encoder.label = "compact_encoder";
    s->neck.label = "fpn01_neck";
    s->head.label = "original_head";
    s->library = dlopen(runtime_lib && *runtime_lib ? runtime_lib : "librknnrt.so", RTLD_NOW | RTLD_LOCAL);
    if (!s->library) {
        int result = fail(err, err_size, dlerror());
        destroy_session(s);
        return result;
    }
    const char *reason = "resolve required RKNN symbols";
    rknn_tensor_attr encoder_image, neck_trunk, neck_fpn[2], head_in[N_IN];
    rknn_output unused[N_OUT];
    if (!load_symbols(&s->api, s->library, true, false))
        goto error;
    reason = "encoder fixed I/O counts";
    if (!open_context(&s->api, &s->encoder, encoder, (rknn_core_mask)core, 1, 2))
        goto error;
    reason = "encoder image native metadata must be dense NHWC identity FP16 with the fixed shape and byte count";
    if (!encoder_image_attr(s, &encoder_image))
        goto error;
    reason = "encoder fixed output metadata";
    if (!encoder_output_attrs(s))
        goto error;
    reason = "allocate/bind encoder native FP16 image";
    if (!allocate(s, &s->encoder, &encoder_image, true, &s->encoder_image))
        goto error;
    reason = "neck fixed native trunk and FPN0/1 metadata";
    if (!open_context(&s->api, &s->neck, neck, (rknn_core_mask)core, 1, 2) ||
        !neck_attrs(s, &neck_trunk, neck_fpn))
        goto error;
    s->neck_trunk_format = neck_trunk.fmt;
    reason = "original head fixed native input and logical output metadata";
    if (!open_context(&s->api, &s->head, head, (rknn_core_mask)core, N_IN, N_OUT) ||
        !read_head_attrs(&s->api, &s->head, head_in, unused))
        goto error;
    reason = "neck/head native FPN contracts differ";
    for (uint32_t i = 0; i < 2; ++i)
        if (!compatible(&neck_fpn[i], &head_in[i], fpn_width[i]))
            goto error;

    reason = "allocate/bind native neck image features";
    if (!allocate(s, &s->neck, &neck_trunk, true, &s->neck_input))
        goto error;
    for (uint32_t i = 0; i < 2; ++i) {
        if (!allocate(s, &s->neck, &neck_fpn[i], false, &s->neck_outputs[i]))
            goto error;
    }
    reason = "import mapped native FPN0/1 into original head";
    for (uint32_t i = 0; i < 2; ++i)
        if (!import_fpn(s, &s->head, s->neck_outputs[i], &s->fd_alias[i],
                        &s->head_inputs[i], &head_in[i]))
            goto error;
    reason = "allocate head FPN2 or rank3 inputs";
    for (uint32_t i = 2; i < N_IN; ++i)
        if (!allocate(s, &s->head, &head_in[i], true, &s->head_inputs[i]))
            goto error;

    *session = s;
    return 0;
error:
    destroy_session(s);
    return fail(err, err_size, reason);
}

static bool fp16_value(float x, _Float16 *out)
{
    if (!isfinite(x) || fabsf(x) > 65504.0f)
        return false;
    *out = (_Float16)x;
    return true;
}

static bool prepare_fpn2(es3_session *s, const float *raw, float *owned)
{
    const size_t plane = 72 * 72;
    bool nchw = s->encoder_outputs[0].fmt == RKNN_TENSOR_NCHW;
    _Float16 *dst = s->head_inputs[2]->virt_addr;
    for (size_t group = 0; group < 32; ++group) {
        for (size_t p = 0; p < plane; ++p) {
            size_t offset = (group * plane + p) * 8;
            for (size_t lane = 0; lane < 8; ++lane) {
                size_t c = group * 8 + lane;
                size_t nchw_index = c * plane + p;
                float v = raw[nchw ? nchw_index : p * 256 + c];
                if (!fp16_value(v, &dst[offset + lane]))
                    return false;
                owned[nchw_index] = v;
            }
        }
    }
    return check(s->api.mem_sync(s->head.handle, s->head_inputs[2], RKNN_MEMORY_SYNC_TO_DEVICE),
                 "head FPN2 TO_DEVICE");
}

static bool prepare_trunk(es3_session *s, const float *raw)
{
    _Float16 *dst = s->neck_input->virt_addr;
    if (s->neck_trunk_format == RKNN_TENSOR_NC1HWC2) {
        const size_t plane = 32 * 32;
        bool nchw = s->encoder_outputs[1].fmt == RKNN_TENSOR_NCHW;
        for (size_t group = 0; group < 128; ++group) {
            for (size_t p = 0; p < plane; ++p) {
                size_t offset = (group * plane + p) * 8;
                for (size_t lane = 0; lane < 8; ++lane) {
                    size_t c = group * 8 + lane;
                    if (!fp16_value(raw[nchw ? c * plane + p : p * 1024 + c], &dst[offset + lane]))
                        return false;
                }
            }
        }
    } else if (s->encoder_outputs[1].fmt == RKNN_TENSOR_NCHW) {
        if (!copy_sequence_fp16(dst, raw, TRUNK_N))
            return false;
    } else {
        const size_t plane = 32 * 32;
        for (size_t c = 0; c < 1024; ++c)
            for (size_t p = 0; p < plane; ++p)
                if (!fp16_value(raw[p * 1024 + c], &dst[c * plane + p]))
                    return false;
    }
    return check(s->api.mem_sync(s->neck.handle, s->neck_input, RKNN_MEMORY_SYNC_TO_DEVICE),
                 "neck trunk TO_DEVICE");
}

static bool overlaps(const float *a, size_t an, const float *b, size_t bn)
{
    uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x < y ? y - x < an * sizeof(*a) : x - y < bn * sizeof(*b);
}

PUBLIC int es3_set_image(es3_session *s, const float *image, size_t image_n,
                         float *fpn2, size_t fpn2_n, uint64_t *generation,
                         es3_timing_v1 *timing, char *err, size_t err_size)
{
    if (generation)
        *generation = 0;
    if (s)
        s->generation = 0;
    if (timing)
        memset(timing, 0, sizeof(*timing));
    if (!s || !image || image_n != IMAGE_N || !fpn2 || fpn2_n != FPN2_N || !timing || !generation ||
        s->last_generation == UINT64_MAX || overlaps(image, image_n, fpn2, fpn2_n))
        return fail(err, err_size, "invalid image, FPN2, timing, or generation");
    double previous = ms();
    _Float16 *mapped_image = s->encoder_image->virt_addr;
    for (size_t i = 0; i < IMAGE_N; ++i)
        if (!fp16_value(image[i], &mapped_image[i]))
            return fail(err, err_size, "encoder image value cannot be stored as finite FP16");
    if (!check(s->api.mem_sync(s->encoder.handle, s->encoder_image, RKNN_MEMORY_SYNC_TO_DEVICE),
               "encoder image TO_DEVICE"))
        return fail(err, err_size, "encoder image TO_DEVICE sync");
    double next = ms();
    timing->image_submit_ms = next - previous;
    previous = next;
    if (!blocking_run(&s->api, &s->encoder))
        return fail(err, err_size, "encoder inference");
    next = ms();
    timing->image_run_ms = next - previous;
    previous = next;
    rknn_output outputs[2] = {{.index = 0, .want_float = 1}, {.index = 1, .want_float = 1}};
    if (!check(s->api.outputs_get(s->encoder.handle, 2, outputs, NULL), "encoder ordinary outputs"))
        return fail(err, err_size, "encoder outputs_get");
    next = ms();
    timing->image_outputs_ms = next - previous;
    previous = next;
    bool ok = outputs[0].buf && outputs[0].size == FPN2_N * sizeof(float)
        && outputs[1].buf && outputs[1].size == TRUNK_N * sizeof(float);
    if (ok)
        ok = prepare_fpn2(s, outputs[0].buf, fpn2);
    next = ms();
    timing->fpn2_pack_sync_ms = next - previous;
    previous = next;
    if (ok)
        ok = prepare_trunk(s, outputs[1].buf);
    if (!check(s->api.outputs_release(s->encoder.handle, 2, outputs), "release encoder outputs"))
        ok = false;
    if (!ok)
        return fail(err, err_size, "encoder output shape, native staging or release failed");
    next = ms();
    timing->neck_input_sync_ms = next - previous;
    previous = next;
    /* Verified native output allocations remain alive and imported.
     * All neck ports are bound and blocking run(NULL) is required. */
    if (!check(s->api.run(s->neck.handle, NULL), "neck run(NULL)"))
        return fail(err, err_size, "neck inference");
    timing->neck_run_ms = ms() - previous;
    *generation = s->generation = ++s->last_generation;
    return 0;
}

PUBLIC int es3_select(es3_session *s, uint64_t generation,
                      const float *img_pos, size_t img_pos_n, const float *txt, size_t txt_n,
                      const float *geo, size_t geo_n, es3_outputs_v1 *outputs, es3_timing_v1 *timing,
                      char *err, size_t err_size)
{
    if (timing)
        memset(timing, 0, sizeof(*timing));
    if (!s || !generation || s->generation != generation || !outputs || !timing)
        return fail(err, err_size, "invalid or stale image generation or missing output/timing");
    const float *prompt[3] = {img_pos, txt, geo};
    const size_t prompt_counts[3] = {img_pos_n, txt_n, geo_n};
    float *output_bufs[N_OUT] = {outputs->pred_logits, outputs->pred_boxes, outputs->presence,
                                 outputs->mask_embeds, outputs->pixel_embeds};
    const size_t output_counts[N_OUT] = {outputs->pred_logits_n, outputs->pred_boxes_n, outputs->presence_n,
                                         outputs->mask_embeds_n, outputs->pixel_embeds_n};
    for (uint32_t i = 0; i < 3; ++i)
        if (!prompt[i] || prompt_counts[i] != (size_t)sequence_length[i] * 256)
            return fail(err, err_size, "invalid logical prompt input");
    rknn_output all[N_OUT] = {0};
    for (uint32_t i = 0; i < N_OUT; ++i) {
        if (!output_bufs[i] || output_counts[i] != output_elements[i])
            return fail(err, err_size, "wrong logical output buffer length");
        for (uint32_t j = 0; j < i; ++j)
            if (overlaps(output_bufs[i], output_counts[i], output_bufs[j], output_counts[j]))
                return fail(err, err_size, "overlapping logical outputs");
        for (uint32_t j = 0; j < 3; ++j)
            if (overlaps(output_bufs[i], output_counts[i], prompt[j], prompt_counts[j]))
                return fail(err, err_size, "head prompt and output overlap");
        all[i] = (rknn_output){.index = i, .want_float = 1, .is_prealloc = 1, .buf = output_bufs[i],
                               .size = output_elements[i] * sizeof(float)};
    }
    double previous = ms();
    for (uint32_t i = 0; i < 3; ++i) {
        rknn_tensor_mem *buf = s->head_inputs[3+i];
        if (!copy_sequence_fp16(buf->virt_addr, prompt[i], prompt_counts[i]) ||
            !check(s->api.mem_sync(s->head.handle, buf, RKNN_MEMORY_SYNC_TO_DEVICE), "head prompt TO_DEVICE"))
            return fail(err, err_size, "head native prompt staging");
    }
    double next = ms();
    timing->head_input_sync_ms = next - previous;
    previous = next;
    if (!blocking_run(&s->api, &s->head)) {
        s->generation = 0;
        return fail(err, err_size, "head inference");
    }
    next = ms();
    timing->head_run_ms = next - previous;
    previous = next;
    if (!check(s->api.outputs_get(s->head.handle, N_OUT, all, NULL), "head ordinary preallocated outputs")) {
        s->generation = 0;
        return fail(err, err_size, "head outputs_get");
    }
    bool ok = true;
    for (uint32_t i = 0; i < N_OUT; ++i)
        ok = ok && all[i].buf == output_bufs[i] && all[i].size == output_elements[i] * sizeof(float);
    if (!check(s->api.outputs_release(s->head.handle, N_OUT, all), "head outputs release"))
        ok = false;
    timing->head_outputs_ms = ms() - previous;
    if (!ok) {
        s->generation = 0;
        return fail(err, err_size, "head preallocated outputs layout or release");
    }
    return 0;
}

PUBLIC int es3_destroy(es3_session **session)
{
    if (!session)
        return -1;
    es3_session *s = *session;
    *session = NULL;
    return !s || destroy_session(s) ? 0 : -1;
}

/* Diagnostic-only readback of verified contiguous NC1HWC2 half tensors. */
PUBLIC int es3_read_fpn01(es3_session *s, uint64_t generation,
                          float *fpn0, size_t count0, float *fpn1, size_t count1,
                          char *err, size_t err_size)
{
    const size_t counts[] = {256u * 288u * 288u, 256u * 144u * 144u};
    if (!s || !generation || generation != s->generation || !fpn0 || !fpn1 ||
        count0 != counts[0] || count1 != counts[1] || overlaps(fpn0, count0, fpn1, count1))
        return fail(err, err_size, "invalid generation or FPN0/1 output buffers");

    for (uint32_t i = 0; i < 2; ++i) {
        rknn_tensor_mem *mem = s->neck_outputs[i];
        if (!mem || !mem->virt_addr || mem->size < counts[i] * sizeof(_Float16) ||
            !check(s->api.mem_sync(s->neck.handle, mem, RKNN_MEMORY_SYNC_FROM_DEVICE), "neck FPN FROM_DEVICE"))
            return fail(err, err_size, "neck FPN readback failed");
    }

    float *outputs[] = {fpn0, fpn1};
    for (uint32_t i = 0; i < 2; ++i) {
        const _Float16 *packed = s->neck_outputs[i]->virt_addr;
        float *nchw = outputs[i];
        const size_t plane = (size_t)fpn_width[i] * fpn_width[i];
        for (size_t c = 0; c < 256; ++c)
            for (size_t p = 0; p < plane; ++p)
                nchw[c * plane + p] = (float)packed[((c / 8) * plane + p) * 8 + c % 8];
    }
    return 0;
}

#define SEAM_N ((size_t)256 * 144 * 144)
#define PIXELS_N ((size_t)256 * 288 * 288)

static bool suffix_input_attrs(es3_session *s, uint32_t index, const char *name,
                               uint32_t side, rknn_tensor_attr *attr)
{
    const uint32_t packed[5] = {1, 32, side, side, 8};
    rknn_tensor_attr logical;
    return require_attr(&s->api, &s->suffix, "suffix logical input", RKNN_QUERY_INPUT_ATTR,
                        index, &logical) &&
        format_shape(&logical, name, 256, side) &&
        require_attr(&s->api, &s->suffix, "suffix native input", RKNN_QUERY_NATIVE_NC1HWC2_INPUT_ATTR,
                     index, attr) &&
        name_is(attr, name) && checked_dims(attr) && identity_fp16(attr) &&
        attr->fmt == RKNN_TENSOR_NC1HWC2 && dims_are(attr, 5, packed) &&
        attr->n_elems == logical.n_elems && attr->size == attr->n_elems * sizeof(_Float16) &&
        attr->size_with_stride == attr->size &&
        (attr->w_stride == 0 || attr->w_stride == side) &&
        (attr->h_stride == 0 || attr->h_stride == side);
}

PUBLIC int es3_enable_native_suffix(es3_session *s, const char *path, uint32_t core,
                                    char *err, size_t err_size)
{
    if (!s || !path || !*path || core > INT_MAX || s->suffix.alive || s->last_generation)
        return fail(err, err_size, "suffix must be enabled once before the first image");
    s->suffix.label = "native_c_suffix";
    rknn_tensor_attr seam, fpn0, neck_fpn0, pixels;
    const uint32_t output_dims[4] = {1, 256, 288, 288};
    const char *reason = "suffix fixed I/O metadata or native FPN0 compatibility";
    if (!open_context(&s->api, &s->suffix, path, (rknn_core_mask)core, 2, 1) ||
        !suffix_input_attrs(s, 0, "add_111", 144, &seam) ||
        !suffix_input_attrs(s, 1, "fpn0", 288, &fpn0) ||
        !require_attr(&s->api, &s->neck, "neck native FPN0", RKNN_QUERY_NATIVE_OUTPUT_ATTR, 0, &neck_fpn0) ||
        !compatible(&neck_fpn0, &fpn0, 288) ||
        !require_attr(&s->api, &s->suffix, "suffix logical output", RKNN_QUERY_OUTPUT_ATTR, 0, &pixels) ||
        !name_is(&pixels, "pixel_embeds") || !checked_dims(&pixels) ||
        pixels.fmt != RKNN_TENSOR_NCHW || !dims_are(&pixels, 4, output_dims) ||
        !(pixels.type == RKNN_TENSOR_FLOAT32 || identity_fp16(&pixels)))
        goto error;

    reason = "allocate bound native add_111";
    if (!allocate(s, &s->suffix, &seam, true, &s->suffix_input))
        goto error;
    reason = "import neck FPN0 into suffix";
    if (!import_fpn(s, &s->suffix, s->neck_outputs[0], &s->suffix_fd, &s->suffix_fpn0, &fpn0))
        goto error;
    return 0;

error:
    if (!destroy_suffix(s))
        return fail(err, err_size, "native suffix configuration and cleanup failed");
    return fail(err, err_size, reason);
}

PUBLIC int es3_read_fpn1(es3_session *s, uint64_t generation, float *output,
                         size_t count, char *err, size_t err_size)
{
    if (!s || !generation || generation != s->generation || !output || count != SEAM_N)
        return fail(err, err_size, "invalid generation or FPN1 output");
    rknn_tensor_mem *mem = s->neck_outputs[1];
    if (!mem || !mem->virt_addr || mem->size < SEAM_N * sizeof(_Float16) ||
        !check(s->api.mem_sync(s->neck.handle, mem, RKNN_MEMORY_SYNC_FROM_DEVICE), "neck FPN1 FROM_DEVICE"))
        return fail(err, err_size, "neck FPN1 readback failed");
    const _Float16 *packed = mem->virt_addr;
    const size_t plane = 144 * 144;
    for (size_t c = 0; c < 256; ++c)
        for (size_t p = 0; p < plane; ++p)
            output[c * plane + p] = (float)packed[((c / 8) * plane + p) * 8 + c % 8];
    return 0;
}

/* pixels is valid only on success and may be partially overwritten on failure. */
PUBLIC int es3_run_native_suffix(es3_session *s, uint64_t generation, const float *seam,
                                 size_t seam_count, float *pixels, size_t pixels_count,
                                 char *err, size_t err_size)
{
    if (!s || !generation || generation != s->generation || !s->suffix.alive ||
        !seam || seam_count != SEAM_N || !pixels || pixels_count != PIXELS_N ||
        overlaps(seam, seam_count, pixels, pixels_count))
        return fail(err, err_size, "invalid generation or suffix tensors");

    const size_t plane = 144 * 144;
    _Float16 *packed = s->suffix_input->virt_addr;
    for (size_t c = 0; c < 256; ++c)
        for (size_t p = 0; p < plane; ++p)
            if (!fp16_value(seam[c * plane + p], &packed[((c / 8) * plane + p) * 8 + c % 8]))
                return fail(err, err_size, "add_111 contains invalid FP16 input");

    if (!check(s->api.mem_sync(s->suffix.handle, s->suffix_input, RKNN_MEMORY_SYNC_TO_DEVICE),
               "suffix add_111 TO_DEVICE") ||
        !check(s->api.run(s->suffix.handle, NULL), "suffix run(NULL)"))
        return fail(err, err_size, "native suffix input synchronization or inference failed");

    const uint32_t output_bytes = PIXELS_N * sizeof(*pixels);
    rknn_output output = {
        .index = 0, .want_float = 1, .is_prealloc = 1,
        .buf = pixels, .size = output_bytes
    };
    if (!check(s->api.outputs_get(s->suffix.handle, 1, &output, NULL), "suffix preallocated output"))
        return fail(err, err_size, "get native suffix output");
    const bool valid = output.buf == pixels && output.size == output_bytes &&
                       output.is_prealloc == 1 && output.want_float == 1 && output.index == 0;
    /* A malformed descriptor must never transfer the caller's buffer to RKNN. */
    if (output.buf == pixels)
        output.is_prealloc = 1;
    if (!check(s->api.outputs_release(s->suffix.handle, 1, &output), "release suffix output"))
        return fail(err, err_size, "release native suffix output");
    if (!valid)
        return fail(err, err_size, "native suffix output descriptor mismatch");
    return 0;
}
