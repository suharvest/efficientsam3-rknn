#ifndef ES3_BRIDGE_V1_H
#define ES3_BRIDGE_V1_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct es3_session es3_session;

typedef struct {
    double image_submit_ms;
    double image_run_ms;
    double image_outputs_ms;
    double fpn2_pack_sync_ms;
    double neck_input_sync_ms;
    double neck_run_ms;
    double head_input_sync_ms;
    double head_run_ms;
    double head_outputs_ms;
} es3_timing_v1;

typedef struct {
    float *pred_logits; size_t pred_logits_n; /* 1,200,1 */
    float *pred_boxes; size_t pred_boxes_n; /* 1,200,4 */
    float *presence; size_t presence_n; /* 1,1 */
    float *mask_embeds; size_t mask_embeds_n; /* 200,256 */
    float *pixel_embeds; size_t pixel_embeds_n; /* 1,256,288,288 */
} es3_outputs_v1;

/* All counts are float elements. Return zero on success. Errors are written to
 * caller-owned err when provided. Initialize *session to NULL before create.
 * One thread owns each session for its whole lifetime. On failed set_image,
 * any previous image generation is invalid. Outputs are usable only on success.
 */
uint32_t es3_abi_version(void);
int es3_create(const char *runtime_lib, const char *encoder, const char *neck,
               const char *head, uint32_t core, es3_session **session,
               char *err, size_t err_size);
/* Fixed normalized FP32 NHWC image [1,1008,1008,3] and owned NCHW
 * FP32 FPN2 output [1,256,72,72]. A successful image is assigned a nonzero token.
 */
int es3_set_image(es3_session *session, const float *image, size_t image_n,
                  float *fpn2, size_t fpn2_n, uint64_t *generation,
                  es3_timing_v1 *timing, char *err, size_t err_size);
/* Ordered logical-FP32 prompt inputs: [5184,1,256], [3,1,256], [2,1,256].
 * Caller owns all buffers and reuses them only after the synchronous call.
 * Repeat select() on a valid generation without rerunning the encoder/neck.
 */
int es3_select(es3_session *session, uint64_t generation,
               const float *img_pos, size_t img_pos_n, const float *txt, size_t txt_n,
               const float *geo, size_t geo_n,
               es3_outputs_v1 *outputs, es3_timing_v1 *timing, char *err, size_t err_size);
int es3_destroy(es3_session **session);

#ifdef __cplusplus
}
#endif
#endif
