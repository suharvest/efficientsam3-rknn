#define _GNU_SOURCE
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "rknn_api.h"

enum model {ENC, NECK, HEAD, SUFFIX};
struct state {
    enum model model;
    bool live, ran;
    rknn_tensor_mem *encoder_image;
    unsigned image_sync_attempts, image_sync_failures;
    unsigned allocations, synced;
    rknn_tensor_mem *im[6], *out[2];
};
static struct state models[16];
static unsigned next_context, enc_runs, neck_runs;
static const uint32_t sides[] = {288,144,72};
static const uint32_t sequence[] = {5184,3,2};
static const char *fnames[] = {"fpn0","fpn1","fpn2","img_pos","txt_feats","geo_embeds"};
static const char *onames[] = {"pred_logits","pred_boxes","presence","mask_embeds","pixel_embeds"};
static const uint32_t ranks[] = {3,3,2,2,4};
static const uint32_t shapes[][4] = {{1,200,1},{1,200,4},{1,1},{200,256},{1,256,288,288}};

static struct state *state(rknn_context ctx)
{
    assert(ctx>0 && ctx<=next_context && models[ctx].live);
    return &models[ctx];
}
int rknn_init(rknn_context *ctx,void *name,uint32_t size,uint32_t flags,rknn_init_extend *extend)
{
    assert(name && !size && !flags && !extend);
    *ctx=++next_context;
    assert(*ctx<16);
    models[*ctx]=(struct state){.live=true,.model=!strcmp(name,"enc")?ENC:!strcmp(name,"neck")?NECK:!strcmp(name,"suffix")?SUFFIX:HEAD};
    return 0;
}
int rknn_set_core_mask(rknn_context ctx,rknn_core_mask core)
{
    (void)state(ctx); assert(core==RKNN_NPU_CORE_0); return 0;
}
static void tensor(rknn_tensor_attr *a,const char *name,rknn_tensor_format fmt,uint32_t n,
                   const uint32_t *shape,bool native)
{
    snprintf(a->name,sizeof(a->name),"%s",name);
    a->n_dims=n; a->fmt=fmt; a->n_elems=1;
    memcpy(a->dims,shape,n*sizeof(*shape));
    for (unsigned j=0;j<n;++j) a->n_elems*=shape[j];
    a->type=native?RKNN_TENSOR_FLOAT16:RKNN_TENSOR_FLOAT32;
    if (native) {a->qnt_type=RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC; a->scale=1;}
    a->size_with_stride=a->size=a->n_elems*(native?2:4);
}
static void fpn(rknn_tensor_attr *a,unsigned i,bool native)
{
    uint32_t s=sides[i];
    if (native)
        tensor(a,fnames[i],RKNN_TENSOR_NC1HWC2,5,(uint32_t[]){1,32,s,s,8},true);
    else
        tensor(a,fnames[i],RKNN_TENSOR_NHWC,4,(uint32_t[]){1,s,s,256},false);
}
static void spec(rknn_context ctx,rknn_query_cmd cmd,rknn_tensor_attr *a)
{
    enum model m=state(ctx)->model;
    unsigned i=a->index;
    bool in=cmd==RKNN_QUERY_INPUT_ATTR||cmd==RKNN_QUERY_NATIVE_INPUT_ATTR;
    bool native=cmd==RKNN_QUERY_NATIVE_INPUT_ATTR||cmd==RKNN_QUERY_NATIVE_OUTPUT_ATTR;
    if (m == SUFFIX) {
        if (in) {
            assert(i < 2);
            fpn(a, i == 0 ? 1 : 0, native);
            if (i == 0)
                strcpy(a->name, "add_111");
            if (native)
                a->w_stride = i == 0 ? 144 : 288;
            if (native && i == 1 && getenv("BAD_SUFFIX_LAYOUT"))
                a->w_stride = 304;
        } else {
            assert(i == 0 && !native);
            tensor(a, "pixel_embeds", RKNN_TENSOR_NCHW, 4, shapes[4], false);
        }
    } else if (m==ENC && in) {
        assert(i == 0 && native);
        const char *bad = getenv("BAD_ENCODER_IMAGE");
        if (bad && !strcmp(bad, "format"))
            tensor(a,"image",RKNN_TENSOR_NCHW,4,(uint32_t[]){1,3,1008,1008},true);
        else
            tensor(a,"image",RKNN_TENSOR_NHWC,4,(uint32_t[]){1,1008,1008,3},true);
        a->w_stride = getenv("ENCODER_ZERO_WIDTH") ? 0 : 1008;
        a->h_stride = getenv("ENCODER_EXPLICIT_HEIGHT") ? 1008 : 0;
        if (bad && !strcmp(bad, "name"))
            strcpy(a->name, "other");
        if (bad && !strcmp(bad, "index"))
            a->index = 1;
        if (bad && !strcmp(bad, "shape"))
            a->dims[2] = 1007;
        if (bad && !strcmp(bad, "padded-size"))
            a->size_with_stride += 2;
        if (bad && !strcmp(bad, "width-stride"))
            a->w_stride = 1024;
        if (bad && !strcmp(bad, "height-stride"))
            a->h_stride = 1024;
        if (bad && !strcmp(bad, "type"))
            a->type = RKNN_TENSOR_FLOAT32;
        if (bad && !strcmp(bad, "quant"))
            a->scale = 2.0f;
        if (bad && !strcmp(bad, "zero-point"))
            a->zp = 1;
        if (bad && !strcmp(bad, "elements"))
            --a->n_elems;
        if (bad && !strcmp(bad, "bytes"))
            a->size -= 2;
    } else if (m==NECK && in) {
        assert(i==0);
        if (native && getenv("NECK_NC1")) {
            tensor(a,"conv2d_74",RKNN_TENSOR_NC1HWC2,5,(uint32_t[]){1,128,32,32,8},true);
            a->w_stride=32;
        } else {
            tensor(a,"conv2d_74",RKNN_TENSOR_NCHW,4,(uint32_t[]){1,1024,32,32},native);
        }
        if (native && getenv("BAD_NATIVE_TRUNK"))
            a->type=RKNN_TENSOR_INT8;
    } else if (m==ENC && i==1) {
        tensor(a,"conv2d_74",RKNN_TENSOR_NHWC,4,(uint32_t[]){1,32,32,1024},false);
    } else if (m==ENC || m==NECK || (m==HEAD && in && i<3)) {
        fpn(a,m==ENC?2:i,native);
        if (native && m==HEAD)
            a->w_stride=sides[i];
    } else if (in) {
        assert(i<6);
        uint32_t dims[]={sequence[i-3],1,256,1,1};
        tensor(a,fnames[i],RKNN_TENSOR_UNDEFINED,native?5:3,dims,native);
    } else {
        assert(i<5);
        tensor(a,onames[i],RKNN_TENSOR_NCHW,ranks[i],shapes[i],false);
    }
}
int rknn_query(rknn_context ctx,rknn_query_cmd cmd,void *dst,uint32_t size)
{
    enum model m=state(ctx)->model;
    assert(dst&&size);
    if (cmd==RKNN_QUERY_IN_OUT_NUM) {
        rknn_input_output_num *n=dst; n->n_input=m==HEAD?6:m==SUFFIX?2:1; n->n_output=m==HEAD?5:m==SUFFIX?1:2;
        const char *bad = getenv("BAD_ENCODER_IMAGE");
        if (m == ENC && bad && !strcmp(bad, "count"))
            ++n->n_input;
    } else if (cmd==RKNN_QUERY_SDK_VERSION) {
        rknn_sdk_version *v=dst; strcpy(v->api_version,"mock"); strcpy(v->drv_version,"mock");
    } else spec(ctx,cmd,dst);
    return 0;
}
rknn_tensor_mem *rknn_create_mem(rknn_context ctx,uint32_t size)
{
    rknn_tensor_mem *m=calloc(1,sizeof(*m)); assert(m);
    m->fd=memfd_create("mock-rknn",MFD_CLOEXEC); assert(m->fd>=0 && !ftruncate(m->fd,size));
    m->virt_addr=mmap(NULL,size,PROT_READ|PROT_WRITE,MAP_SHARED,m->fd,0);
    assert(m->virt_addr!=MAP_FAILED); m->size=size; m->flags=RKNN_TENSOR_MEMORY_FLAGS_ALLOC_INSIDE;
    struct state *s = state(ctx);
    ++s->allocations;
    if (s->model == ENC) {
        assert(!s->encoder_image && size == 6096384);
        s->encoder_image = m;
        if (getenv("BAD_ENCODER_ALLOCATION"))
            m->offset = 2;
    }
    return m;
}
rknn_tensor_mem *rknn_create_mem_from_fd(rknn_context ctx,int32_t fd,void *virt,uint32_t size,int32_t offset)
{
    enum model destination = state(ctx)->model;
    assert((destination == HEAD || destination == SUFFIX) && fd >= 0 && virt && !offset);
    if (destination == SUFFIX && getenv("FAIL_SUFFIX_IMPORT"))
        return NULL;
    bool mapped=false;
    for (unsigned i=1;i<=next_context;++i)
        if (models[i].live && models[i].model==NECK)
            for (unsigned j=0;j<2;++j)
                mapped |= (destination == HEAD || j == 0) && models[i].out[j] && models[i].out[j]->virt_addr==virt;
    assert(mapped);
    rknn_tensor_mem *m=calloc(1,sizeof(*m)); assert(m);
    *m=(rknn_tensor_mem){.fd=fd,.virt_addr=virt,.size=size,.flags=RKNN_TENSOR_MEMORY_FLAGS_FROM_FD};
    ++state(ctx)->allocations; return m;
}
int rknn_set_io_mem(rknn_context ctx,rknn_tensor_mem *mem,rknn_tensor_attr *a)
{
    struct state *s=state(ctx);
    assert(mem && a->index<6);
    if (s->model == ENC) {
        assert(mem == s->encoder_image && mem->offset == 0);
        rknn_tensor_attr expected = {.index = 0};
        spec(ctx, RKNN_QUERY_NATIVE_INPUT_ATTR, &expected);
        expected.pass_through = 1;
        assert(a->index == expected.index && a->pass_through == expected.pass_through);
        assert(a->n_dims == expected.n_dims && !memcmp(a->dims, expected.dims, sizeof(a->dims)));
        assert(!strcmp(a->name, expected.name) && a->n_elems == expected.n_elems);
        assert(a->fmt == expected.fmt && a->type == expected.type && a->qnt_type == expected.qnt_type);
        assert(a->scale == expected.scale && a->zp == expected.zp && a->fl == expected.fl);
        assert(a->size == expected.size && a->size_with_stride == expected.size_with_stride);
        assert(a->w_stride == expected.w_stride && a->h_stride == expected.h_stride);
        if (getenv("FAIL_ENCODER_BIND"))
            return -1;
    }
    if (a->pass_through) {
        assert(!s->im[a->index]);
        s->im[a->index]=mem;
    } else {
        assert(s->model==NECK && a->index<2 && !s->out[a->index]);
        s->out[a->index]=mem;
    }
    return 0;
}
int rknn_mem_sync(rknn_context ctx,rknn_tensor_mem *mem,rknn_mem_sync_mode mode)
{
    struct state *s=state(ctx);
    if (mode == RKNN_MEMORY_SYNC_FROM_DEVICE) {
        assert(s->model == NECK && s->ran);
        for (unsigned i = 0; i < 2; ++i) {
            if (s->out[i] == mem) {
                assert(i == 1 || !getenv("NO_CPU_FPN0"));
                size_t plane = (size_t)sides[i] * sides[i];
                ((_Float16 *)mem->virt_addr)[(plane + 19) * 8 + 1] = (_Float16)(2.5f + i);
                ((_Float16 *)mem->virt_addr)[plane * 256 - 1] = (_Float16)(-7.25f - i);
                return getenv("BAD_FROM_DEVICE") && i == 1 ? -1 : 0;
            }
        }
        assert(false);
    }
    assert(mode==RKNN_MEMORY_SYNC_TO_DEVICE);
    if (s->model == ENC) {
        assert(s->im[0] == mem && mem == s->encoder_image && s->synced == 0);
        assert(++s->image_sync_attempts <= 3);
        const size_t image_n = 1008 * 1008 * 3;
        const uint16_t first[] = {0x3e00, 0xc480, 0x3c00};
        assert(mem->size == image_n * sizeof(uint16_t));
        for (size_t i = 0; i < image_n; ++i) {
            uint16_t bits;
            memcpy(&bits, (const unsigned char *)mem->virt_addr + i * sizeof(bits), sizeof(bits));
            uint16_t expected = i < 3 ? first[i] : i == 101 ? 0x0001 : i == image_n - 1 ? 0x7bff : 0;
            assert(bits == expected);
        }
        if (getenv("FAIL_ENCODER_SYNC")) {
            ++s->image_sync_failures;
            return -1;
        }
    }
    for (unsigned i=0;i<6;++i) if (s->im[i]==mem) {
        assert(s->model != SUFFIX || i == 0);
        s->synced|=1u<<i;
        return 0;
    }
    assert(false); return -1;
}
int rknn_inputs_set(rknn_context ctx,uint32_t n,rknn_input inputs[])
{
    (void)ctx;
    (void)n;
    (void)inputs;
    assert(false);
    return -1;
}
int rknn_run(rknn_context ctx,rknn_run_extend *ext)
{
    struct state *s=state(ctx);
    if (s->model==ENC) {
        assert(ext && !ext->non_block && s->synced == 1);
        s->synced = 0;
        ++enc_runs;
    } else if (s->model==NECK) {
        assert(!ext && (s->synced&1) && s->out[0] && s->out[1]);
        size_t at=getenv("NECK_NC1") ? (32*32+2)*8+1 : 9*32*32+2;
        assert(((_Float16 *)s->im[0]->virt_addr)[at] == (_Float16)2.5f);
        s->synced=0;
        ++neck_runs;
        *((_Float16 *)s->out[0]->virt_addr)=(_Float16)neck_runs;
        *((_Float16 *)s->out[1]->virt_addr)=(_Float16)(neck_runs+1);
    } else if (s->model == SUFFIX) {
        assert(!ext && s->synced == 1 && s->im[0] && s->im[1]);
        assert(neck_runs == enc_runs && neck_runs > 0);
        const _Float16 *seam = s->im[0]->virt_addr;
        assert(seam[(144 * 144 + 19) * 8 + 1] == (_Float16)3.25f);
        assert(seam[256 * 144 * 144 - 1] == (_Float16)-4.5f);
        _Float16 shared;
        assert(pread(s->im[1]->fd, &shared, sizeof(shared), 0) == sizeof(shared));
        assert(shared == (_Float16)neck_runs);
        s->synced = 0;
    } else {
        assert(ext && !ext->non_block && (s->synced&0x3cu)==0x3cu);
        assert(neck_runs==enc_runs && neck_runs>0);
        for (unsigned i=0;i<2;++i) {
            _Float16 x;
            assert(pread(s->im[i]->fd,&x,sizeof(x),0)==sizeof(x));
            assert(x==(_Float16)(enc_runs+i));
        }
        assert(((_Float16 *)s->im[2]->virt_addr)[(72*72+2)*8+1] == (_Float16)1.5f);
        for (unsigned i=3;i<6;++i) assert(((_Float16 *)s->im[i]->virt_addr)[0]==(_Float16)(i+.25f));
        s->synced&=4;
    }
    s->ran=true;return 0;
}
static float *suffix_caller;
static bool suffix_pending;

int rknn_outputs_get(rknn_context ctx,uint32_t count,rknn_output out[],rknn_output_extend *ext)
{
    struct state *s=state(ctx);
    assert(!ext && s->ran && s->model!=NECK && count==(s->model==ENC?2U:s->model==SUFFIX?1U:5U));
    for (unsigned i=0;i<count;++i) {
        rknn_tensor_attr a={.index=i};
        spec(ctx,RKNN_QUERY_OUTPUT_ATTR,&a);
        if (s->model==HEAD) {
            assert(out[i].is_prealloc && out[i].size==a.size && out[i].buf);
            ((float *)out[i].buf)[0]=i+.75f;
        } else if (s->model == SUFFIX) {
            assert(!suffix_pending && out[i].is_prealloc == 1 && out[i].want_float == 1);
            assert(out[i].index == 0 && out[i].buf && out[i].size == a.n_elems * sizeof(float));
            if (getenv("FAIL_SUFFIX_GET"))
                return -1;
            suffix_pending = true;
            suffix_caller = out[i].buf;
            if (getenv("BAD_SUFFIX_POINTER")) {
                out[i].buf = malloc(a.n_elems * sizeof(float));
                assert(out[i].buf);
                out[i].is_prealloc = 0;
            }
            ((float *)out[i].buf)[0] = (float)neck_runs + .25f;
            ((float *)out[i].buf)[a.n_elems - 1] = (float)neck_runs + .125f;
            if (getenv("BAD_SUFFIX_OUTPUT"))
                out[i].size -= sizeof(float);
            if (getenv("BAD_SUFFIX_OWNERSHIP"))
                out[i].is_prealloc = 0;
            if (getenv("BAD_SUFFIX_FLOAT"))
                out[i].want_float = 0;
            if (getenv("BAD_SUFFIX_INDEX"))
                out[i].index = 1;
        } else {
            assert(!out[i].is_prealloc && out[i].want_float && out[i].index == i);
            out[i].size=a.size;out[i].buf=calloc(1,a.size);assert(out[i].buf);
            ((float *)out[i].buf)[2*(i?1024:256)+9]=i?2.5f:1.5f;
        }
    }
    return 0;
}
int rknn_outputs_release(rknn_context ctx,uint32_t n,rknn_output out[])
{
    if (state(ctx)->model == SUFFIX) {
        assert(n == 1 && suffix_pending);
        assert(out[0].is_prealloc == (out[0].buf == suffix_caller));
        suffix_pending = false;
        if (!out[0].is_prealloc)
            free(out[0].buf);
        return getenv("FAIL_SUFFIX_RELEASE") ? -1 : 0;
    }
    for(unsigned i=0;i<n;++i) if (!out[i].is_prealloc) free(out[i].buf);
    return 0;
}
int rknn_destroy_mem(rknn_context ctx,rknn_tensor_mem *mem)
{
    struct state *s=state(ctx);assert(s->allocations);
    if (s->model == ENC) {
        assert(s->encoder_image == mem);
        s->encoder_image = NULL;
    }
    if (s->model==NECK)
        for (unsigned i=1;i<=next_context;++i)
            assert(!models[i].live || (models[i].model!=HEAD && models[i].model!=SUFFIX));
    if(mem->flags==RKNN_TENSOR_MEMORY_FLAGS_ALLOC_INSIDE) {
        assert(!munmap(mem->virt_addr,mem->size));
        assert(!close(mem->fd));
    } else assert(mem->flags==RKNN_TENSOR_MEMORY_FLAGS_FROM_FD);
    free(mem);--s->allocations;return 0;
}
int rknn_destroy(rknn_context ctx)
{
    struct state *s=state(ctx);assert(!s->allocations);
    assert(s->model != SUFFIX || !suffix_pending);
    if (s->model == ENC) {
        assert(!s->encoder_image && !s->synced);
        assert(s->image_sync_attempts == enc_runs + s->image_sync_failures);
    }
    s->live=false;return 0;
}
