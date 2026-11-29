#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "es3_bridge.h"

int es3_read_fpn01(es3_session *, uint64_t, float *, size_t, float *, size_t, char *, size_t);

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
    es3_session *s=NULL;
    char err[250]={0};
    assert(es3_abi_version()==1);
    const char *bad_image = getenv("BAD_ENCODER_IMAGE");
    if (bad_image) {
        assert(es3_create("./libfake_bridge.so","enc","neck","head",1,&s,err,sizeof err) != 0);
        assert(!s && strstr(err, !strcmp(bad_image, "count") ? "encoder fixed I/O counts" : "encoder image native metadata"));
        puts("malformed encoder image metadata rejected");
        return 0;
    }
    if (getenv("FAIL_ENCODER_BIND") || getenv("BAD_ENCODER_ALLOCATION")) {
        const size_t original_fds = open_fds();
        assert(es3_create("./libfake_bridge.so", "enc", "neck", "head", 1, &s, err, sizeof err) != 0);
        assert(!s && strstr(err, "allocate/bind encoder native FP16 image"));
        assert(open_fds() == original_fds);
        puts("encoder allocation or binding failure cleaned up DMA memory and context");
        return 0;
    }
    if (getenv("BAD_NATIVE_TRUNK")) {
        assert(es3_create("./libfake_bridge.so","enc","neck","head",1,&s,err,sizeof err) != 0);
        assert(!s && strstr(err,"neck fixed"));
        puts("malformed neck native ABI rejected");
        return 0;
    }
    assert(es3_create("./libfake_bridge.so","enc","neck","head",1,&s,err,sizeof err)==0 && s);
    size_t image_n=1008*1008*3, fpn_n=256*72*72;
    float *image=calloc(image_n,sizeof(float)), *fpn=calloc(fpn_n,sizeof(float));
    assert(image && fpn);
    image[0] = 1.5f;
    image[1] = -4.5f;
    image[2] = 1.0f + 0x1p-11f;
    image[101] = 0x1p-24f;
    image[image_n - 1] = 65504.0f;
    float *seq[3];
    size_t seq_n[]={5184*256,3*256,2*256};
    for(unsigned i=0;i<3;++i){seq[i]=calloc(seq_n[i],sizeof(float));assert(seq[i]);seq[i][0]=i+3.25f;}
    size_t count[]={200,200*4,1,200*256,256*288*288};
    float *out[5];
    for(unsigned i=0;i<5;++i){out[i]=calloc(count[i],sizeof(float));assert(out[i]);}
    es3_outputs_v1 output={out[0],count[0],out[1],count[1],out[2],count[2],out[3],count[3],out[4],count[4]};
    es3_timing_v1 timing={0};
    uint64_t a=0,b=0;
    if (getenv("FAIL_ENCODER_SYNC")) {
        a = UINT64_MAX;
        fpn[0] = -2.0f;
        assert(es3_set_image(s, image, image_n, fpn, fpn_n, &a, &timing, err, sizeof err) != 0 && !a);
        assert(strstr(err, "encoder image TO_DEVICE sync") && timing.image_submit_ms == 0);
        assert(fpn[0] == -2.0f);
        assert(!unsetenv("FAIL_ENCODER_SYNC"));
        puts("failed encoder DMA sync leaves generation and output unpublished and can retry");
    }
    assert(es3_set_image(s,image,image_n,fpn,fpn_n,&a,&timing,err,sizeof err)==0 && a==1);
    assert(fpn[9*72*72+2]==1.5f);
    size_t plane0=288*288, plane1=144*144, fpn0_n=256*plane0, fpn1_n=256*plane1;
    float *fpn0=calloc(fpn0_n,sizeof(float)), *fpn1=calloc(fpn1_n,sizeof(float));
    assert(fpn0 && fpn1);
    assert(es3_read_fpn01(s,a+1,fpn0,fpn0_n,fpn1,fpn1_n,err,sizeof err)!=0);
    assert(es3_read_fpn01(s,a,fpn0,fpn0_n-1,fpn1,fpn1_n,err,sizeof err)!=0);
    assert(es3_read_fpn01(s,a,fpn0,fpn0_n,fpn0,fpn1_n,err,sizeof err)!=0);
    if (getenv("BAD_FROM_DEVICE")) {
        assert(es3_read_fpn01(s,a,fpn0,fpn0_n,fpn1,fpn1_n,err,sizeof err)!=0);
        assert(fpn0[9*plane0+19]==0 && fpn1[9*plane1+19]==0);
    } else {
        assert(es3_read_fpn01(s,a,fpn0,fpn0_n,fpn1,fpn1_n,err,sizeof err)==0);
        assert(fpn0[0]==1 && fpn1[0]==2);
        assert(fpn0[9*plane0+19]==2.5f && fpn1[9*plane1+19]==3.5f);
        assert(fpn0[fpn0_n-1]==-7.25f && fpn1[fpn1_n-1]==-8.25f);
    }
    free(fpn0); free(fpn1);
    puts("FPN0/1 D2H synchronization, NCHW lane/order and invalid-input atomicity PASS");
    for (unsigned k=0;k<2;++k) {
        assert(es3_select(s,a,seq[0],seq_n[0],seq[1],seq_n[1],seq[2],seq_n[2],&output,&timing,err,sizeof err)==0);
        for (unsigned i=0;i<5;++i) assert(out[i][0]==i+.75f);
    }
    const float invalid[] = {NAN, INFINITY, -65536.0f};
    memset(fpn, 0, fpn_n * sizeof(*fpn));
    fpn[0] = -0.75f;
    fpn[fpn_n - 1] = 11.25f;
    for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
        image[image_n - 1] = invalid[i];
        b = UINT64_MAX;
        assert(es3_set_image(s,image,image_n,fpn,fpn_n,&b,&timing,err,sizeof err)!=0 && !b);
        assert(strstr(err, "finite FP16") && timing.image_submit_ms == 0);
        assert(fpn[0] == -0.75f && fpn[fpn_n - 1] == 11.25f);
        for (size_t j = 1; j < fpn_n - 1; ++j)
            assert(fpn[j] == 0);
        assert(es3_select(s,a,seq[0],seq_n[0],seq[1],seq_n[1],seq[2],seq_n[2],&output,&timing,err,sizeof err)!=0);
        assert(strstr(err,"stale"));
    }
    image[image_n - 1] = 65504.0f;
    assert(es3_set_image(s,image,image_n,fpn,fpn_n,&b,&timing,err,sizeof err)==0 && b==2);
    assert(fpn[9*72*72+2] == 1.5f);
    puts("FP16 DMA bytes, late invalid values, and retry PASS");
    assert(es3_select(s,b,seq[0],seq_n[0],seq[1],seq_n[1],seq[2],seq_n[2],&output,&timing,err,sizeof err)==0);
    assert(es3_set_image(s,image,image_n-1,fpn,fpn_n,&b,&timing,err,sizeof err)!=0 && !b);
    assert(es3_destroy(&s)==0 && !s && es3_destroy(&s)==0);
    free(image);free(fpn);
    for(unsigned i=0;i<3;++i)free(seq[i]);
    for(unsigned i=0;i<5;++i)free(out[i]);
    puts("native bindings, FPN/trunk routing, stale generation, output ownership and cleanup PASS");
    return 0;
}
