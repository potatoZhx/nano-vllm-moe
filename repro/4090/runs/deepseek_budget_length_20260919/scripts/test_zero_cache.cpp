#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
int main(int argc, char **argv) {
    bool signed_ids = argc>1 && strcmp(argv[1],"signed")==0;
    bool zero = getenv("MOE_SPAC_ZERO_CACHE") && strcmp(getenv("MOE_SPAC_ZERO_CACHE"),"1")==0;
    ggml_init_params params={32*1024*1024,nullptr,false};
    auto ctx=ggml_init(params);
    auto w=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,32,8,64);
    auto x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,32,1,2);
    auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,6,2);
    for(int e=0;e<64;e++) for(int j=0;j<8;j++) for(int k=0;k<32;k++)
        ((ggml_fp16_t*)w->data)[e*256+j*32+k]=ggml_fp32_to_fp16(float((e+j+k)%7-3));
    for(int t=0;t<2;t++) for(int k=0;k<32;k++) ((float*)x->data)[t*32+k]=float((t+k)%5-2);
    int expert[12]={0,63,2,63,17,1,63,0,17,4,4,32};
    for(int i=0;i<12;i++)((int32_t*)ids->data)[i]=expert[i]-(signed_ids?1000:0);
    auto y=ggml_mul_mat_id(ctx,w,x,ids);auto graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,y);
    if(ggml_graph_compute_with_ctx(ctx,graph,4)!=GGML_STATUS_SUCCESS)return 2;
    int checked=0;
    for(int t=0;t<2;t++)for(int r=0;r<6;r++)for(int j=0;j<8;j++){
        float expected=0;int e=expert[t*6+r];
        if(zero||signed_ids)for(int k=0;k<32;k++)expected+=float((e+j+k)%7-3)*float((t+k)%5-2);
        float actual=((float*)y->data)[(t*6+r)*8+j];
        if(actual!=expected){fprintf(stderr,"Mismatch t=%d r=%d j=%d: %.6f vs %.6f\n",t,r,j,actual,expected);return 1;}
        checked++;
    }
    printf("PASS: %d exact outputs; zero=%d signed_ids=%d; boundary IDs and repeated experts\n",checked,zero,signed_ids);
    ggml_free(ctx);return 0;
}
