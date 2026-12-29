// Exercise independent 16-wide scales, both signs, all positive E2M1 codes,
// low-to-high nibble order, zero and the FP8 MMA input conversion on device.
#include "kvfp/ops_qsa_common.cuh"
#include <cstdio>
#include <cmath>
using namespace extensa::models::qwen4_moe::kernels::qsa_internal;
__global__ void check(unsigned char* out) {
    int i=threadIdx.x;
    float code[8]={0,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    float v=code[i&7]*ldexpf(1.f,(i>>4)%8-5);
    exp_nv_store((i&8)?-v:v,i,out,(uint16_t*)(out+128));
    __syncthreads();
    if(i<32) ((uint64_t*)(out+144))[i]=exp_nv_load(((uint32_t*)out)[i],(uint16_t*)(out+128),i);
}
int main(){
    unsigned char buf[400]={}, *out=nullptr;
    auto status = cudaMalloc(&out,sizeof(buf));
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA allocation failed (%d): %s\n", int(status), cudaGetErrorString(status));
        return 1;
    }
    check<<<1,256>>>(out);
    auto rc=cudaMemcpy(buf,out,sizeof(buf),cudaMemcpyDeviceToHost);
    cudaFree(out);
    if(rc!=cudaSuccess){
        fprintf(stderr, "CUDA probe failed (%d): %s\n", int(rc), cudaGetErrorString(rc));
        return 2;
    }
    float mag[8]={0,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    for(int i=0;i<256;i++){
        int exp=(i>>4)%8-5, s=buf[128+(i>>4)], nib=(buf[i/2]>>(4*(i&1)))&15;
        int x=buf[144+i],e=(x>>3)&15;
        float got=(x&128?-1.f:1.f)*ldexpf((e?1.f:0.f)+(x&7)/8.f,e?e-7:-6);
        float val=(i&8?-1.f:1.f)*ldexpf(mag[i&7],exp);
        if(s!=((exp+7)<<3) || nib!=(i&15) || got!=val){
            printf("FAIL idx=%d scale=%d nib=%d got=%g expect=%g\n",i,s,nib,got,val);
            return 3;
        }
    }
    puts("PASS NVFP4 device: 16 independent E4M3 scales, 256 E2M1 values and MMA input lanes");
}
