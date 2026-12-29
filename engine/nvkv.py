"""Generate only the release E2M1/E4M3 CUDA path. No writes outside the caller's build."""
import re


def generate(root, write):
    if not __debug__:
        raise RuntimeError("NVFP4 generation needs assertions enabled")
    def source(name):
        return (root/'src/models/qwen4_moe'/name).read_text('utf8')

    # Use the same 144 bytes per 256 values as the q4 layout. Both scale bytes
    # in each legacy uint16 are now independent E4M3 scales, one per 16 values.
    quant=r'''
__device__ __forceinline__ float exp_nv_scale(unsigned char x) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(x,__NV_E4M3)));
}
__device__ __forceinline__ float exp_nv_value(unsigned int x, int shift) {
    return __half2float(__half(__nv_cvt_fp4_to_halfraw((x>>shift)&15u,__NV_E2M1)));
}
// Expand stored E2M1 values and their scale to E4M3 for the existing FP8
// tensor core MMA. No second block scale is needed in the MMA epilogue.
__device__ __forceinline__ uint64_t exp_nv_load(uint32_t packed,const uint16_t* scales,unsigned lane) {
    float sc=exp_nv_scale(reinterpret_cast<const uint8_t*>(scales)[lane>>1]);
    uint64_t result=0;
#pragma unroll
    for (int i=0;i<4;i++) {
        const float a=exp_nv_value(packed,8*i)*sc;
        const float b=exp_nv_value(packed,8*i+4)*sc;
        result|=uint64_t(f32x2_to_fp8x2_u16(a,b))<<(16*i);
    }
    return result;
}
__device__ __forceinline__ void exp_nv_store(float x,uint32_t tid,uint8_t* dst,uint16_t* scales) {
    float m=fabsf(x);
#pragma unroll
    for(int i=8;i;i>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,i,16));
    // Per-tensor scale is 1.0. Clamp the block scale to the least positive E4M3.
    uint8_t s=__nv_cvt_float_to_fp8(fmaxf(m/6.f,1.f/512.f),__NV_SATFINITE,__NV_E4M3);
    if(!(tid&15u)) reinterpret_cast<uint8_t*>(scales)[tid>>4]=s;
    unsigned code=__nv_cvt_float_to_fp4(x/exp_nv_scale(s),__NV_E2M1,cudaRoundNearest);
    unsigned hi=__shfl_down_sync(0xffffffffu,code,1);
    if(!(tid&1u))dst[tid>>1]=uint8_t((code&15u)|(hi<<4));
}
'''
    def expand(s):
        s=re.sub(r'uint32_t (pv[0-3])\b',r'uint64_t \1',s)
        s=re.sub(r'int4x4_to_fp8x4\((\S+) & 0xFFFFu\)',r'uint32_t(\1)',s)
        s=re.sub(r'int4x4_to_fp8x4\((\S+) >> 16\)',r'uint32_t(\1 >> 32)',s)
        assert not re.search(r'^\s*[^/\n].*\bint4x4_to_fp8x4\(',s,re.M) or all('//' in l for l in s.splitlines() if 'int4x4_to_fp8x4(' in l)
        return s
    s=source('ops_qsa_common.cuh').replace('#include "ops_common.cuh"','#include "ops_common.cuh"\n#include <cuda_fp4.h>')
    s=s[:s.index('__device__ __forceinline__ void quantize_256_i4_group32')]+quant+s[s.index('__device__ __forceinline__ const uint8_t* kv_layer_page_ro'):]
    write('ops_qsa_common.cuh',expand(s))
    s=source('ops_qsa_decode.cu').replace('quantize_256_i4_group32','exp_nv_store')
    left,right=s.split('// Unpacks 4 INT4 nibbles',1)
    left=left.replace('decode_i4_nib(','exp_nv_value(')
    for k in 'kv':
        left=left.replace(f'f16_to_f32({k}s_ptr[grp4])',f'exp_nv_scale(reinterpret_cast<const uint8_t*>({k}s_ptr)[lane>>1])')
        v=f'reinterpret_cast<const uint32_t*>({k}_row_ptr)[lane]'
        assert right.count(v)==2 and left.count('exp_nv_scale(reinterpret_cast<const uint8_t*>('+k+'s_ptr)')==2
        right=right.replace(v,f'exp_nv_load({v},{k}s_ptr,lane)')
    right=right.replace('f16_to_f32(ks_ptr[lane])','1.0f',2).replace('(lane < 8u) ? vs_ptr[lane] : 0u','0x3c00u')
    right=re.sub(r'uint32_t (pk = exp_nv_load|pv\[8\]|p[0-3] = pv\[g4)',r'uint64_t \1',right)
    assert right.count('vs_ptr[lane]')==1
    write('ops_qsa_decode.cu',expand(left+'// Unpacks 4 INT4 nibbles'+right))
    s=source('ops_qsa_prefill.cu')
    for k in 'kv':
        v=f'reinterpret_cast<const uint32_t*>({k}_base + ridx * 128u)[lane]'
        assert s.count(v)==3
        s=s.replace(v,f'exp_nv_load({v},{k}s_base+ridx*8u,lane)')
        for j in range(4):
            s,n=re.subn(rf'(p{k}_out\[sb\]\[{j}\]) = ({k}p\[[^\]]+\]);',rf'\1 = exp_nv_load(\2,{k}s_base+(r0+{j}u*h_kv)*8u,lane);',s)
            assert n==1
    s,n=re.subn(r'\*reinterpret_cast<const uint4\*>\([kv]s_base \+ (?:ridx|rs) \* 8u\)','make_uint4(0x3c003c00u,0x3c003c00u,0x3c003c00u,0x3c003c00u)',s)
    assert n==8,n
    s=re.sub(r'uint32_t (kv_reg|pk_out|pv_out)\[',r'uint64_t \1[',s)
    write('ops_qsa_prefill.cu',expand(s))
    s=(root/'src/main.cpp').read_text('utf8')
    s=s.replace('mode == "int4"','mode == "nvfp4-test"').replace('q4_kv = true;\n                kv_mode_explicit',r'''q4_kv = true;
                std::fprintf(stderr,"[test] NVFP4 KV E2M1 + E4M3 group16\n");
                kv_mode_explicit''')
    assert '[test]' in s
    # The native launcher is the only consumer. Give KV snapshots a distinct
    # format ID and keep the legacy binary for INT4 and Wave29.
    s=s.replace('nvfp4-test','nvfp4').replace('[test] NVFP4','[native] NVFP4')
    s=s.replace('"INT4"', '"NVFP4"').replace("kv-mode int4", "kv-mode nvfp4").replace("kv_mode=int4","kv_mode=nvfp4").replace("int8|int4","int8|nvfp4").replace("'int8', or 'int4'", "'int8', or 'nvfp4'")
    # Limit replacements to messages, never change integer or CUDA types.
    cache=source("engine_cache.cpp")
    assert cache.count('(q4_kv_ ? 1u : 0u)')==1
    write("engine_cache.cpp",cache.replace('(q4_kv_ ? 1u : 0u)','(q4_kv_ ? 2u : 0u)'))
    write('main.cpp',s)
