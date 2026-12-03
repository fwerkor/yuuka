// Reference driver for the pinned public llama.cpp used by Yuuka's benchmark.
// It consumes the exact same little-endian token stream as the Go diagnostic,
// requests logits at each 512-token boundary, and teacher-forces continuation.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}
std::vector<llama_token> read_tokens(const char *path) {
    std::ifstream f(path,std::ios::binary);
    if(!f)throw std::runtime_error("cannot open token stream");
    std::vector<llama_token> tokens;
    unsigned char bytes[4];
    while(f.read(reinterpret_cast<char *>(bytes),4)){
        uint32_t x=uint32_t(bytes[0]) | uint32_t(bytes[1])<<8 |
                   uint32_t(bytes[2])<<16 | uint32_t(bytes[3])<<24;
        if(x>INT32_MAX)throw std::runtime_error("invalid token");
        tokens.push_back(static_cast<llama_token>(x));
    }
    if(!f.eof()||f.gcount()!=0)throw std::runtime_error("truncated token stream");
    return tokens;
}
double cross_entropy(const float *p,int vocab,int target){
    if(!p)throw std::runtime_error("missing logits");
    double peak=*std::max_element(p,p+vocab),sum=0;
    for(int i=0;i<vocab;++i)sum+=std::exp(double(p[i])-peak);
    return peak+std::log(sum)-p[target];
}
void run(llama_model *model,std::vector<llama_token>& ids,int n,int decode){
    auto cp=llama_context_default_params();
    cp.n_ctx=(n+decode+31)/32*32;
    cp.n_batch=512;cp.n_ubatch=512;
    cp.n_threads=4;cp.n_threads_batch=4;
    cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto *ctx=llama_init_from_model(model,cp);
    if(!ctx)throw std::runtime_error("cannot initialize context");
    const int vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    for(int i=0;i<n+decode+1;++i)if(ids[i]>=vocab)throw std::runtime_error("token out of vocabulary");
    std::vector<float> prefill_logits(size_t((n+511)/512)*vocab);
    std::vector<float> decode_logits(size_t(decode)*vocab);
    auto start=Clock::now();
    int row=0;
    for(int i=0;i<n;i+=512){
        int count=std::min(512,n-i);
        if(llama_decode(ctx,llama_batch_get_one(ids.data()+i,count)))throw std::runtime_error("prefill failed");
        llama_synchronize(ctx);
        const float *p=llama_get_logits_ith(ctx,-1);
        if(!p)throw std::runtime_error("missing prefill logits");
        std::copy_n(p,vocab,prefill_logits.data()+size_t(row++)*vocab);
    }
    double pp=seconds(start);
    start=Clock::now();
    for(int i=0;i<decode;++i){
        if(llama_decode(ctx,llama_batch_get_one(ids.data()+n+i,1)))throw std::runtime_error("decode failed");
        llama_synchronize(ctx);
        const float *p=llama_get_logits_ith(ctx,-1);
        if(!p)throw std::runtime_error("missing decode logits");
        std::copy_n(p,vocab,decode_logits.data()+size_t(i)*vocab);
    }
    double tg=seconds(start),ce=0,dc=0;
    for(int i=0;i<row;++i)ce+=cross_entropy(prefill_logits.data()+size_t(i)*vocab,vocab,ids[std::min((i+1)*512,n)]);
    for(int i=0;i<decode;++i)dc+=cross_entropy(decode_logits.data()+size_t(i)*vocab,vocab,ids[n+i+1]);
    std::printf("LLAMA_REFERENCE prefix=%d decode=%d pp_tps=%.6f tg_tps=%.6f pp_seconds=%.6f tg_seconds=%.6f pp_ce=%.6f tg_ce=%.6f samples=%d\n",n,decode,n/pp,decode/tg,pp,tg,ce/row,dc/decode,row);
    std::fflush(stdout);
    llama_free(ctx);
}
}

int main(int argc,char **argv){
    if(argc<5){std::fprintf(stderr,"usage: %s model.gguf tokens.i32 decode prefix [prefix...]\n",argv[0]);return 1;}
    try{
        auto ids=read_tokens(argv[2]);int decode=std::stoi(argv[3]);
        if(decode<=0)throw std::runtime_error("invalid decode count");
        llama_backend_init();
        auto mp=llama_model_default_params();mp.n_gpu_layers=99;
        auto *model=llama_model_load_from_file(argv[1],mp);
        if(!model)throw std::runtime_error("cannot load reference model");
        for(int i=4;i<argc;++i){
            int n=std::stoi(argv[i]);
            if(n<=0||size_t(n)+decode+1>ids.size())throw std::runtime_error("invalid prefix");
            run(model,ids,n,decode);
        }
        llama_model_free(model);llama_backend_free();
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 2;}
    return 0;
}
