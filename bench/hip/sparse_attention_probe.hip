#include "../../kernels/hip/prefill/attention_wmma.hip"
#include "ssa_index_probe.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
void check(hipError_t e) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e));
        std::exit(1);
    }
}

template <typename T> struct Device {
    T *p = nullptr;
    explicit Device(size_t n) { check(hipMalloc(&p, n*sizeof(T))); }
    ~Device(){ (void)hipFree(p); }
    void upload(const std::vector<T>& x){check(hipMemcpy(p,x.data(),x.size()*sizeof(T),hipMemcpyHostToDevice));}
    void download(std::vector<T>& x){check(hipMemcpy(x.data(),p,x.size()*sizeof(T),hipMemcpyDeviceToHost));}
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

template <typename F> float timing(F f, int iterations) {
    hipEvent_t a,b;
    check(hipEventCreate(&a));check(hipEventCreate(&b));
    f();check(hipDeviceSynchronize());
    check(hipEventRecord(a));
    for(int i=0;i<iterations;++i)f();
    check(hipEventRecord(b));check(hipEventSynchronize(b));
    float ms;check(hipEventElapsedTime(&ms,a,b));
    check(hipEventDestroy(a));check(hipEventDestroy(b));
    return ms/iterations;
}

void run(int length, int rows, int budget, int heads) {
    constexpr int hd=256,kv_heads=2,page=32,tile=16;
    const int groups=heads/4,position=length-rows,tiles=(rows+15)/16;
    const int pages=(length+page-1)/page, all=(length+tile-1)/tile;
    std::mt19937 rng(2026);
    std::normal_distribution<float> norm(0.f,0.5f);
    std::vector<float> q(size_t(rows)*heads*hd*2);
    for(auto &x:q)x=norm(rng);
    std::vector<__half> k(size_t(pages)*page*kv_heads*hd), v(k.size());
    for(auto &x:k)x=__float2half(norm(rng));
    for(auto &x:v)x=__float2half(norm(rng));
    std::vector<int32_t> table(pages);
    for(int i=0;i<pages;++i)table[i]=i;
    std::shuffle(table.begin(),table.end(),rng);
    Device<float> dq(q.size()), dense(size_t(rows)*heads*hd), sparse(size_t(rows)*heads*hd);
    Device<__half> dk(k.size()),dv(v.size());Device<int32_t> dt(table.size());
    dq.upload(q);dk.upload(k);dv.upload(v);dt.upload(table);

    std::vector<int32_t> list(size_t(tiles)*groups*all),counts(size_t(tiles)*groups);
    Device<int32_t> di(list.size()), dc(counts.size());
    auto make_lists=[&](int max_tiles) {
        for(int r=0;r<tiles;++r)for(int g=0;g<groups;++g){
            const int available=(position+std::min(rows,(r+1)*tile)+tile-1)/tile;
            const int count=std::min(available,max_tiles);
            const int row=r*groups+g;
            counts[row]=count;
            auto *dst=list.data()+size_t(row)*all;
            // Full lists enumerate every tile. Bounded lists include tile 0,
            // recent tiles and evenly spaced history. This is NOT an index benchmark.
            const int local=std::min(count,std::min(8,available));
            const int remote=count-local;
            for(int i=0;i<remote;++i)dst[i]=int(int64_t(i)*(available-local)/remote);
            for(int i=0;i<local;++i)dst[remote+i]=available-local+i;
        }
        di.upload(list);dc.upload(counts);
    };
    auto full=[&](){check(yuuka::launch_attention_prefill_paged_wmma_f32(
        dense.p,dq.p,dk.p,dv.p,dt.p,page,kv_heads,heads,hd,kv_heads*hd,
        rows,position,1.f/std::sqrt(float(hd)),YUUKA_DTYPE_F16,0,nullptr));};
    auto part=[&](){check(yuuka::launch_attention_prefill_sparse_wmma_f32(
        sparse.p,dq.p,dk.p,dv.p,dt.p,page,kv_heads,heads,rows,position,
        1.f/std::sqrt(float(hd)),di.p,all,dc.p,nullptr));};
    make_lists(all);full();part();check(hipDeviceSynchronize());
    std::vector<float> a(size_t(rows)*heads*hd),b(a.size());
    dense.download(a);sparse.download(b);float maxdiff=0;
    for(size_t i=0;i<a.size();++i){
        if(!std::isfinite(a[i])||!std::isfinite(b[i]))std::exit(2);
        maxdiff=std::max(maxdiff,std::abs(a[i]-b[i]));
    }
    if(maxdiff>2e-5f){std::fprintf(stderr,"full-list mismatch %g\n",maxdiff);std::exit(2);}
    make_lists(budget/tile);part();check(hipDeviceSynchronize());sparse.download(b);
    // Independent CPU reference for three query positions and representative
    // heads, including causal masking and nonidentity page-table mapping.
    float err=0;
    for(int r: {0,rows/2,rows-1})for(int h:{0,heads/2,heads-1}){
        int row=(r/tile)*groups+h/4,kv=h/(heads/kv_heads);
        const auto *qq=q.data()+(size_t(r)*heads+h)*hd*2;
        std::vector<int> ids;std::vector<float> scores;
        for(int j=0;j<counts[row];++j)for(int z=0;z<tile;++z){
            int pos=list[size_t(row)*all+j]*tile+z;
            if(pos>position+r)continue;
            int phy=table[pos/page]*page+pos%page;
            const auto *kk=k.data()+(size_t(phy)*kv_heads+kv)*hd;
            float dot=0;for(int d=0;d<hd;++d)dot+=__half2float(__float2half(qq[d]))*__half2float(kk[d]);
            ids.push_back(phy);scores.push_back(dot/std::sqrt(float(hd)));
        }
        float peak=*std::max_element(scores.begin(),scores.end()),sum=0;
        for(auto &x:scores){x=std::exp(x-peak);sum+=x;}
        for(int d=0;d<hd;++d){
            float ref=0;
            for(size_t i=0;i<ids.size();++i)
                ref+=scores[i]/sum*__half2float(v[(size_t(ids[i])*kv_heads+kv)*hd+d]);
            ref/=1+std::exp(-qq[hd+d]);
            const float actual=b[(size_t(r)*heads+h)*hd+d];
            if(!std::isfinite(actual))std::exit(2);
            err=std::max(err,std::abs(ref-actual));
        }
    }
    if(err>1e-3f){std::fprintf(stderr,"sparse CPU mismatch %g\n",err);std::exit(2);}
    float dense_ms=timing(full,3),sparse_ms=timing(part,5);
    std::printf("context=%d rows=%d heads=%d budget=%d full_diff=%g cpu_diff=%g dense_ms=%.4f sparse_ms=%.4f ratio=%.3f\n",
        length,rows,heads,budget,maxdiff,err,dense_ms,sparse_ms,dense_ms/sparse_ms);
    std::fflush(stdout);
    // The integrated probe uses an aligned 128-row append and fixed-size lists.
    // Synthetic random codebook directions isolate implementation cost.
    if (rows != 128 || heads != 16 || budget != 1024) return;
    using namespace ssa_probe;
    const int blocks=length/Block;
    if (position%Tile || length%Block) return;
    const int entries=kv_heads*Tables*Buckets;
    Device<float> means(size_t(kv_heads)*blocks*HD),book(size_t(entries)*HD);
    Device<int32_t> codes(size_t(kv_heads)*Tables*blocks),posts(size_t(entries)*blocks),
        sizes(entries),selection(size_t(tiles)*groups*Stride),selection_count(tiles*groups);
    std::vector<float> centers(size_t(entries)*HD);
    for(int i=0;i<entries;++i){
        float ss=0;
        for(int d=0;d<HD;++d){auto &x=centers[i*HD+d];x=norm(rng);ss+=x*x;}
        for(int d=0;d<HD;++d)centers[i*HD+d]/=std::sqrt(ss);
    }
    book.upload(centers);
    auto append=[&](int start,int count){
        summarize<<<dim3(count,kv_heads),HD>>>(dk.p,dt.p,page,means.p,blocks,start,count,kv_heads);
        check(hipGetLastError());
        assign<<<dim3(count,kv_heads,Tables),Threads>>>(means.p,book.p,codes.p,blocks,start,count);
        check(hipGetLastError());
        append_postings<<<dim3(1,kv_heads,Tables),Buckets>>>(codes.p,posts.p,sizes.p,blocks,start,count);
        check(hipGetLastError());
    };
    auto build=[&](){check(hipMemsetAsync(sizes.p,0,entries*sizeof(int32_t),nullptr));append(0,blocks);};
    float build_ms=timing(build,3);
    // Measure a real append to an existing prefix by restoring the old counts.
    check(hipMemset(sizes.p,0,entries*sizeof(int32_t)));append(0,blocks-rows/Block);check(hipDeviceSynchronize());
    std::vector<int32_t> prefix_sizes(entries);sizes.download(prefix_sizes);
    hipEvent_t e0,e1;check(hipEventCreate(&e0));check(hipEventCreate(&e1));
    float append_ms=0;
    for(int i=0;i<5;++i){
        sizes.upload(prefix_sizes);
        check(hipEventRecord(e0));append(blocks-rows/Block,rows/Block);
        check(hipEventRecord(e1));check(hipEventSynchronize(e1));
        float m;check(hipEventElapsedTime(&m,e0,e1));append_ms+=m/5;
    }
    check(hipEventDestroy(e0));check(hipEventDestroy(e1));
    auto route=[&](){
        select<<<dim3(groups,tiles),Threads>>>(dq.p,means.p,book.p,posts.p,sizes.p,
            blocks,heads,kv_heads,rows,position,selection.p,selection_count.p);
        check(hipGetLastError());
    };
    auto integrated=[&](){
        route();check(yuuka::launch_attention_prefill_sparse_wmma_f32(
            sparse.p,dq.p,dk.p,dv.p,dt.p,page,kv_heads,heads,rows,position,
            1.f/std::sqrt(float(hd)),selection.p,Stride,selection_count.p,nullptr));
    };
    integrated();check(hipDeviceSynchronize());
    std::vector<int32_t> sel(size_t(tiles)*groups*Stride),ns(tiles*groups);
    selection.download(sel);selection_count.download(ns);
    for(int r=0;r<tiles;++r)for(int g=0;g<groups;++g){
        int i=r*groups+g,prev=-1;
        if(ns[i]<=0||ns[i]>Stride||sel[i*Stride]!=0)std::exit(3);
        for(int j=0;j<ns[i];++j){
            int id=sel[i*Stride+j];
            if(id<=prev||id>(position+std::min(rows,(r+1)*Tile)-1)/Tile)std::exit(3);
            prev=id;
        }
        for(int p=(position+r*Tile)/Tile;p<=(position+std::min(rows,(r+1)*Tile)-1)/Tile;++p)
            if(!std::binary_search(sel.begin()+i*Stride,sel.begin()+i*Stride+ns[i],p))std::exit(3);
    }
    sparse.download(a);
    // Verify that the incrementally appended index and a fresh rebuild give
    // identical causal selection. The final appended blocks are not remote
    // for any row of this chunk, so hiding them must not affect its lists.
    auto same_selection=[&](){
        std::vector<int32_t> other(sel.size()),nc(ns.size());
        selection.download(other);selection_count.download(nc);
        if(nc!=ns)std::exit(3);
        for(size_t i=0;i<ns.size();++i)
            if(!std::equal(sel.data()+i*Stride,sel.data()+i*Stride+ns[i],other.data()+i*Stride))
                std::exit(3);
    };
    sizes.upload(prefix_sizes);route();check(hipDeviceSynchronize());same_selection();
    build();route();check(hipDeviceSynchronize());same_selection();
    // Replay the exact GPU-generated lists via the independently tested
    // selected-list path, which uses the physical paged KV layout.
    std::fill(list.begin(),list.end(),0);
    for(size_t i=0;i<ns.size();++i)std::copy_n(sel.data()+i*Stride,ns[i],list.data()+i*all);
    di.upload(list);dc.upload(ns);part();check(hipDeviceSynchronize());sparse.download(b);
    float replay=0;
    for(size_t i=0;i<a.size();++i){
        if(!std::isfinite(a[i])||!std::isfinite(b[i]))std::exit(3);
        replay=std::max(replay,std::abs(a[i]-b[i]));
    }
    if(replay>2e-5f)std::exit(3);
    float route_ms=timing(route,5),integrated_ms=timing(integrated,5);
    std::printf("gpu_index context=%d build_ms=%.4f append128_ms=%.4f route_ms=%.4f route_attention_ms=%.4f speedup_with_append=%.3f replay_diff=%g\n",
        length,build_ms,append_ms,route_ms,integrated_ms,dense_ms/(append_ms+integrated_ms),replay);
    std::fflush(stdout);
}
}

int main(int argc,char **argv) {
    if(argc==2){run(std::atoi(argv[1]),128,1024,16);return 0;}
    run(2048,128,1024,8);
    run(2048,127,1024,16);
    for(int n:{2048,8192,32768,131072})run(n,128,1024,16);
}
