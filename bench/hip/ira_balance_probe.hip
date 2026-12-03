// Independent CPU/GPU selection parity for the head-balanced IVF selector.
#include "../../kernels/hip/common.cuh"
#include "../../kernels/hip/attention/ira_index.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
void check(hipError_t status) {
    if(status!=hipSuccess){std::fprintf(stderr,"%s\n",hipGetErrorString(status));std::exit(1);}
}
template<typename T> struct Device {
    T *p=nullptr;
    explicit Device(size_t n){check(hipMalloc(&p,n*sizeof(T)));}
    ~Device(){(void)hipFree(p);}
    void upload(const std::vector<T>& x){check(hipMemcpy(p,x.data(),x.size()*sizeof(T),hipMemcpyHostToDevice));}
    void download(std::vector<T>& x){check(hipMemcpy(x.data(),p,x.size()*sizeof(T),hipMemcpyDeviceToHost));}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
};

// A direct reference (double-precision dot and probability, ordinary sort).
std::vector<double> probabilities(const float *q,const float *keys,const std::vector<int>& ids) {
    std::vector<double> aggregate(ids.size());
    for(int h=0;h<4;++h){
        std::vector<double> logits(ids.size());
        for(size_t i=0;i<ids.size();++i)
            for(int d=0;d<256;++d)logits[i]+=double(q[h*512+d])*keys[size_t(ids[i])*256+d]/16;
        if(logits.empty())continue;
        const double peak=*std::max_element(logits.begin(),logits.end());
        double total=0;
        for(double &x:logits){x=std::exp(x-peak);total+=x;}
        for(size_t i=0;i<ids.size();++i)aggregate[i]+=logits[i]/total/4;
    }
    return aggregate;
}
std::vector<int> rank(const float *q,const float *keys,const std::vector<int>& ids,int limit) {
    auto p=probabilities(q,keys,ids);
    std::vector<int> order(ids.size());
    for(size_t i=0;i<ids.size();++i)order[i]=i;
    std::sort(order.begin(),order.end(),[&](int a,int b){return p[a]==p[b]?ids[a]<ids[b]:p[a]>p[b];});
    std::vector<int> result;
    for(int i=0;i<std::min(limit,int(order.size()));++i)result.push_back(ids[order[i]]);
    return result;
}
void sample_uniform(std::vector<int>& out,const std::vector<int>& in,int limit) {
    const int n=in.size(),take=std::min(n,limit);
    for(int i=0;i<take;++i)out.push_back(in[take==1?0:int64_t(i)*(n-1)/(take-1)]);
}
}

int main(){
    using namespace ira_probe;
    constexpr int capacity=1025,heads=16,kv_heads=2,entries=kv_heads*Tables*Buckets;
    std::mt19937 rng(123);
    std::normal_distribution<float> normal(0,0.7f);
    std::vector<float> q(heads*HD*2),means(kv_heads*capacity*HD),raw(entries*HD);
    for(float &x:q)x=normal(rng);
    for(float &x:means)x=normal(rng);
    for(float &x:raw)x=normal(rng);
    std::vector<int32_t> posts(entries*capacity),sizes(entries,0);
    // Chronological, nonempty and empty buckets, with future postings.
    for(int kv=0;kv<kv_heads;++kv)for(int t=0;t<Tables;++t)
        for(int id=1;id<capacity;++id){
            int ix=(kv*Tables+t)*Buckets+int(rng()%(Buckets-5));
            posts[ix*capacity+sizes[ix]++]=id;
        }
    Device<float> dq(q.size()),dm(means.size()),dr(raw.size());
    Device<int32_t> dp(posts.size()),ds(sizes.size()),di(4*256),dc(4);
    dq.upload(q);dm.upload(means);dr.upload(raw);dp.upload(posts);ds.upload(sizes);
    for(int position:{0,127,8197,32768})for(int budget:{1024,2048,4096}){
        int exact=budget/Block,stride=exact*2;
        select<16,32,128,2048,true><<<dim3(4,1),Threads>>>(dq.p,dm.p,dr.p,dp.p,ds.p,
            capacity,heads,kv_heads,1,position,di.p,dc.p,exact);
        check(hipGetLastError());check(hipDeviceSynchronize());
        std::vector<int32_t> actual(4*stride),counts(4);
        di.download(actual);dc.download(counts);
        const int current=position/Block,first=std::max(0,current-Local+1);
        for(int g=0;g<4;++g){
            const int kv=g/2;
            const float *query=q.data()+g*4*HD*2;
            std::vector<int> candidates,uniform;
            for(int id=1;id<first;++id)uniform.push_back(id);
            sample_uniform(candidates,uniform,128);
            for(int t=0;t<Tables;++t){
                std::vector<std::vector<int>> eligible(Buckets);
                std::vector<int> nonempty;
                for(int b=0;b<Buckets;++b){
                    int ix=(kv*Tables+t)*Buckets+b;
                    for(int i=0;i<sizes[ix]&&posts[ix*capacity+i]<first;++i)
                        eligible[b].push_back(posts[ix*capacity+i]);
                    if(!eligible[b].empty())nonempty.push_back(b);
                }
                auto buckets=rank(query,raw.data()+(kv*Tables+t)*Buckets*HD,nonempty,16);
                for(int b:buckets)sample_uniform(candidates,eligible[b],32);
            }
            std::sort(candidates.begin(),candidates.end());
            candidates.erase(std::unique(candidates.begin(),candidates.end()),candidates.end());
            auto selected=rank(query,means.data()+kv*capacity*HD,candidates,exact-(current-first+1)-(first>0));
            if(first>0)selected.push_back(0);
            for(int id=first;id<=current;++id)selected.push_back(id);
            std::sort(selected.begin(),selected.end());
            std::vector<int> expected;
            for(int id:selected){expected.push_back(2*id);if(2*id+1<=position/Tile)expected.push_back(2*id+1);}
            if(int(expected.size())!=counts[g]||!std::equal(expected.begin(),expected.end(),actual.begin()+g*stride)){
                std::fprintf(stderr,"selection mismatch pos=%d budget=%d group=%d expected=%zu got=%d\n",position,budget,g,expected.size(),counts[g]);
                return 2;
            }
        }
        std::printf("balanced selection matches CPU position=%d budget=%d\n",position,budget);
    }
    return 0;
}
