// Experimental GPU-only bounded IVF candidate selection. Fixed geometry
// matches the 32-token-block, 16-row WMMA path; no production dispatch.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <limits.h>

namespace ssa_probe {
constexpr int HD=256, Block=32, Tile=16, Tables=2, Buckets=64;
constexpr int Probes=8, Pool=16, Uniform=32, Exact=32, Local=4;
constexpr int Threads=256, Waves=8, Padded=512;
constexpr int Stride=Exact*2;
static_assert(Tables*Probes*Pool+Uniform<=Padded);

__global__ void summarize(const __half *k,const int32_t *page,int page_size,
                          float *mean,int capacity,int start,int count,int kv_heads) {
    const int b=start+blockIdx.x,kv=blockIdx.y,d=threadIdx.x;
    if (int(blockIdx.x)>=count) return;
    float sum=0;
    for(int i=0;i<Block;++i){
        int pos=b*Block+i,physical=page[pos/page_size]*page_size+pos%page_size;
        sum+=__half2float(k[(int64_t(physical)*kv_heads+kv)*HD+d]);
    }
    mean[(int64_t(kv)*capacity+b)*HD+d]=sum/Block;
}

// Assign each block to frozen centroid directions (unit vectors).
__global__ void assign(const float *mean,const float *unit,int32_t *codes,
                       int capacity,int start,int count) {
    const int b=start+blockIdx.x,kv=blockIdx.y,t=blockIdx.z;
    if(int(blockIdx.x)>=count)return;
    const int lane=threadIdx.x%32,wave=threadIdx.x/32;
    __shared__ float scores[Buckets];
    const float *x=mean+(int64_t(kv)*capacity+b)*HD;
    for(int c=wave;c<Buckets;c+=Waves){
        const float *w=unit+((int64_t(kv)*Tables+t)*Buckets+c)*HD;
        float dot=0;
        for(int d=lane;d<HD;d+=32)dot+=x[d]*w[d];
        dot=warp_reduce_sum(dot);
        if(lane==0)scores[c]=dot;
    }
    __syncthreads();
    if(threadIdx.x==0){
        int best=0;
        for(int c=1;c<Buckets;++c)if(scores[c]>scores[best])best=c;
        codes[(int64_t(kv)*Tables+t)*capacity+b]=best;
    }
}

// Append only new completed blocks. Each bucket has one writer; chronological
// order is preserved without sorting/atomics. Memory is O(Tables*Buckets*n)
// with fixed Tables and Buckets. This deliberately trades space for simplicity.
__global__ void append_postings(const int32_t *codes,int32_t *post,int32_t *sizes,
                                int capacity,int start,int count) {
    const int bucket=blockIdx.x*blockDim.x+threadIdx.x;
    if(bucket>=Buckets)return;
    const int kv=blockIdx.y,t=blockIdx.z;
    int64_t ix=(int64_t(kv)*Tables+t)*Buckets+bucket;
    int n=sizes[ix];
    for(int b=max(1,start);b<start+count;++b)
        if(codes[(int64_t(kv)*Tables+t)*capacity+b]==bucket)
            post[ix*capacity+n++]=b;
    sizes[ix]=n;
}

__device__ int before(const int32_t *post,int size,int first){
    int lo=0,hi=size;
    while(lo<hi){int mid=lo+(hi-lo)/2;if(post[mid]<first)lo=mid+1;else hi=mid;}
    return lo;
}

// For a shared group, score a center by max dot across its four first-row
// query heads. Do not include future query rows in the selection.
__device__ float group_score(const float *q,const float *k,int lane){
    float best=-INFINITY;
    #pragma unroll
    for(int h=0;h<4;++h){
        float score=0;
        #pragma unroll
        for(int d=lane;d<HD;d+=32)score+=q[h*2*HD+d]*k[d];
        score=warp_reduce_sum(score);
        best=fmaxf(best,score);
    }
    return best;
}

// A head-normalized mixture ranks blocks by their mean probability across
// the four heads. Only the bounded candidate pool participates in softmax.
__device__ float warp_max(float x) {
    for(int offset=16;offset>0;offset/=2)x=fmaxf(x,__shfl_xor(x,offset,32));
    return x;
}
__device__ void head_scores(const float *q,const float *k,int lane,float *dst,int stride) {
    #pragma unroll
    for(int h=0;h<4;++h){
        float sum=0;
        #pragma unroll
        for(int d=lane;d<HD;d+=32)sum+=q[h*2*HD+d]*k[d];
        sum=warp_reduce_sum(sum);
        if(lane==0)dst[h*stride]=sum/16.f;
    }
}

// Each wave normalizes one head. Empty distributions are represented by
// zero inverse sums and contribute nothing. Invalid candidates stay masked.
__device__ void mixture_stats(const float *values,int width,int stride,
    int lane,int wave,float *maxima,float *inverse) {
    if(wave<4){
        float peak=-INFINITY;
        for(int i=lane;i<width;i+=32)peak=fmaxf(peak,values[wave*stride+i]);
        peak=warp_max(peak);
        float sum=0;
        if(isfinite(peak))
            for(int i=lane;i<width;i+=32)sum+=expf(values[wave*stride+i]-peak);
        sum=warp_reduce_sum(sum);
        if(lane==0){maxima[wave]=peak;inverse[wave]=sum>0?1.f/sum:0.f;}
    }
}
__device__ float mixture(const float *values,int stride,const float *maxima,const float *inverse) {
    float sum=0;
    #pragma unroll
    for(int h=0;h<4;++h)
        if(inverse[h]>0)sum+=expf(values[h*stride]-maxima[h])*inverse[h];
    return sum*.25f;
}

template<int ProbeCount=Probes,int PoolCount=Pool,int GridCount=Uniform,int SortCount=Padded,bool Balanced=false>
__global__ void select(const float *q,const float *mean,const float *raw,
                       const int32_t *post,const int32_t *sizes,int capacity,
                       int heads,int kv_heads,int rows,int position,
                       int32_t *out,int32_t *counts,int exact=Exact) {
    static_assert(Tables*ProbeCount*PoolCount+GridCount<=SortCount);
    const int group=blockIdx.x,r=blockIdx.y,tid=threadIdx.x,lane=tid%32,wave=tid/32;
    const int kv=group/(heads/(kv_heads*4));
    const int qpos=position+r*Tile,last=position+min(rows,(r+1)*Tile)-1;
    const int current=qpos/Block,first=max(0,current-Local+1);
    const int64_t dest=int64_t(r)*gridDim.x+group;
    const float *query=q+(int64_t(r*Tile)*heads+group*4)*2*HD;
    __shared__ int ids[SortCount];
    __shared__ float score[SortCount];
    __shared__ float bucket_score[Tables*Buckets];
    __shared__ int bucket_count[Tables*Buckets];
    __shared__ int chosen[Tables*ProbeCount];
    // Reuse this workspace for bucket scoring and final candidate scoring.
    __shared__ float logits[Balanced?4*SortCount:1];
    __shared__ float peaks[Balanced?4:1],inverse[Balanced?4:1];
    for(int i=tid;i<SortCount;i+=Threads)ids[i]=INT_MAX;
    for(int i=wave;i<Tables*Buckets;i+=Waves){
        int64_t ix=int64_t(kv)*Tables*Buckets+i;
        int n=before(post+ix*capacity,sizes[ix],first);
        const float *center=raw+ix*HD;
        if constexpr (Balanced) {
            if(n)head_scores(query,center,lane,logits+i,SortCount);
            else if(lane==0)for(int h=0;h<4;++h)logits[h*SortCount+i]=-INFINITY;
        } else {
            float s=group_score(query,center,lane);
            if(lane==0)bucket_score[i]=n?s:-INFINITY;
        }
        if(lane==0)bucket_count[i]=n;
    }
    __syncthreads();
    if constexpr (Balanced) {
        for(int t=0;t<Tables;++t){
            mixture_stats(logits+t*Buckets,Buckets,SortCount,lane,wave,peaks,inverse);
            __syncthreads();
            if(tid<Buckets){
                int i=t*Buckets+tid;
                bucket_score[i]=bucket_count[i]?mixture(logits+i,SortCount,peaks,inverse):-INFINITY;
            }
            __syncthreads();
        }
    }
    if(tid<Tables){
        int offset=tid*Buckets;
        for(int p=0;p<ProbeCount;++p){
            int best=0;
            for(int i=1;i<Buckets;++i)
                if(bucket_score[offset+i]>bucket_score[offset+best])best=i;
            int slot=offset+best;
            chosen[tid*ProbeCount+p]=bucket_score[slot]==-INFINITY?-1:slot;
            bucket_score[slot]=-INFINITY;
        }
    }
    __syncthreads();
    for(int i=tid;i<Tables*ProbeCount*PoolCount;i+=Threads){
        int slot=chosen[i/PoolCount],j=i%PoolCount;
        if(slot<0)continue;
        int n=bucket_count[slot],take=min(n,PoolCount);
        if(j>=take)continue;
        int loc=take==1?0:int(int64_t(j)*(n-1)/(take-1));
        int64_t ix=int64_t(kv)*Tables*Buckets+slot;
        ids[i]=post[ix*capacity+loc];
    }
    for(int j=tid;j<GridCount;j+=Threads){
        int n=max(0,first-1),take=min(n,GridCount);
        if(j<take)ids[Tables*ProbeCount*PoolCount+j]=take==1?1:1+int(int64_t(j)*(n-1)/(take-1));
    }
    __syncthreads();
    // Sorting the bounded pool makes deduplication independent of history.
    for(int k=2;k<=SortCount;k*=2)for(int j=k/2;j>0;j/=2){
        for(int i=tid;i<SortCount;i+=Threads){
            int other=i^j;if(other<=i)continue;
            int a=ids[i],b=ids[other];bool up=(i&k)==0;
            if((up&&a>b)||(!up&&a<b)){ids[i]=b;ids[other]=a;}
        }
        __syncthreads();
    }
    for(int i=wave;i<SortCount;i+=Waves){
        int id=ids[i];
        bool valid=id!=INT_MAX&&(i==0||id!=ids[i-1]);
        if constexpr (Balanced) {
            if(valid)head_scores(query,mean+(int64_t(kv)*capacity+id)*HD,lane,logits+i,SortCount);
            else if(lane==0)for(int h=0;h<4;++h)logits[h*SortCount+i]=-INFINITY;
        } else {
            float s=valid?group_score(query,mean+(int64_t(kv)*capacity+id)*HD,lane):-INFINITY;
            if(lane==0)score[i]=s;
        }
    }
    __syncthreads();
    if constexpr (Balanced) {
        mixture_stats(logits,SortCount,SortCount,lane,wave,peaks,inverse);
        __syncthreads();
        for(int i=tid;i<SortCount;i+=Threads)
            score[i]=(ids[i]!=INT_MAX&&(i==0||ids[i]!=ids[i-1]))?
                mixture(logits+i,SortCount,peaks,inverse):-INFINITY;
        __syncthreads();
    }
    // Descending score with deterministic ID tie break.
    for(int k=2;k<=SortCount;k*=2)for(int j=k/2;j>0;j/=2){
        for(int i=tid;i<SortCount;i+=Threads){
            int other=i^j;if(other<=i)continue;
            float a=score[i],b=score[other];int ai=ids[i],bi=ids[other];
            bool better=a>b||(a==b&&ai<bi),up=(i&k)==0;
            if((up&&!better)||(!up&&better)){score[i]=b;score[other]=a;ids[i]=bi;ids[other]=ai;}
        }
        __syncthreads();
    }
    if(tid==0){
        int32_t *dst=out+dest*exact*2;
        int used=0;
        auto emit=[&](int block){
            int key=block*2;dst[used++]=key;
            if(key+1<=last/Tile)dst[used++]=key+1;
        };
        // Sink first. Remote blocks are sorted before local ones; first tile
        // is always visible, preventing an all-masked softmax initialization.
        if(first>0)emit(0);
        int max_remote=exact-(last/Block-first+1)-(first>0);
        int remote=0;
        while(remote<max_remote&&score[remote]!=-INFINITY)++remote;
        for(int i=1;i<remote;++i){
            int value=ids[i],j=i;
            while(j>0&&ids[j-1]>value){ids[j]=ids[j-1];--j;}
            ids[j]=value;
        }
        for(int i=0;i<remote;++i)emit(ids[i]);
        for(int b=first;b<=last/Block;++b)emit(b);
        counts[dest]=used;
    }
}
} // namespace ssa_probe
