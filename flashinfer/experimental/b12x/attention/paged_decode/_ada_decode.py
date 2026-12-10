"""SM89 paged decode with contiguous key ranges per split and request-private draft pages."""
import torch
import triton
import triton.language as tl
from triton.runtime.jit import MockTensor

# Under the native graph contract cache capacities and strides can vary between binds.
_strides = ["qs0","qs1","ks0","ks1","ks2","vs0","vs1","vs2",
            "tks0","tks1","tks2","tvs0","tvs1","tvs2","ps","os0","os1",
            "sink_s","bias_s0","bias_s1","extent","scale_s","batch","scale"]

@triton.jit
def _probability(delta):
    return tl.inline_asm_elementwise(
        'ex2.approx.ftz.f32 $0, $1;', '=f,f', [delta * 1.4426950408889634],
        dtype=tl.float32, is_pure=True, pack=1)

@triton.jit(do_not_specialize=_strides)
def _forward(Q,K,V,Pages,Lens,Cu,Out,Sink,KS,VS,Bias,TK,TV,Part,Lse,
             qs0,qs1,ks0,ks1,ks2,vs0,vs1,vs2,tks0,tks1,tks2,tvs0,tvs1,tvs2,
             ps,os0,os1,sink_s,bias_s0,bias_s1,extent,scale_s,batch,scale,
             H:tl.constexpr,G:tl.constexpr,D:tl.constexpr,DV:tl.constexpr,PAGE:tl.constexpr,
             TAIL:tl.constexpr,WIN:tl.constexpr,CAUSAL:tl.constexpr,HAS_BIAS:tl.constexpr,
             HAS_SINK:tl.constexpr,FP8:tl.constexpr,SCL:tl.constexpr,NS:tl.constexpr,
             BATCH_TILE:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0).to(tl.int64)
    head=tl.program_id(1)
    split=tl.program_id(2)
    kvhead=head//G
    reqs=tl.arange(0,BATCH_TILE)
    req=tl.sum((row>=tl.load(Cu+reqs+1,reqs<batch,2147483647)).to(tl.int32),0)
    live=req<batch
    beg=tl.load(Cu+req,live,0)
    end=tl.load(Cu+req+1,live,0)
    length=tl.load(Lens+req,live,0)
    context=length-(end-beg)
    pos=context+row.to(tl.int32)-beg
    lo=tl.maximum(0,pos-WIN) if WIN>=0 else 0
    hi=tl.minimum(length,pos+1) if CAUSAL else length
    hi=tl.where(live,hi,0)
    nt=tl.cdiv(tl.maximum(hi-lo,0),B)
    per=tl.cdiv(nt,NS)
    start=lo+split*per*B
    stop=tl.minimum(hi,start+per*B)
    d=tl.arange(0,D)
    dv=tl.arange(0,DV)
    q=tl.load(Q+row*qs0+head*qs1+d).to(tl.float32)
    kscale=1.
    vscale=1.
    if FP8:
        idx=0
        if SCL==1:
            idx=req
        elif SCL==2:
            idx=req*scale_s+kvhead
        kscale=tl.load(KS+idx,live,1.)
        vscale=tl.load(VS+idx,live,1.)
    sink=-float("inf")
    if HAS_SINK:
        sink=tl.load(Sink+row*sink_s+head,live,-float("inf"))
    maximum=tl.where((split==0)&live&(sink<float("inf")),sink,-float("inf"))
    mass=tl.where(maximum>-float("inf"),1.,0.)
    total=tl.full((DV,),0,tl.float32)
    for base in range(start,stop,B):
        key=base+tl.arange(0,B)
        valid=key<stop
        lp=key//PAGE
        slot=key%PAGE
        private=tl.full((B,),False,tl.int1)
        if TAIL:
            private=lp>=context//PAGE
        page=tl.load(Pages+req.to(tl.int64)*ps+lp,valid&~private,0).to(tl.int64)
        ka=page*ks0+slot*ks1+kvhead*ks2
        va=page*vs0+slot*vs1+kvhead*vs2
        k=tl.load(K+ka[:,None]+d[None,:],(valid&~private)[:,None],0.).to(tl.float32)
        v=tl.load(V+va[:,None]+dv[None,:],(valid&~private)[:,None],0.).to(tl.float32)
        if TAIL:
            tp=(req*TAIL+lp-context//PAGE).to(tl.int64)
            ka=tp*tks0+slot*tks1+kvhead*tks2
            va=tp*tvs0+slot*tvs1+kvhead*tvs2
            k=tl.where(private[:,None],tl.load(TK+ka[:,None]+d[None,:],(valid&private)[:,None],0.).to(tl.float32),k)
            v=tl.where(private[:,None],tl.load(TV+va[:,None]+dv[None,:],(valid&private)[:,None],0.).to(tl.float32),v)
        score=tl.sum(k*q[None,:],1)*(scale*kscale)
        if HAS_BIAS:
            distance=pos-key
            score+=tl.load(Bias+row*bias_s0+head*bias_s1+distance,valid&(distance>=0)&(distance<extent),0).to(tl.float32)
        score=tl.where(valid,score,-float("inf"))
        new=tl.maximum(maximum,tl.max(score,0))
        safe=tl.where(new==-float("inf"),0.,new)
        prev=_probability(maximum-safe)
        w=_probability(score-safe)
        total=total*prev+tl.sum(w.to(tl.bfloat16).to(tl.float32)[:,None]*v,0)
        mass=mass*prev+tl.sum(w,0)
        maximum=new
    keep=live&(mass>0.)&(sink!=float("inf"))
    y=tl.where(keep,total*(vscale/tl.where(mass>0.,mass,1.)),0.)
    if NS>1:
        offset=(row*H+head)*NS+split
        tl.store(Part+offset*DV+dv,y)
        tl.store(Lse+offset,tl.where(keep,maximum+tl.log(mass),-float("inf")))
    else:
        tl.store(Out+row*os0+head*os1+dv,y)


@triton.jit(do_not_specialize=["os0","os1"])
def _merge(Part,Lse,Out,os0,os1,H:tl.constexpr,DV:tl.constexpr,NS:tl.constexpr,S:tl.constexpr):
    row=tl.program_id(0).to(tl.int64)
    head=tl.program_id(1)
    split=tl.arange(0,S)
    d=tl.arange(0,DV)
    off=(row*H+head)*NS+split
    lse=tl.load(Lse+off,split<NS,-float("inf"))
    m=tl.max(lse,0)
    w=_probability(lse-tl.where(m==-float("inf"),0.,m))
    s=tl.sum(w,0)
    value=tl.load(Part+off[:,None]*DV+d[None,:],(split<NS)[:,None],0.)
    tl.store(Out+row*os0+head*os1+d,tl.sum(w[:,None]*value,0)/tl.where(s>0,s,1.))


def constants(q,c):
    return (q.num_q_heads,q.group_size,q.head_dim_qk,q.head_dim_vo,q.page_size,
            q.tail_pages_per_request,q.window_left,q.causal,q.has_relative_bias,q.has_sinks,
            q.kv_dtype=="float8_e4m3fn",{"tensor":0,"request":1,"head":2}[q.descale_layout],
            c.max_splits if c.split_kv else 1,triton.next_power_of_2(q.max_batch),32)


def compile_programs(q,c):
    kv=getattr(torch,q.kv_dtype)
    bf=torch.bfloat16
    f=torch.float32
    i=torch.int32
    types=(bf,kv,kv,i,i,i,bf,f,f,f,bf,kv,kv,f,f)
    mock=lambda dtype: MockTensor(dtype,(1,))
    args=[*(mock(dtype) for dtype in types), *([17]*23), 0.25, *constants(q,c)]
    programs={"ada":_forward.warmup(*args,grid=(1,1,1),enable_fp_fusion=False)}
    if c.split_kv:
        programs["ada_merge"]=_merge.warmup(mock(f),mock(f),mock(bf),17,17,q.num_q_heads,q.head_dim_vo,
                                            c.max_splits,triton.next_power_of_2(c.max_splits),grid=(1,1,1))
    return programs


def run(state,b):
    q,c=state.query,state.config
    k,v,tk,tv=(x.view(getattr(torch,q.kv_dtype)) for x in (b.k_cache,b.v_cache,b.tail_k_cache,b.tail_v_cache))
    sink=b.sinks
    bias=b.relative_bias
    ns=c.max_splits if c.split_kv else 1
    rows,heads=b.q.shape[:2]
    if not rows:
        return b.output
    tensors=(b.q,k,v,b.page_table,b.cache_seqlens,b.cu_seqlens_q,b.output,sink,b.k_descale,b.v_descale,bias,tk,tv,b.o_part,b.lse_part)
    strides=(*b.q.stride()[:2],*k.stride()[:3],*v.stride()[:3],*tk.stride()[:3],*tv.stride()[:3],
             b.page_table.stride(0),*b.output.stride()[:2],sink.stride(0) if sink.ndim==2 else 0,
             *bias.stride()[:2],bias.shape[-1],b.k_descale.stride(0),len(b.cache_seqlens),b.softmax_scale)
    state.programs["ada"][(rows,heads,ns)](*tensors,*strides,*constants(q,c))
    if c.split_kv:
        state.programs["ada_merge"][(rows,heads,1)](b.o_part,b.lse_part,b.output,*b.output.stride()[:2],
                                                   heads,q.head_dim_vo,ns,triton.next_power_of_2(ns))
    return b.output
