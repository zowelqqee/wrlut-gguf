// WR-LUT MoE test + bench with RANDOM codes: plain mul_mat_id and gate+up+GLU, CUDA vs CPU backend.
// usage: test_wrlut_moe_fused [bench|check|all] [B,B,...] [M,M]
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
struct W { std::vector<uint32_t> codes; std::vector<uint16_t> cb; std::vector<float> al; };
static std::mt19937 rng(7);
static W mk(int n,int m,int E,int M){ W w; int P=n/4*M; w.codes.resize((size_t)E*P/8*m); for(auto&v:w.codes)v=rng();
  std::normal_distribution<float> d(0,.5f); w.cb.resize((size_t)P*64); for(auto&v:w.cb)v=ggml_fp32_to_fp16(d(rng));
  std::uniform_real_distribution<float> a(.02f,.12f); w.al.resize((size_t)E*m); for(auto&v:w.al)v=a(rng); return w; }
struct Res { std::vector<float> y; double us; };
// kind 0: single matmul, 1: gate+up+swiglu
static Res run(ggml_backend_t be,int kind,const W*g,const W*u,int n,int m,int E,int M,int ne11,int k,int B,const std::vector<float>&x,const std::vector<int32_t>&ids,int iters){
  ggml_init_params ip={ggml_tensor_overhead()*32+ggml_graph_overhead(),nullptr,true}; auto*ctx=ggml_init(ip);
  ggml_type T=M==2?GGML_TYPE_WRLUT2:M==3?GGML_TYPE_WRLUT3:GGML_TYPE_WRLUT4; int P=n/4*M;
  auto*tx=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,n,ne11,B); auto*ti=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,k,B);
  ggml_wrlut_extra ex[2]; ggml_tensor*tw[2],*tc[2],*ta[2],*mm[2]; const W*ws[2]={u,g};
  for(int i=0;i<1+kind;i++){ tw[i]=ggml_new_tensor_3d(ctx,T,n,m,E); tc[i]=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,4,16,P); ta[i]=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,m,E);
    ex[i]={tc[i],ta[i],nullptr,M}; tw[i]->extra=&ex[i]; }
  for(int i=0;i<1+kind;i++) mm[i]=ggml_mul_mat_id(ctx,tw[i],tx,ti);
  auto*out=kind?ggml_swiglu_split(ctx,mm[1],mm[0]):mm[0];
  auto*gf=ggml_new_graph(ctx); ggml_build_forward_expand(gf,out);
  auto*buf=ggml_backend_alloc_ctx_tensors(ctx,be);
  for(int i=0;i<1+kind;i++){ ggml_backend_tensor_set(tw[i],ws[i]->codes.data(),0,ggml_nbytes(tw[i])); ggml_backend_tensor_set(tc[i],ws[i]->cb.data(),0,ggml_nbytes(tc[i])); ggml_backend_tensor_set(ta[i],ws[i]->al.data(),0,ggml_nbytes(ta[i])); }
  ggml_backend_tensor_set(tx,x.data(),0,ggml_nbytes(tx)); ggml_backend_tensor_set(ti,ids.data(),0,ggml_nbytes(ti));
  std::vector<double> t; std::vector<int32_t> ri(ids); for(int i=0;i<iters+(iters>1?8:0);i++){
    if(iters>1&&B<=8){ for(int t=0;t<B;t++)for(int q=0;q<k;q++){ int e; do{ e=rng()%E; }while(std::find(ri.begin()+t*k,ri.begin()+t*k+q,e)!=ri.begin()+t*k+q); ri[t*k+q]=e; } ggml_backend_tensor_set(ti,ri.data(),0,ggml_nbytes(ti)); ggml_backend_synchronize(be); }
    auto a=std::chrono::steady_clock::now(); ggml_backend_graph_compute(be,gf); ggml_backend_synchronize(be);
    if(i>=8||iters==1) t.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a).count()); }
  std::sort(t.begin(),t.end()); Res r; r.us=t[t.size()/2]; r.y.resize(ggml_nelements(out)); ggml_backend_tensor_get(out,r.y.data(),0,ggml_nbytes(out));
  ggml_backend_buffer_free(buf); ggml_free(ctx); return r; }
static std::vector<int> parse(const char*s){ std::vector<int> v; std::string t=s; size_t p=0; while(p<t.size()){ size_t q=t.find(',',p); if(q==std::string::npos)q=t.size(); v.push_back(atoi(t.substr(p,q-p).c_str())); p=q+1;} return v; }
int main(int c,char**v){ std::string mode=c>1?v[1]:"all"; auto Bs=parse(c>2?v[2]:"1,2,4,5,8,16,33,128,512"); auto Ms=parse(c>3?v[3]:"3,4");
  auto*cu=ggml_backend_cuda_init(0); auto*cp=ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(cp,16); int bad=0; const int E=256,k=8;
  for(int M:Ms){ W g=mk(2048,512,E,M),u=mk(2048,512,E,M),d=mk(512,2048,E,M);
   for(int B:Bs){ std::normal_distribution<float> nd(0,.5f); std::vector<float> x((size_t)2048*B),xd((size_t)512*k*B); for(auto&f:x)f=nd(rng); for(auto&f:xd)f=nd(rng);
    // skewed routing: half of the picks come from 32 hot experts
    std::vector<int32_t> ids(B*k); for(int t=0;t<B;t++)for(int s=0;s<k;s++){ int e; do{ e=(rng()&1)?rng()%32:rng()%E; }while(std::find(ids.begin()+t*k,ids.begin()+t*k+s,e)!=ids.begin()+t*k+s); ids[t*k+s]=e; }
    if(mode!="bench") for(int q=0;q<3;q++){ auto f=[&](ggml_backend_t b){ return q==0?run(b,0,nullptr,&u,2048,512,E,M,1,k,B,x,ids,1):q==1?run(b,0,nullptr,&d,512,2048,E,M,8,k,B,xd,ids,1):run(b,1,&g,&u,2048,512,E,M,1,k,B,x,ids,1); };
      if(B>128&&q<2) continue; auto a=f(cu).y,r=f(cp).y; double e2=0,r2=0; for(size_t i=0;i<a.size();i++){ e2+=pow((double)a[i]-r[i],2); r2+=pow((double)r[i],2);} double e=sqrt(e2/r2);
      double tol=(B<=4?1e-5:5e-4)*(q==2?2:1); bool ok=e<tol; bad+=!ok; printf("[%s] M=%d B=%3d %-8s rel_rmse=%.2e\n",ok?"PASS":"FAIL",M,B,q==0?"up":q==1?"down":"fused",e); fflush(stdout); }
    if(mode!="check"){ int it=B>64?15:B<=8?200:40; double a=run(cu,0,nullptr,&u,2048,512,E,M,1,k,B,x,ids,it).us,b=run(cu,0,nullptr,&d,512,2048,E,M,8,k,B,xd,ids,it).us,f=run(cu,1,&g,&u,2048,512,E,M,1,k,B,x,ids,it).us;
      printf("bench M=%d B=%3d up %8.1f down %8.1f gate+up+glu %8.1f layer %8.1f us\n",M,B,a,b,f,f+b); fflush(stdout);} } }
  printf(bad?"FAILED %d\n":"ALL OK %d\n",bad); return bad!=0; }
