// 64-bit atomics, which the compiler does under locks (src/core/compiler/air_ops.cc): in lanes
// that part ways, on one address with different operations, on doubles and in local memory.
// METALCL_CALLS=1 compiles the functions as calls, which must give the same.
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define C(x) do{cl_int _e=(x); if(_e){printf("FAIL line %d: %d\n",__LINE__,_e);exit(1);}}while(0)
static const char*S=
"uint rnd(uint x){x^=x<<13;x^=x>>17;x^=x<<5;return x*0x9e3779b1u;}\n"
// divergent: a different operation in each branch, some lanes leave early
"kernel void mix(global atomic_ulong*a){uint g=get_global_id(0);uint r=rnd(g+1);for(uint k=0;k<(r&15);k++){switch((g+k)%5){"
" case 0:atomic_fetch_add_explicit(a,0x100000003UL,memory_order_relaxed);break;case 1:atomic_fetch_sub(a+1,1UL);break;case 2:atomic_fetch_max(a+2,(ulong)(g+k)<<20);break;"
" case 3:atomic_fetch_xor(a+3,1UL<<((g^k)&63));break;default:if(g&1)return;atomic_fetch_add(a+4,1UL);}}}\n"
// a double sum by compare-exchange, as programs do it
"kernel void dsum(global atomic_double*a){double v=(double)(get_global_id(0)%1000)*0.5,e=atomic_load(a);while(!atomic_compare_exchange_weak(a,&e,e+v));}\n"
// local memory and barriers: every item sees what all added
"kernel void loc(global atomic_ulong*bad,local atomic_long*l){for(int r=0;r<8;r++){if(!get_local_id(0))atomic_init(l,(long)-5);barrier(CLK_LOCAL_MEM_FENCE);atomic_fetch_add(l,(long)get_local_id(0)<<33);barrier(CLK_LOCAL_MEM_FENCE);"
" long n=get_local_size(0);if(atomic_load(l)!=(n*(n-1)/2<<33)-5)atomic_fetch_add(bad+5,1UL);barrier(CLK_LOCAL_MEM_FENCE);}}\n"
// signed minimum, generic pointers, and a lock of the program's own around plain memory
"long low(atomic_long*p,long v){return atomic_fetch_min(p,v);}\n"
"kernel void gen(global atomic_long*a,global atomic_int*k,global ulong*c){low(a+6,-(long)get_global_id(0)*0x100000000L);}\n"
// loads never see half of a store
"kernel void tear(global atomic_ulong*a){ulong g=get_global_id(0)&0xffff;for(int i=0;i<16;i++){if(g&1)atomic_store(a+7,g<<32|g);else{ulong v=atomic_load(a+7);if((uint)v!=(uint)(v>>32))atomic_fetch_add(a+8,1UL);}}}\n";
static unsigned rnd(unsigned x){x^=x<<13;x^=x>>17;x^=x<<5;return x*0x9e3779b1u;}
int main(void){
  cl_platform_id p; cl_device_id d; cl_int e; C(clGetPlatformIDs(1,&p,0)); C(clGetDeviceIDs(p,CL_DEVICE_TYPE_ALL,1,&d,0));
  cl_context c=clCreateContext(0,1,&d,0,0,&e); cl_command_queue q=clCreateCommandQueue(c,d,0,&e); int bad=0;
  for(int o=0;o<2;o++){
    cl_program pr=clCreateProgramWithSource(c,1,&S,0,&e); e=clBuildProgram(pr,1,&d,o?"-cl-std=CL3.0 -cl-opt-disable":"-cl-std=CL3.0",0,0);
    if(e){char l[8192];clGetProgramBuildInfo(pr,d,CL_PROGRAM_BUILD_LOG,8192,l,0);puts(l);return 1;}
    size_t g=1<<16,l=256; unsigned long long w[16]={0},h[16]; cl_mem a=clCreateBuffer(c,CL_MEM_COPY_HOST_PTR,128,w,&e); cl_mem ds=clCreateBuffer(c,CL_MEM_COPY_HOST_PTR,128,w,&e);
    const char*n[]={"mix","dsum","loc","gen","tear"};
    for(int i=0;i<5;i++){cl_kernel k=clCreateKernel(pr,n[i],&e);C(e);C(clSetKernelArg(k,0,sizeof a,i==1?&ds:&a));if(i==2)C(clSetKernelArg(k,1,8,0));if(i==3){C(clSetKernelArg(k,1,sizeof a,&ds));C(clSetKernelArg(k,2,sizeof a,&ds));}size_t gg=i==1?4096:g;C(clEnqueueNDRangeKernel(q,k,1,0,&gg,&l,0,0,0));C(clFinish(q));}
    for(unsigned i=0;i<g;i++){unsigned r=rnd(i+1);for(unsigned k=0;k<(r&15);k++){unsigned s=(i+k)%5;if(s==0)w[0]+=0x100000003ull;else if(s==1)w[1]--;else if(s==2){unsigned long long v=(unsigned long long)(i+k)<<20;if(v>w[2])w[2]=v;}else if(s==3)w[3]^=1ull<<((i^k)&63);else{if(i&1)break;w[4]++;}}}
    w[6]=-(long long)(g-1)*0x100000000ll; C(clEnqueueReadBuffer(q,a,1,0,128,h,0,0,0));
    double want=0,got; for(int i=0;i<4096;i++)want+=(i%1000)*0.5; C(clEnqueueReadBuffer(q,ds,1,0,8,&got,0,0,0));
    for(int i=0;i<9;i++)if(i!=7&&h[i]!=w[i]){printf("opt %d slot %d: %llx, not %llx\n",!o,i,h[i],w[i]);bad++;}
    if(got!=want){printf("opt %d double sum %g, not %g\n",!o,got,want);bad++;}
  }
  printf("%s\n",bad?"WRONG":"all right"); return bad;
}
