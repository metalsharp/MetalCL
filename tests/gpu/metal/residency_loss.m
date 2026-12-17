// residency_loss SECONDS MODE: loses writes to a buffer whose residency set changes while the
// GPU runs out of memory. It needs another program beside it that makes that happen, whose
// command buffers fail with "Insufficient Memory".
//   0  one set on the queue, changed for every round (loses)
//   1  the same set, given to each command buffer (loses)
//   2  a new set for every round (loses nothing)
// clang -fobjc-arc -O1 residency_loss.m -framework Metal -framework Foundation
#import <Metal/Metal.h>
#include <time.h>
#include <unistd.h>

int main(int argc, char **argv) {
  int seconds = argc > 1 ? atoi(argv[1]) : 60, mode = argc > 2 ? atoi(argv[2]) : 0;
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  NSError *err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:
      @"#include <metal_stdlib>\nusing namespace metal;\n"
       "struct Args { device atomic_uint *kept; device uint *fresh; };\n"
       "kernel void inc(constant Args &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
       "  atomic_fetch_add_explicit(a.kept + i, 1u, memory_order_relaxed); a.fresh[i] = 1;\n}"
                                         options:nil error:&err];
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"inc"] error:&err];
  id<MTLCommandQueue> queue = [dev newCommandQueue];
  id<MTLResidencySet> (^makeSet)(void) = ^{
    return [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
  };
  const MTLResourceOptions opt = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
  id<MTLBuffer> kept = [dev newBufferWithLength:65536 options:opt];
  volatile unsigned *count = kept.contents;
  id<MTLResidencySet> set = makeSet();
  [set addAllocation:kept], [set commit];
  if (mode == 0) [queue addResidencySet:set];
  unsigned rounds = 0, lost = 0, want = 0, errors = 0;
  for (time_t start = time(0); time(0) - start < seconds; rounds++) @autoreleasepool {
    id<MTLBuffer> fresh = [dev newBufferWithLength:65536 options:opt];
    if (mode == 2) set = makeSet(), [set addAllocation:kept];
    [set addAllocation:fresh], [set commit];
    struct { uint64_t kept, fresh; } args = {kept.gpuAddress, fresh.gpuAddress};
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (mode) [cb useResidencySet:set];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBytes:&args length:sizeof args atIndex:0];
    [enc dispatchThreads:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit], [cb waitUntilCompleted];
    errors += cb.error != nil;
    if (count[7] != ++want) lost++, want = count[7];
    if (mode != 2) [set removeAllocation:fresh], [set commit];
    usleep(3000);
  }
  printf("mode %d: %u of %u writes lost, %u errors\n", mode, lost, rounds, errors);
  return lost > 0;
}
