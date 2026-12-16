// Metal can read a private array right after a loop before the loop's last write to it has
// finished, if another process is using the GPU. See docs/decisions/0005-metal-workarounds.md.
//
//   xcrun metal -x ir -std=metal3.2 -mmacosx-version-min=15.0 private_read_race.ll -o race.metallib
//   clang -fobjc-arc -framework Metal -framework Foundation private_read_race.m -o race
//   (run something that keeps the GPU busy) & ./race race.metallib
//
// The kernel computes float r[4] in a loop, one lgamma each, then reads r. With the same input
// every run must give the same output. The .ll file is MetalCL's output without the workaround.
#import <Metal/Metal.h>
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2) return fprintf(stderr, "usage: race race.metallib\n"), 2;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    NSError *e;
    id<MTLLibrary> lib = [d newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&e];
    id<MTLComputePipelineState> p = lib ? [d newComputePipelineStateWithFunction:[lib newFunctionWithName:lib.functionNames[0]] error:&e] : nil;
    if (!p) return NSLog(@"%@", e), 1;
    enum { N = 1 << 22 };
    id<MTLBuffer> in = [d newBufferWithLength:4 * N options:0], out = [d newBufferWithLength:4 * N options:0], root = [d newBufferWithLength:256 options:0];
    uint32_t *a = in.contents, *b = out.contents, *first = malloc(4 * N);
    srandom(7);
    for (int i = 0; i < N; i++) a[i] = random() * 2u + (random() & 1);
    *(uint64_t *)((char *)root.contents + 112) = in.gpuAddress;
    *(uint64_t *)((char *)root.contents + 120) = out.gpuAddress;
    id<MTLCommandQueue> q = [d newCommandQueue];
    long wrong = 0;
    for (int run = 0; run < 60; run++) @autoreleasepool {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p];
      [enc setBuffer:root offset:0 atIndex:0];
      [enc useResource:in usage:MTLResourceUsageRead];
      [enc useResource:out usage:MTLResourceUsageWrite];
      [enc dispatchThreads:MTLSizeMake(N / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (!run) memcpy(first, b, 4 * N);
      for (int i = 0; i < N; i++) wrong += b[i] != first[i];
    }
    printf("%ld of %ld values differ from the first run\n", wrong, 59L * N);
    return wrong != 0;
  }
}
