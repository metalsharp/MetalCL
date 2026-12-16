// Loads Metal libraries that MetalCL made (mclc -o) and builds a pipeline of every function.
// For systems whose GPU MetalCL itself does not accept, such as virtual ones.
//   clang -fobjc-arc -framework Foundation -framework Metal load.m -o load && ./load *.metallib
#import <Metal/Metal.h>

int main(int argc, char **argv) {
  @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    printf("%s, macOS %s\n", d.name.UTF8String, NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
    int good = 0, bad = 0;
    for (int i = 1; i < argc; i++) {
      NSData *data = [NSData dataWithContentsOfFile:@(argv[i])];
      NSError *e = nil;
      id<MTLLibrary> l = [d newLibraryWithData:dispatch_data_create(data.bytes, data.length, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT) error:&e];
      if (!l) {
        printf("%s: %s\n", argv[i], e.localizedDescription.UTF8String), bad++;
        continue;
      }
      for (NSString *name in l.functionNames) {
        id<MTLFunction> f = [l newFunctionWithName:name];
        if (f && [d newComputePipelineStateWithFunction:f error:&e]) good++;
        else printf("%s %s: %s\n", argv[i], name.UTF8String, e.localizedDescription.UTF8String), bad++;
      }
    }
    printf("%d pipelines, %d failures\n", good, bad);
    return bad != 0;
  }
}
