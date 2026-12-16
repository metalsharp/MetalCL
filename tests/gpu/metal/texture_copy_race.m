// fill part of a texture from a buffer, then copy it out, in several arrangements
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
int main(int c,char**v){ int mode=atoi(v[1]), iters=atoi(v[2]);
 id<MTLDevice> d=MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q=[d newCommandQueue]; id<MTLFence> f=[d newFence];
 int W=101,H=138,S=58; size_t row=W*4, img=row*H, total=img*S; int bad=0;
 MTLResourceOptions o=MTLResourceStorageModeShared|((mode&1)?0:MTLResourceHazardTrackingModeUntracked);
 for(int it=0;it<iters;it++) @autoreleasepool{
  MTLTextureDescriptor*t=[MTLTextureDescriptor new]; t.textureType=MTLTextureType2DArray;t.pixelFormat=MTLPixelFormatR32Float;t.width=W;t.height=H;t.arrayLength=S;t.storageMode=MTLStorageModeShared;t.usage=3; if(mode&32)t.allowGPUOptimizedContents=NO;
  t.hazardTrackingMode=(mode&1)?MTLHazardTrackingModeTracked:MTLHazardTrackingModeUntracked;
  id<MTLTexture> x=[d newTextureWithDescriptor:t];
  uint32_t*init=malloc(total); for(size_t i=0;i<total/4;i++)init[i]=0x10000000+i;
  int ox=rand()%40, oy=rand()%40, oz=rand()%10, rw=1+rand()%(W-ox), rh=1+rand()%(H-oy), rd=1+rand()%(S-oz);
  id<MTLBuffer> src=[d newBufferWithLength:(size_t)rw*rh*rd*4 options:o], dst=[d newBufferWithLength:total options:o], up=[d newBufferWithBytes:init length:total options:o];
  uint32_t*s=src.contents; for(size_t i=0;i<(size_t)rw*rh*rd;i++)s[i]=0xabcdef01;
  if(!(mode&4)) for(int z=0;z<S;z++)[x replaceRegion:MTLRegionMake2D(0,0,W,H) mipmapLevel:0 slice:z withBytes:(char*)init+z*img bytesPerRow:row bytesPerImage:0];
  id<MTLCommandBuffer> cb=[q commandBufferWithUnretainedReferences]; id<MTLBlitCommandEncoder> b;
  if(mode&4){ b=[cb blitCommandEncoder];[b waitForFence:f];for(int z=0;z<S;z++)[b copyFromBuffer:up sourceOffset:z*img sourceBytesPerRow:row sourceBytesPerImage:img sourceSize:MTLSizeMake(W,H,1) toTexture:x destinationSlice:z destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];[b updateFence:f];[b endEncoding];}
  b=[cb blitCommandEncoder]; [b waitForFence:f];
  for(int z=0;z<rd;z++)[b copyFromBuffer:src sourceOffset:(size_t)z*rw*rh*4 sourceBytesPerRow:rw*4 sourceBytesPerImage:rw*rh*4 sourceSize:MTLSizeMake(rw,rh,1) toTexture:x destinationSlice:oz+z destinationLevel:0 destinationOrigin:MTLOriginMake(ox,oy,0)];
  [b updateFence:f];[b endEncoding];
  if(mode&2){[cb commit]; if(mode&8)[cb waitUntilCompleted]; cb=[q commandBufferWithUnretainedReferences];}
  char*out; 
  if(mode&16){ [cb commit];[cb waitUntilCompleted]; out=dst.contents; for(int z=0;z<S;z++)[x getBytes:out+z*img bytesPerRow:row bytesPerImage:0 fromRegion:MTLRegionMake2D(0,0,W,H) mipmapLevel:0 slice:z]; }
  else { b=[cb blitCommandEncoder];[b waitForFence:f];
  for(int z=0;z<S;z++)[b copyFromTexture:x sourceSlice:z sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(W,H,1) toBuffer:dst destinationOffset:z*img destinationBytesPerRow:row destinationBytesPerImage:img];
  [b updateFence:f];[b endEncoding];[cb commit];[cb waitUntilCompleted]; out=dst.contents; }
  uint32_t*r=(uint32_t*)out; int wrong=0,fx=0,fy=0,fz=0; uint32_t got=0,want=0;
  for(int z=0;z<S;z++)for(int y=0;y<H;y++)for(int X=0;X<W;X++){ size_t i=((size_t)z*H+y)*W+X; int in=X>=ox&&X<ox+rw&&y>=oy&&y<oy+rh&&z>=oz&&z<oz+rd; uint32_t e=in?0xabcdef01:init[i]; if(r[i]!=e&&!wrong++){fx=X;fy=y;fz=z;got=r[i];want=e;} }
  if(wrong&&bad++<2)printf("  it %d: %d wrong, first x%d y%d z%d got %08x want %08x; region %d,%d,%d + %d,%d,%d\n",it,wrong,fx,fy,fz,got,want,ox,oy,oz,rw,rh,rd);
  free(init);
 }
 printf("mode %2d (%s%s%s%s%s): %d of %d bad\n",mode,mode&1?"tracked ":"untracked ",mode&2?"two-cb ":"one-cb ",mode&4?"gpu-init ":"cpu-init ",mode&8?"waited ":"",mode&32?(mode&16?"getBytes noopt":"blit-out noopt"):(mode&16?"getBytes":"blit-out"),bad,iters); }
