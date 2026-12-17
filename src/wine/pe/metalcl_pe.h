#ifndef METALCL_PE_H
#define METALCL_PE_H
#define COBJMACROS
#include <windows.h>
#include <winternl.h>
#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#define CL_TARGET_OPENCL_VERSION 310
#define CL_USE_DEPRECATED_OPENCL_1_0_APIS
#define CL_USE_DEPRECATED_OPENCL_1_1_APIS
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_USE_DEPRECATED_OPENCL_2_0_APIS
#define CL_USE_DEPRECATED_OPENCL_2_1_APIS
#define CL_USE_DEPRECATED_OPENCL_2_2_APIS
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <CL/cl_gl.h>
#include <CL/cl_icd.h>
#include "../metalcl_wine.h"
#include "metalcl/direct3d.h"
#ifndef STATUS_SUCCESS
#define STATUS_SUCCESS ((NTSTATUS)0)
#endif
#ifndef STATUS_MORE_ENTRIES
#define STATUS_MORE_ENTRIES ((NTSTATUS)0x00000105)
#endif

NTSTATUS mcl_call( unsigned int code, void *params );
void mcl_start_callbacks(void);
void mcl_flush_gl(void);
char *mcl_host_options( const char *options );
UINT64 mcl_svm_free_record( void (CL_CALLBACK *function)( cl_command_queue, cl_uint, void *[], void * ), void *data,
                            cl_uint count, void **pointers );

struct mcl_extension
{
    const char *name;
    void *function;
};
extern const struct mcl_extension mcl_extensions[];
/* What pe.gen.c has for a function that is written by hand. */
cl_int CL_API_CALL core_clReleaseMemObject( cl_mem memobj );
extern const void *const mcl_dispatch[];

#ifdef _WIN64

#define SCRATCH
#define DONE
#define WIDEN( array, count ) ((ULONG_PTR)(array))
#define WIDEN_LIST( list ) ((ULONG_PTR)(list))
#define WIDEN_IMAGE_DESC( desc ) ((ULONG_PTR)(desc))
#define WIDEN_REGION( region, type ) ((ULONG_PTR)(region))
#define RESULT( array, count ) ((ULONG_PTR)(array))
#define NARROW( array, wide, count )
#define INFO_SIZE( size ) (size)
#define INFO( wide, pointers ) \
    p.param_value = (ULONG_PTR)param_value, p.param_value_size_ret = (ULONG_PTR)param_value_size_ret
#define INFO_DONE

#else

/* Memory for one call's widened arrays. */
struct scratch
{
    UINT64 stack[64];
    unsigned int used;
    void *heap[16];
    unsigned int heap_count;
};
UINT64 *scratch_alloc( struct scratch *scratch, size_t count );
void scratch_free( struct scratch *scratch );
UINT64 widen( struct scratch *scratch, const void *array, size_t count );
UINT64 widen_list( struct scratch *scratch, const void *list );
UINT64 widen_image_desc( struct scratch *scratch, const cl_image_desc *desc );
UINT64 widen_region( struct scratch *scratch, const void *region, cl_buffer_create_type type );
UINT64 out_array( struct scratch *scratch, void *array, size_t count );
void narrow( void *array, UINT64 wide, size_t count );

struct info
{
    BOOL wide, pointers;
    UINT64 value, size, ret;
};
void info_start( struct scratch *scratch, struct info *info, BOOL pointers, size_t size, void *value );
void info_finish( const struct info *info, cl_int status, size_t size, void *value, size_t *ret );

#define SCRATCH struct scratch scratch; scratch.used = scratch.heap_count = 0
#define DONE scratch_free( &scratch )
#define WIDEN( array, count ) widen( &scratch, array, count )
#define WIDEN_LIST( list ) widen_list( &scratch, list )
#define WIDEN_IMAGE_DESC( desc ) widen_image_desc( &scratch, desc )
#define WIDEN_REGION( region, type ) widen_region( &scratch, region, type )
#define RESULT( array, count ) out_array( &scratch, array, count )
#define NARROW( array, wide, count ) narrow( array, wide, count )
#define INFO_SIZE( size ) ((UINT64)(size) * 2)
#define INFO( is_wide, has_pointers )                                                \
    struct info info;                                                                \
    info.wide = is_wide;                                                             \
    info_start( &scratch, &info, info.wide && has_pointers && param_name == CL_PROGRAM_BINARIES, param_value_size, param_value ); \
    p.param_value_size = info.size, p.param_value = info.value;                      \
    p.param_value_size_ret = (ULONG_PTR)&info.ret
#define INFO_DONE info_finish( &info, (cl_int)p.ret, param_value_size, param_value, param_value_size_ret )

#endif
#endif
