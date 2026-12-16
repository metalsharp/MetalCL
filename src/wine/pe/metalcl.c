/* metalcl.dll: the way into metalcl.so, callbacks, and the 32-bit program's conversions.
 * The OpenCL functions themselves are generated (pe.gen.c). */
#include "metalcl_pe.h"

typedef UINT64 unixlib_handle_t;
NTSTATUS WINAPI NtQueryVirtualMemory( HANDLE, const void *, int, void *, SIZE_T, SIZE_T * );
static HINSTANCE module;
static unixlib_handle_t unixlib;
static NTSTATUS (WINAPI *unix_call_dispatcher)( unixlib_handle_t, unsigned int, void * );

NTSTATUS mcl_call( unsigned int code, void *params )
{
    return unix_call_dispatcher( unixlib, code, params );
}

static BOOL init_unix_calls(void)
{
    struct init_params params = { (ULONG_PTR)mcl_dispatch, sizeof(void *) };
    void **dispatcher = (void **)GetProcAddress( GetModuleHandleW( L"ntdll.dll" ), "__wine_unix_call_dispatcher" );

    /* MemoryWineUnixFuncs: the handle of this builtin module's unix library. */
    if (!dispatcher || NtQueryVirtualMemory( GetCurrentProcess(), module, 1000, &unixlib, sizeof(unixlib), NULL ))
        return FALSE;
    unix_call_dispatcher = *dispatcher;
    return !mcl_call( call_init, &params );
}

BOOL WINAPI DllMain( HINSTANCE instance, DWORD reason, void *reserved )
{
    if (reason != DLL_PROCESS_ATTACH) return TRUE;
    module = instance;
    DisableThreadLibraryCalls( instance );
    return init_unix_calls();
}

/* -------------------------------------------------------------- callbacks */

struct svm_free_record
{
    void (CL_CALLBACK *function)( cl_command_queue, cl_uint, void *[], void * );
    void *data;
    cl_uint count;
    void *pointers[1];
};

UINT64 mcl_svm_free_record( void (CL_CALLBACK *function)( cl_command_queue, cl_uint, void *[], void * ), void *data,
                            cl_uint count, void **pointers )
{
    struct svm_free_record *record = malloc( sizeof(*record) + count * sizeof(void *) );

    if (!record) return 0;
    record->function = function;
    record->data = data;
    record->count = count;
    if (count && pointers) memcpy( record->pointers, pointers, count * sizeof(void *) );
    return (ULONG_PTR)record;
}

static DWORD WINAPI callback_thread( void *arg )
{
    struct wait_callback_params params;

    while (!mcl_call( call_wait_callback, &params ))
    {
        void *function = (void *)(ULONG_PTR)params.function, *data = (void *)(ULONG_PTR)params.data;
        void *object = (void *)(ULONG_PTR)params.object;

        switch (params.kind)
        {
        case callback_context_error:
            ((void (CL_CALLBACK *)( const char *, const void *, size_t, void * ))function)( params.text, NULL, 0, data );
            break;
        case callback_program:
        case callback_object:
            ((void (CL_CALLBACK *)( void *, void * ))function)( object, data );
            break;
        case callback_event:
            ((void (CL_CALLBACK *)( cl_event, cl_int, void * ))function)( object, params.status, data );
            break;
        case callback_svm_free:
        {
            struct svm_free_record *record = data;
            if (!record) break;
            record->function( object, record->count, record->pointers, record->data );
            free( record );
            break;
        }
        }
    }
    return 0;
}

static BOOL CALLBACK start_callback_thread( INIT_ONCE *once, void *param, void **context )
{
    HMODULE pinned;
    HANDLE thread;

    GetModuleHandleExW( GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, (const WCHAR *)module, &pinned );
    if ((thread = CreateThread( NULL, 0, callback_thread, NULL, 0, NULL ))) CloseHandle( thread );
    return TRUE;
}

void mcl_start_callbacks(void)
{
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
    InitOnceExecuteOnce( &once, start_callback_thread, NULL, NULL );
}

/* ------------------------------------------------------------- extensions */

void *CL_API_CALL clGetExtensionFunctionAddress( const char *name )
{
    const struct mcl_extension *e;

    if (!name) return NULL;
    for (e = mcl_extensions; e->name; e++)
        if (!strcmp( e->name, name )) return e->function;
    return NULL;
}

void *CL_API_CALL clGetExtensionFunctionAddressForPlatform( cl_platform_id platform, const char *name )
{
    return platform ? clGetExtensionFunctionAddress( name ) : NULL;
}

/* -------------------------------------------------------- 32-bit programs */
#ifndef _WIN64

UINT64 *scratch_alloc( struct scratch *scratch, size_t count )
{
    UINT64 *memory;

    if (count <= ARRAYSIZE(scratch->stack) - scratch->used)
    {
        memory = scratch->stack + scratch->used;
        scratch->used += count;
        return memory;
    }
    if (count > 0x7fffffff / sizeof(*memory) || scratch->heap_count == ARRAYSIZE(scratch->heap) ||
        !(memory = malloc( count * sizeof(*memory) )))
        return NULL;
    return scratch->heap[scratch->heap_count++] = memory;
}

void scratch_free( struct scratch *scratch )
{
    while (scratch->heap_count) free( scratch->heap[--scratch->heap_count] );
}

UINT64 widen( struct scratch *scratch, const void *array, size_t count )
{
    const UINT32 *from = array;
    UINT64 *to;
    size_t i;

    if (!from) return 0;
    /* A null array and an empty one are different errors. */
    if (!(to = scratch_alloc( scratch, count ? count : 1 ))) return 0;
    for (i = 0; i < count; i++) to[i] = from[i];
    return (ULONG_PTR)to;
}

/* Pairs of intptr_t, up to a zero. */
UINT64 widen_list( struct scratch *scratch, const void *list )
{
    const INT32 *from = list;
    UINT64 *to;
    size_t i, count = 0;

    if (!from) return 0;
    while (from[count]) count += 2;
    if (!(to = scratch_alloc( scratch, count + 1 ))) return 0;
    for (i = 0; i < count; i++) to[i] = (UINT32)from[i];
    to[count] = 0;
    return (ULONG_PTR)to;
}

struct image_desc64
{
    UINT32 type, pad;
    UINT64 width, height, depth, array_size, row_pitch, slice_pitch;
    UINT32 levels, samples;
    UINT64 buffer;
};

UINT64 widen_image_desc( struct scratch *scratch, const cl_image_desc *desc )
{
    struct image_desc64 *to;

    if (!desc) return 0;
    if (!(to = (struct image_desc64 *)scratch_alloc( scratch, sizeof(*to) / sizeof(UINT64) ))) return 0;
    to->type = desc->image_type;
    to->pad = 0;
    to->width = desc->image_width;
    to->height = desc->image_height;
    to->depth = desc->image_depth;
    to->array_size = desc->image_array_size;
    to->row_pitch = desc->image_row_pitch;
    to->slice_pitch = desc->image_slice_pitch;
    to->levels = desc->num_mip_levels;
    to->samples = desc->num_samples;
    to->buffer = (ULONG_PTR)desc->mem_object;
    return (ULONG_PTR)to;
}

UINT64 widen_region( struct scratch *scratch, const void *region, cl_buffer_create_type type )
{
    return type == CL_BUFFER_CREATE_TYPE_REGION ? widen( scratch, region, 2 ) : (ULONG_PTR)region;
}

/* Where the library writes results; what it leaves alone stays as it was in the program's. */
#define UNWRITTEN (~(UINT64)0)

UINT64 out_array( struct scratch *scratch, void *array, size_t count )
{
    UINT64 *wide;
    size_t i;

    if (!array) return 0;
    if (!(wide = scratch_alloc( scratch, count ? count : 1 ))) return 0;
    for (i = 0; i < count; i++) wide[i] = UNWRITTEN;
    return (ULONG_PTR)wide;
}

void narrow( void *array, UINT64 wide, size_t count )
{
    const UINT64 *from = (const UINT64 *)(ULONG_PTR)wide;
    UINT32 *to = array;
    size_t i;

    if (!from) return;
    for (i = 0; i < count; i++)
        if (from[i] != UNWRITTEN) to[i] = from[i];
}

void info_start( struct scratch *scratch, struct info *info, BOOL pointers, size_t size, void *value )
{
    info->pointers = pointers;
    info->ret = UNWRITTEN;
    info->value = (ULONG_PTR)value;
    info->size = size;
    if (!info->wide) return;
    info->size = (UINT64)size * 2;
    if (!value) return;
    /* CL_PROGRAM_BINARIES reads the pointers it writes through. */
    info->value = pointers ? widen( scratch, value, size / sizeof(void *) ) : (ULONG_PTR)scratch_alloc( scratch, size / sizeof(void *) + 1 );
}

void info_finish( const struct info *info, cl_int status, size_t size, void *value, size_t *ret )
{
    if (status) return;
    if (info->wide && !info->pointers && value && info->value && info->ret != UNWRITTEN)
    {
        const UINT64 *from = (const UINT64 *)(ULONG_PTR)info->value;
        size_t i;
        for (i = 0; i < info->ret / sizeof(UINT64); i++) ((UINT32 *)value)[i] = from[i];
    }
    if (ret && info->ret != UNWRITTEN) *ret = info->wide ? info->ret / 2 : info->ret;
}

#endif
