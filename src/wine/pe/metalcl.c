/* metalcl.dll: the way into metalcl.so, callbacks, and the 32-bit program's conversions.
 * The OpenCL functions themselves are generated (pe.gen.c). */
#include "metalcl_pe.h"

typedef UINT64 unixlib_handle_t;
NTSTATUS WINAPI NtQueryVirtualMemory( HANDLE, const void *, int, void *, SIZE_T, SIZE_T * );
static HINSTANCE module;
static unixlib_handle_t unixlib;
static NTSTATUS (WINAPI *unix_call_dispatcher)( unixlib_handle_t, unsigned int, void * );

static void write_output(void)
{
    char buffer[4096];
    struct take_output_params params;
    DWORD written;

    do
    {
        params.buffer = (ULONG_PTR)buffer;
        params.size = sizeof(buffer);
        if (unix_call_dispatcher( unixlib, call_take_output, &params )) return;
        if (params.size) WriteFile( GetStdHandle( STD_OUTPUT_HANDLE ), buffer, params.size, &written, NULL );
    } while (params.size == sizeof(buffer));
}

NTSTATUS mcl_call( unsigned int code, void *params )
{
    NTSTATUS status = unix_call_dispatcher( unixlib, code, params );

    if (status != STATUS_MORE_ENTRIES) return status;
    write_output();
    return STATUS_SUCCESS;
}

/* ---------------------------------------------------------- build options */

/* The macOS name of a file or directory of the program's, to be freed. */
static char *unix_path( const char *path, size_t length )
{
    static char *(CDECL *get_unix_file_name)( const WCHAR * );
    char *result = NULL, *name;
    WCHAR *wide, full[MAX_PATH * 4];
    int count;

    if (!get_unix_file_name &&
        !(get_unix_file_name = (void *)GetProcAddress( GetModuleHandleW( L"kernel32.dll" ), "wine_get_unix_file_name" )))
        return NULL;
    count = MultiByteToWideChar( CP_ACP, 0, path, length, NULL, 0 );
    if (!(wide = malloc( (count + 1) * sizeof(WCHAR) ))) return NULL;
    MultiByteToWideChar( CP_ACP, 0, path, length, wide, count );
    wide[count] = 0;
    if (GetFullPathNameW( wide, ARRAYSIZE(full), full, NULL ) && (name = get_unix_file_name( full )))
    {
        result = _strdup( name );
        HeapFree( GetProcessHeap(), 0, name );
    }
    free( wide );
    return result;
}

struct text
{
    char *data;
    size_t used, room;
};

static void append( struct text *text, const char *data, size_t size )
{
    if (text->room - text->used <= size)
    {
        size_t room = (text->used + size + 1) * 2;
        char *bigger = realloc( text->data, room );
        if (!bigger) return;
        text->data = bigger;
        text->room = room;
    }
    memcpy( text->data + text->used, data, size );
    text->data[text->used += size] = 0;
}

static void append_include( struct text *text, const char *path, size_t length )
{
    char *name = unix_path( path, length ), *c;

    append( text, " -I\"", 4 );
    for (c = name; c && *c; c++)
    {
        if (*c == '"' || *c == '\\') append( text, "\\", 1 );
        append( text, c, 1 );
    }
    if (!name) append( text, path, length );
    append( text, "\"", 1 );
    free( name );
}

/* Where the drives are, for #include directives with whole paths. */
static void append_drives( struct text *text )
{
    DWORD drives = GetLogicalDrives();
    char root[] = "a:\\", option[] = " \"-mcl-drive=a=";

    for (; drives; drives >>= 1, root[0]++)
    {
        char *name;
        if (!(drives & 1) || !(name = unix_path( root, 3 ))) continue;
        option[13] = root[0];
        append( text, option, 15 );
        append( text, name, strlen( name ) );
        append( text, "\"", 1 );
        free( name );
    }
}

/* The options with the paths after -I translated, and the current directory, which is where
 * files included by relative name are, added. */
char *mcl_host_options( const char *options )
{
    struct text text = { 0 };
    const char *p = options ? options : "";

    while (*p)
    {
        const char *start = p, *path;
        BOOL quoted = FALSE;

        if (isspace( (unsigned char)*p ))
        {
            append( &text, p++, 1 );
            continue;
        }
        if (p[0] == '-' && p[1] == 'I')
        {
            for (p += 2; isspace( (unsigned char)*p ); p++) ;
            if (*p == '"')
            {
                for (path = ++p; *p && *p != '"'; p++) ;
                append_include( &text, path, p - path );
                if (*p) p++;
            }
            else
            {
                for (path = p; *p && !isspace( (unsigned char)*p ); p++) ;
                if (p == path) append( &text, start, p - start ); /* an error, for the compiler to report */
                else append_include( &text, path, p - path );
            }
            continue;
        }
        for (; *p && (quoted || !isspace( (unsigned char)*p )); p++)
            if (*p == '"') quoted = !quoted;
        append( &text, start, p - start );
    }
    append_include( &text, ".", 1 );
    append_drives( &text );
    /* Compile as for Windows: none of the macros of Apple's compiler. */
    append( &text, " -mcl-windows", 13 );
    return text.data;
}

static BOOL init_unix_calls(void)
{
    struct init_params params = { (ULONG_PTR)mcl_dispatch, sizeof(void *) };
    void **dispatcher = (void **)GetProcAddress( GetModuleHandleW( L"ntdll.dll" ), "__wine_unix_call_dispatcher" );

    /* MemoryWineUnixFuncs: the handle of this builtin module's unix library. */
    if (!dispatcher || NtQueryVirtualMemory( GetCurrentProcess(), module, 1000, &unixlib, sizeof(unixlib), NULL ))
        return FALSE;
    unix_call_dispatcher = *dispatcher;
    /* What opens the handles of other APIs' memory. Not every program has loaded it. */
    LoadLibraryA( "win32u.dll" );
    return !mcl_call( call_init, &params );
}

BOOL WINAPI DllMain( HINSTANCE instance, DWORD reason, void *reserved )
{
    if (reason == DLL_PROCESS_DETACH && unix_call_dispatcher) write_output();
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

/* WineMetalGL runs some OpenGL calls later, together: glFlush has them run now. */
void mcl_flush_gl(void)
{
    static void (WINAPI *flush)(void);
    HMODULE module;
    if (!flush && (module = GetModuleHandleW( L"winemetalgl.dll" ))) flush = (void *)GetProcAddress( module, "glFlush" );
    if (flush) flush();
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
