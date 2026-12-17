/* metalcl.so: hands the program's calls to libMetalCL.dylib, its callbacks to the thread
 * that metalcl.dll keeps for them, and a 32-bit program's objects memory it can address. */
#include "metalcl_unix.h"
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <stdio.h>

/* -------------------------------------------------------------- callbacks */

struct record
{
    UINT64 function, data;
};

struct message
{
    struct message *next;
    struct wait_callback_params params;
};

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t arrived = PTHREAD_COND_INITIALIZER;
static struct message *first, **last = &first;

void *mcl_callback_record( UINT64 function, UINT64 data )
{
    struct record *record = malloc( sizeof(*record) );
    if (!record) return NULL;
    record->function = function;
    record->data = data;
    return record;
}

static void post( enum callback_kind kind, const struct record *record, const void *object, INT32 status, const char *text )
{
    struct message *message;

    if (!record || !(message = calloc( 1, sizeof(*message) ))) return;
    message->params.function = record->function;
    message->params.data = record->data;
    message->params.object = (uintptr_t)object;
    message->params.status = status;
    message->params.kind = kind;
    if (text) strlcpy( message->params.text, text, sizeof(message->params.text) );
    pthread_mutex_lock( &lock );
    *last = message;
    last = &message->next;
    pthread_cond_signal( &arrived );
    pthread_mutex_unlock( &lock );
}

/* The only one that can be called more than once, so its record stays. */
void mcl_context_error_callback( const char *text, const void *info, size_t size, void *record )
{
    post( callback_context_error, record, NULL, 0, text );
}
void mcl_program_callback( cl_program program, void *record )
{
    post( callback_program, record, program, 0, NULL );
    free( record );
}
void mcl_event_callback( cl_event event, cl_int status, void *record )
{
    post( callback_event, record, event, status, NULL );
    free( record );
}
void mcl_object_callback( void *object, void *record )
{
    post( callback_object, record, object, 0, NULL );
    free( record );
}
void mcl_svm_free_callback( cl_command_queue queue, cl_uint count, void *pointers[], void *record )
{
    post( callback_svm_free, record, queue, 0, NULL );
    free( record );
}

NTSTATUS mcl_unix_wait_callback( void *args )
{
    struct message *message;

    pthread_mutex_lock( &lock );
    while (!(message = first)) pthread_cond_wait( &arrived, &lock );
    if (!(first = message->next)) last = &first;
    pthread_mutex_unlock( &lock );
    *(struct wait_callback_params *)args = message->params;
    free( message );
    return mcl_status();
}

/* ------------------------------------------------ output and build options */

/* What kernels print goes to the program's standard output, which only its side can write to:
 * it collects the text after the call that finds some. */
static pthread_mutex_t output_lock = PTHREAD_MUTEX_INITIALIZER;
static char *output;
static size_t output_size, output_room;

static void print( const char *text, size_t size )
{
    pthread_mutex_lock( &output_lock );
    if (output_room - output_size < size)
    {
        size_t room = (output_size + size) * 2;
        char *bigger = realloc( output, room );
        if (!bigger)
        {
            pthread_mutex_unlock( &output_lock );
            return;
        }
        output = bigger;
        output_room = room;
    }
    memcpy( output + output_size, text, size );
    __atomic_store_n( &output_size, output_size + size, __ATOMIC_RELEASE );
    pthread_mutex_unlock( &output_lock );
}

NTSTATUS mcl_status(void)
{
    return __atomic_load_n( &output_size, __ATOMIC_ACQUIRE ) ? STATUS_MORE_ENTRIES : STATUS_SUCCESS;
}

NTSTATUS mcl_unix_take_output( void *args )
{
    struct take_output_params *params = args;
    size_t size;

    pthread_mutex_lock( &output_lock );
    size = output_size < params->size ? output_size : params->size;
    if (size) memcpy( (void *)(uintptr_t)params->buffer, output, size );
    memmove( output, output + size, output_size - size );
    output_size -= size;
    params->size = size;
    pthread_mutex_unlock( &output_lock );
    return STATUS_SUCCESS;
}

__thread const char *mcl_build_options;
static const char *build_options(void)
{
    return mcl_build_options;
}

/* ------------------------------------------------------- memory below 4 GB */

static ULONG_PTR zero_bits;

/* Small pieces share 1 MiB chunks in 16 KiB pages (one bit each), the smallest that Metal
 * can wrap: a reservation of its own takes 64 KiB of the 32-bit address space. */
#define CHUNK_SIZE (1 << 20)
#define CHUNK_PAGE (16 << 10)

struct chunk
{
    char *base;
    UINT64 used;
    struct chunk *next;
};
static struct chunk *chunks;

/* Reservations to give back. Metal's threads free memory too, and only a thread of the
 * program's can call Wine. */
struct released
{
    void *memory;
    struct released *next;
};
static struct released *releases;
static pthread_mutex_t memory_lock = PTHREAD_MUTEX_INITIALIZER;

static void *reserve( size_t size )
{
    void *memory = NULL;
    SIZE_T length = size;

    while (releases)
    {
        struct released *r = releases;
        SIZE_T none = 0;
        releases = r->next;
        NtFreeVirtualMemory( GetCurrentProcess(), &r->memory, &none, MEM_RELEASE );
        free( r );
    }
    /* From the top: the program's own heap grows from the bottom. */
    if (NtAllocateVirtualMemory( GetCurrentProcess(), &memory, zero_bits, &length, MEM_COMMIT | MEM_RESERVE | MEM_TOP_DOWN,
                                 PAGE_READWRITE ))
    {
        fprintf( stderr, "MetalCL: no room below 4 GB for %zu bytes\n", size );
        return NULL;
    }
    return memory;
}

static void *low_alloc( size_t size )
{
    unsigned int pages = (size + CHUNK_PAGE - 1) / CHUNK_PAGE, at;
    UINT64 run = ((UINT64)1 << (pages & 63)) - 1;
    struct chunk *chunk;
    void *memory = NULL;

    pthread_mutex_lock( &memory_lock );
    if (size > CHUNK_SIZE / 2)
    {
        memory = reserve( size );
        pthread_mutex_unlock( &memory_lock );
        return memory;
    }
    for (chunk = chunks; chunk && !memory; chunk = chunk->next)
        for (at = 0; at + pages <= 64 && !memory; at++)
            if (!(chunk->used & (run << at)))
            {
                chunk->used |= run << at;
                memory = chunk->base + at * CHUNK_PAGE;
            }
    if (!memory && (chunk = malloc( sizeof(*chunk) )))
    {
        if ((chunk->base = reserve( CHUNK_SIZE )))
        {
            chunk->used = run;
            chunk->next = chunks;
            chunks = chunk;
            memory = chunk->base;
        }
        else free( chunk );
    }
    pthread_mutex_unlock( &memory_lock );
    return memory;
}

static void low_free( void *memory, size_t size )
{
    pthread_mutex_lock( &memory_lock );
    if (size > CHUNK_SIZE / 2)
    {
        struct released *r = malloc( sizeof(*r) );
        if (r)
        {
            r->memory = memory;
            r->next = releases;
            releases = r;
        }
    }
    else
    {
        unsigned int pages = (size + CHUNK_PAGE - 1) / CHUNK_PAGE;
        UINT64 run = ((UINT64)1 << pages) - 1;
        struct chunk *chunk;

        for (chunk = chunks; chunk; chunk = chunk->next)
            if ((char *)memory >= chunk->base && (char *)memory < chunk->base + CHUNK_SIZE)
            {
                chunk->used &= ~(run << (((char *)memory - chunk->base) / CHUNK_PAGE));
                break;
            }
    }
    pthread_mutex_unlock( &memory_lock );
}

/* An HGLRC of WineMetalGL's as its share group: WineMetalGL's unix library knows its handles. */
static void *gl_share_group( size_t context )
{
    static void *(*share_group)( UINT64 context );
    uint32_t i, count = _dyld_image_count();

    for (i = 0; !share_group && i < count; i++)
    {
        const char *path = _dyld_get_image_name( i ), *name = path ? strrchr( path, '/' ) : NULL;
        void *module;
        if (!name || strcmp( name, "/winemetalgl.so" ) || !(module = dlopen( path, RTLD_LAZY | RTLD_NOLOAD ))) continue;
        share_group = (void *(*)( UINT64 ))dlsym( module, "wmgl_wine_share_group" );
    }
    return share_group ? share_group( context ) : NULL;
}

NTSTATUS mcl_unix_init( void *args )
{
    const struct init_params *params = args;
    struct mcl_client client = { sizeof(client), (const void *)(uintptr_t)params->dispatch, params->pointer_size, NULL, NULL, print, build_options, gl_share_group };

    if (params->pointer_size != sizeof(void *))
    {
        SYSTEM_BASIC_INFORMATION info;
        NtQuerySystemInformation( SystemEmulationBasicInformation, &info, sizeof(info), NULL );
        zero_bits = (ULONG_PTR)info.HighestUserAddress | 0x7fffffff;
        client.alloc = low_alloc;
        client.free = low_free;
    }
    return mcl_set_client( &client ) ? STATUS_NOT_SUPPORTED : STATUS_SUCCESS;
}
