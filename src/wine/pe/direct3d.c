/* cl_khr_d3d10_sharing and cl_khr_d3d11_sharing: the half with Direct3D (metalcl/direct3d.h).
 *
 * An object made from a Direct3D resource is an OpenCL buffer or image of its own. Acquiring it
 * copies the subresource to it, releasing it copies it back, through a staging resource. Only
 * Direct3D's own functions are used, so it does not matter whose Direct3D the program has. */
#include "metalcl_pe.h"

enum kind { kind_buffer, kind_texture2d, kind_texture3d };

struct shared
{
    struct shared *next;
    cl_mem mem;
    int version;                /* 10 or 11 */
    enum kind kind;
    IUnknown *resource, *staging;
    UINT subresource;
    size_t size[3];             /* in bytes or texels */
};

static struct shared *objects;
static SRWLOCK objects_lock = SRWLOCK_INIT;

static const struct
{
    DXGI_FORMAT dxgi;
    cl_image_format cl;
} formats[] =
{
    { DXGI_FORMAT_R32G32B32A32_FLOAT, { CL_RGBA, CL_FLOAT } },
    { DXGI_FORMAT_R32G32B32A32_UINT, { CL_RGBA, CL_UNSIGNED_INT32 } },
    { DXGI_FORMAT_R32G32B32A32_SINT, { CL_RGBA, CL_SIGNED_INT32 } },
    { DXGI_FORMAT_R16G16B16A16_FLOAT, { CL_RGBA, CL_HALF_FLOAT } },
    { DXGI_FORMAT_R16G16B16A16_UNORM, { CL_RGBA, CL_UNORM_INT16 } },
    { DXGI_FORMAT_R16G16B16A16_UINT, { CL_RGBA, CL_UNSIGNED_INT16 } },
    { DXGI_FORMAT_R16G16B16A16_SNORM, { CL_RGBA, CL_SNORM_INT16 } },
    { DXGI_FORMAT_R16G16B16A16_SINT, { CL_RGBA, CL_SIGNED_INT16 } },
    { DXGI_FORMAT_B8G8R8A8_UNORM, { CL_BGRA, CL_UNORM_INT8 } },
    { DXGI_FORMAT_R8G8B8A8_UNORM, { CL_RGBA, CL_UNORM_INT8 } },
    { DXGI_FORMAT_R8G8B8A8_UINT, { CL_RGBA, CL_UNSIGNED_INT8 } },
    { DXGI_FORMAT_R8G8B8A8_SNORM, { CL_RGBA, CL_SNORM_INT8 } },
    { DXGI_FORMAT_R8G8B8A8_SINT, { CL_RGBA, CL_SIGNED_INT8 } },
    { DXGI_FORMAT_R32G32_FLOAT, { CL_RG, CL_FLOAT } },
    { DXGI_FORMAT_R32G32_UINT, { CL_RG, CL_UNSIGNED_INT32 } },
    { DXGI_FORMAT_R32G32_SINT, { CL_RG, CL_SIGNED_INT32 } },
    { DXGI_FORMAT_R16G16_FLOAT, { CL_RG, CL_HALF_FLOAT } },
    { DXGI_FORMAT_R16G16_UNORM, { CL_RG, CL_UNORM_INT16 } },
    { DXGI_FORMAT_R16G16_UINT, { CL_RG, CL_UNSIGNED_INT16 } },
    { DXGI_FORMAT_R16G16_SNORM, { CL_RG, CL_SNORM_INT16 } },
    { DXGI_FORMAT_R16G16_SINT, { CL_RG, CL_SIGNED_INT16 } },
    { DXGI_FORMAT_R8G8_UNORM, { CL_RG, CL_UNORM_INT8 } },
    { DXGI_FORMAT_R8G8_UINT, { CL_RG, CL_UNSIGNED_INT8 } },
    { DXGI_FORMAT_R8G8_SNORM, { CL_RG, CL_SNORM_INT8 } },
    { DXGI_FORMAT_R8G8_SINT, { CL_RG, CL_SIGNED_INT8 } },
    { DXGI_FORMAT_R32_FLOAT, { CL_R, CL_FLOAT } },
    { DXGI_FORMAT_R32_UINT, { CL_R, CL_UNSIGNED_INT32 } },
    { DXGI_FORMAT_R32_SINT, { CL_R, CL_SIGNED_INT32 } },
    { DXGI_FORMAT_R16_FLOAT, { CL_R, CL_HALF_FLOAT } },
    { DXGI_FORMAT_R16_UNORM, { CL_R, CL_UNORM_INT16 } },
    { DXGI_FORMAT_R16_UINT, { CL_R, CL_UNSIGNED_INT16 } },
    { DXGI_FORMAT_R16_SNORM, { CL_R, CL_SNORM_INT16 } },
    { DXGI_FORMAT_R16_SINT, { CL_R, CL_SIGNED_INT16 } },
    { DXGI_FORMAT_R8_UNORM, { CL_R, CL_UNORM_INT8 } },
    { DXGI_FORMAT_R8_UINT, { CL_R, CL_UNSIGNED_INT8 } },
    { DXGI_FORMAT_R8_SNORM, { CL_R, CL_SNORM_INT8 } },
    { DXGI_FORMAT_R8_SINT, { CL_R, CL_SIGNED_INT8 } },
};

/* ------------------------------------------------- one Direct3D or the other */

/* Direct3D 10's descriptions, with the same values for the flags, begin as Direct3D 11's do. */
C_ASSERT( sizeof(D3D10_TEXTURE2D_DESC) == sizeof(D3D11_TEXTURE2D_DESC) );
C_ASSERT( sizeof(D3D10_TEXTURE3D_DESC) == sizeof(D3D11_TEXTURE3D_DESC) );
C_ASSERT( offsetof( D3D10_BUFFER_DESC, MiscFlags ) == offsetof( D3D11_BUFFER_DESC, MiscFlags ) );
C_ASSERT( (int)D3D10_USAGE_STAGING == (int)D3D11_USAGE_STAGING && (int)D3D10_USAGE_IMMUTABLE == (int)D3D11_USAGE_IMMUTABLE );
C_ASSERT( (int)D3D10_CPU_ACCESS_READ == (int)D3D11_CPU_ACCESS_READ && (int)D3D10_CPU_ACCESS_WRITE == (int)D3D11_CPU_ACCESS_WRITE );

union desc
{
    D3D11_BUFFER_DESC buffer;
    D3D11_TEXTURE2D_DESC texture2d;
    D3D11_TEXTURE3D_DESC texture3d;
};

static void get_desc( int version, enum kind kind, void *resource, union desc *desc )
{
    memset( desc, 0, sizeof(*desc) );
    if (version == 10) switch (kind)
    {
    case kind_buffer: ID3D10Buffer_GetDesc( (ID3D10Buffer *)resource, (D3D10_BUFFER_DESC *)desc ); break;
    case kind_texture2d: ID3D10Texture2D_GetDesc( (ID3D10Texture2D *)resource, (D3D10_TEXTURE2D_DESC *)desc ); break;
    case kind_texture3d: ID3D10Texture3D_GetDesc( (ID3D10Texture3D *)resource, (D3D10_TEXTURE3D_DESC *)desc ); break;
    }
    else switch (kind)
    {
    case kind_buffer: ID3D11Buffer_GetDesc( (ID3D11Buffer *)resource, &desc->buffer ); break;
    case kind_texture2d: ID3D11Texture2D_GetDesc( (ID3D11Texture2D *)resource, &desc->texture2d ); break;
    case kind_texture3d: ID3D11Texture3D_GetDesc( (ID3D11Texture3D *)resource, &desc->texture3d ); break;
    }
}

/* With a reference. */
static IUnknown *get_device( int version, void *resource )
{
    IUnknown *device = NULL;

    if (version == 10) ID3D10DeviceChild_GetDevice( (ID3D10DeviceChild *)resource, (ID3D10Device **)&device );
    else ID3D11DeviceChild_GetDevice( (ID3D11DeviceChild *)resource, (ID3D11Device **)&device );
    return device;
}

static HRESULT create_staging( struct shared *object )
{
    IUnknown *device = get_device( object->version, object->resource );
    union desc desc;
    HRESULT hr = E_FAIL;

    if (!device) return hr;
    get_desc( object->version, object->kind, object->resource, &desc );
    switch (object->kind)
    {
    case kind_buffer:
        desc.buffer.Usage = D3D11_USAGE_STAGING;
        desc.buffer.BindFlags = desc.buffer.MiscFlags = desc.buffer.StructureByteStride = 0;
        desc.buffer.CPUAccessFlags = D3D11_CPU_ACCESS_READ | D3D11_CPU_ACCESS_WRITE;
        if (object->version == 10)
            hr = ID3D10Device_CreateBuffer( (ID3D10Device *)device, (D3D10_BUFFER_DESC *)&desc, NULL, (ID3D10Buffer **)&object->staging );
        else hr = ID3D11Device_CreateBuffer( (ID3D11Device *)device, &desc.buffer, NULL, (ID3D11Buffer **)&object->staging );
        break;
    case kind_texture2d:
        desc.texture2d.Width = object->size[0];
        desc.texture2d.Height = object->size[1];
        desc.texture2d.MipLevels = desc.texture2d.ArraySize = 1;
        desc.texture2d.Usage = D3D11_USAGE_STAGING;
        desc.texture2d.BindFlags = desc.texture2d.MiscFlags = 0;
        desc.texture2d.CPUAccessFlags = D3D11_CPU_ACCESS_READ | D3D11_CPU_ACCESS_WRITE;
        if (object->version == 10)
            hr = ID3D10Device_CreateTexture2D( (ID3D10Device *)device, (D3D10_TEXTURE2D_DESC *)&desc, NULL, (ID3D10Texture2D **)&object->staging );
        else hr = ID3D11Device_CreateTexture2D( (ID3D11Device *)device, &desc.texture2d, NULL, (ID3D11Texture2D **)&object->staging );
        break;
    case kind_texture3d:
        desc.texture3d.Width = object->size[0];
        desc.texture3d.Height = object->size[1];
        desc.texture3d.Depth = object->size[2];
        desc.texture3d.MipLevels = 1;
        desc.texture3d.Usage = D3D11_USAGE_STAGING;
        desc.texture3d.BindFlags = desc.texture3d.MiscFlags = 0;
        desc.texture3d.CPUAccessFlags = D3D11_CPU_ACCESS_READ | D3D11_CPU_ACCESS_WRITE;
        if (object->version == 10)
            hr = ID3D10Device_CreateTexture3D( (ID3D10Device *)device, (D3D10_TEXTURE3D_DESC *)&desc, NULL, (ID3D10Texture3D **)&object->staging );
        else hr = ID3D11Device_CreateTexture3D( (ID3D11Device *)device, &desc.texture3d, NULL, (ID3D11Texture3D **)&object->staging );
        break;
    }
    IUnknown_Release( device );
    return hr;
}

/* Between the resource and its staging resource. The program's predicate must not stop it. */
static void copy( struct shared *object, BOOL to_staging )
{
    IUnknown *device = get_device( object->version, object->resource );
    IUnknown *from = to_staging ? object->resource : object->staging, *to = to_staging ? object->staging : object->resource;
    UINT from_index = to_staging ? object->subresource : 0, to_index = to_staging ? 0 : object->subresource;
    BOOL value = FALSE;

    if (object->version == 10)
    {
        ID3D10Device *d = (ID3D10Device *)device;
        ID3D10Predicate *predicate = NULL;

        ID3D10Device_GetPredication( d, &predicate, &value );
        if (predicate) ID3D10Device_SetPredication( d, NULL, FALSE );
        ID3D10Device_CopySubresourceRegion( d, (ID3D10Resource *)to, to_index, 0, 0, 0, (ID3D10Resource *)from, from_index, NULL );
        if (predicate)
        {
            ID3D10Device_SetPredication( d, predicate, value );
            ID3D10Predicate_Release( predicate );
        }
    }
    else
    {
        ID3D11DeviceContext *context;
        ID3D11Predicate *predicate = NULL;

        ID3D11Device_GetImmediateContext( (ID3D11Device *)device, &context );
        ID3D11DeviceContext_GetPredication( context, &predicate, &value );
        if (predicate) ID3D11DeviceContext_SetPredication( context, NULL, FALSE );
        ID3D11DeviceContext_CopySubresourceRegion( context, (ID3D11Resource *)to, to_index, 0, 0, 0, (ID3D11Resource *)from, from_index, NULL );
        if (predicate)
        {
            ID3D11DeviceContext_SetPredication( context, predicate, value );
            ID3D11Predicate_Release( predicate );
        }
        ID3D11DeviceContext_Release( context );
    }
    IUnknown_Release( device );
}

static HRESULT map( struct shared *object, BOOL write, D3D11_MAPPED_SUBRESOURCE *mapped )
{
    HRESULT hr = E_FAIL;

    memset( mapped, 0, sizeof(*mapped) );
    if (object->version == 10)
    {
        D3D10_MAP type = write ? D3D10_MAP_WRITE : D3D10_MAP_READ;
        D3D10_MAPPED_TEXTURE2D flat = { 0 };
        D3D10_MAPPED_TEXTURE3D deep = { 0 };

        switch (object->kind)
        {
        case kind_buffer: return ID3D10Buffer_Map( (ID3D10Buffer *)object->staging, type, 0, &mapped->pData );
        case kind_texture2d:
            hr = ID3D10Texture2D_Map( (ID3D10Texture2D *)object->staging, 0, type, 0, &flat );
            mapped->pData = flat.pData;
            mapped->RowPitch = flat.RowPitch;
            break;
        case kind_texture3d:
            hr = ID3D10Texture3D_Map( (ID3D10Texture3D *)object->staging, 0, type, 0, &deep );
            mapped->pData = deep.pData;
            mapped->RowPitch = deep.RowPitch;
            mapped->DepthPitch = deep.DepthPitch;
            break;
        }
    }
    else
    {
        IUnknown *device = get_device( 11, object->staging );
        ID3D11DeviceContext *context;

        ID3D11Device_GetImmediateContext( (ID3D11Device *)device, &context );
        hr = ID3D11DeviceContext_Map( context, (ID3D11Resource *)object->staging, 0, write ? D3D11_MAP_WRITE : D3D11_MAP_READ, 0, mapped );
        ID3D11DeviceContext_Release( context );
        IUnknown_Release( device );
    }
    return hr;
}

static void unmap( struct shared *object )
{
    if (object->version == 10) switch (object->kind)
    {
    case kind_buffer: ID3D10Buffer_Unmap( (ID3D10Buffer *)object->staging ); break;
    case kind_texture2d: ID3D10Texture2D_Unmap( (ID3D10Texture2D *)object->staging, 0 ); break;
    case kind_texture3d: ID3D10Texture3D_Unmap( (ID3D10Texture3D *)object->staging, 0 ); break;
    }
    else
    {
        IUnknown *device = get_device( 11, object->staging );
        ID3D11DeviceContext *context;

        ID3D11Device_GetImmediateContext( (ID3D11Device *)device, &context );
        ID3D11DeviceContext_Unmap( context, (ID3D11Resource *)object->staging, 0 );
        ID3D11DeviceContext_Release( context );
        IUnknown_Release( device );
    }
}

/* ------------------------------------------------------------------- objects */

static struct shared *find_object( cl_mem mem )
{
    struct shared *object;

    AcquireSRWLockShared( &objects_lock );
    for (object = objects; object && object->mem != mem; object = object->next) ;
    ReleaseSRWLockShared( &objects_lock );
    return object;
}

/* Takes the object out of the list, if it is there. */
static void unlink_object( struct shared *object )
{
    struct shared **p;

    AcquireSRWLockExclusive( &objects_lock );
    for (p = &objects; *p && *p != object; p = &(*p)->next) ;
    if (*p) *p = object->next;
    ReleaseSRWLockExclusive( &objects_lock );
}

static void free_object( struct shared *object )
{
    if (object->staging) IUnknown_Release( object->staging );
    IUnknown_Release( object->resource );
    free( object );
}

/* The resource is given back at once, not when the last command is done with the memory object:
 * a swap chain cannot be resized before, for one. */
cl_int CL_API_CALL clReleaseMemObject( cl_mem mem )
{
    struct shared *object = objects ? find_object( mem ) : NULL;
    cl_uint references = 0;
    cl_int ret;

    if (object && !clGetMemObjectInfo( mem, CL_MEM_REFERENCE_COUNT, sizeof(references), &references, NULL ) && references == 1)
        unlink_object( object );
    else object = NULL;
    ret = core_clReleaseMemObject( mem );
    if (object) free_object( object );
    return ret;
}

/* The Direct3D device that the context was made with, or NULL. */
static IUnknown *context_device( cl_context context, int version )
{
    cl_context_properties *list, *p, name = version == 10 ? CL_CONTEXT_D3D10_DEVICE_KHR : CL_CONTEXT_D3D11_DEVICE_KHR;
    IUnknown *device = NULL;
    size_t size = 0;

    if (clGetContextInfo( context, CL_CONTEXT_PROPERTIES, 0, NULL, &size ) || !size || !(list = malloc( size ))) return NULL;
    if (!clGetContextInfo( context, CL_CONTEXT_PROPERTIES, size, list, NULL ))
        for (p = list; *p; p += 2)
            if (*p == name) device = (IUnknown *)p[1];
    free( list );
    return device;
}

static BOOL same_object( IUnknown *a, IUnknown *b )
{
    static const GUID iid = { 0, 0, 0, { 0xc0, 0, 0, 0, 0, 0, 0, 0x46 } }; /* IUnknown */
    IUnknown *x = NULL, *y = NULL;
    BOOL same;

    if (a == b) return TRUE;
    if (!a || !b) return FALSE;
    IUnknown_QueryInterface( a, &iid, (void **)&x );
    IUnknown_QueryInterface( b, &iid, (void **)&y );
    same = x && x == y;
    if (x) IUnknown_Release( x );
    if (y) IUnknown_Release( y );
    return same;
}

static cl_mem create( int version, enum kind kind, cl_context context, cl_mem_flags flags, void *resource, UINT subresource, cl_int *error )
{
    const cl_int bad_resource = version == 10 ? CL_INVALID_D3D10_RESOURCE_KHR : CL_INVALID_D3D11_RESOURCE_KHR;
    const cl_mem_flags access = flags & (CL_MEM_READ_WRITE | CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY);
    cl_mem_properties properties[] =
    {
        version == 10 ? CL_MEM_D3D10_RESOURCE_KHR : CL_MEM_D3D11_RESOURCE_KHR, (ULONG_PTR)resource,
        version == 10 ? CL_IMAGE_D3D10_SUBRESOURCE_KHR : CL_IMAGE_D3D11_SUBRESOURCE_KHR, subresource, 0
    };
    struct shared *object = NULL, *other;
    cl_image_format format = { 0 };
    cl_image_desc image = { 0 };
    IUnknown *device, *own;
    cl_uint references;
    union desc desc;
    cl_int ret;
    UINT i, level;

    if ((ret = clGetContextInfo( context, CL_CONTEXT_REFERENCE_COUNT, sizeof(references), &references, NULL ))) goto done;
    ret = CL_INVALID_CONTEXT;
    if (!(device = context_device( context, version ))) goto done;
    ret = CL_INVALID_VALUE;
    if (flags != access || (access & (access - 1))) goto done;
    ret = bad_resource;
    if (!resource) goto done;
    own = get_device( version, resource );
    i = same_object( device, own );
    if (own) IUnknown_Release( own );
    if (!i) goto done;

    get_desc( version, kind, resource, &desc );
    ret = CL_OUT_OF_HOST_MEMORY;
    if (!(object = calloc( 1, sizeof(*object) ))) goto done;
    object->version = version;
    object->kind = kind;
    object->subresource = subresource;
    object->size[0] = object->size[1] = object->size[2] = 1;
    switch (kind)
    {
    case kind_buffer:
        ret = bad_resource;
        if (desc.buffer.Usage == D3D11_USAGE_IMMUTABLE) goto done;
        object->size[0] = desc.buffer.ByteWidth;
        break;
    case kind_texture2d:
        ret = CL_INVALID_VALUE;
        if (subresource >= desc.texture2d.MipLevels * desc.texture2d.ArraySize) goto done;
        ret = bad_resource;
        if (desc.texture2d.Usage == D3D11_USAGE_IMMUTABLE || desc.texture2d.SampleDesc.Count > 1) goto done;
        level = subresource % desc.texture2d.MipLevels;
        object->size[0] = max( desc.texture2d.Width >> level, 1 );
        object->size[1] = max( desc.texture2d.Height >> level, 1 );
        image.image_type = CL_MEM_OBJECT_IMAGE2D;
        break;
    case kind_texture3d:
        ret = CL_INVALID_VALUE;
        if (subresource >= desc.texture3d.MipLevels) goto done;
        ret = bad_resource;
        if (desc.texture3d.Usage == D3D11_USAGE_IMMUTABLE) goto done;
        object->size[0] = max( desc.texture3d.Width >> subresource, 1 );
        object->size[1] = max( desc.texture3d.Height >> subresource, 1 );
        object->size[2] = max( desc.texture3d.Depth >> subresource, 1 );
        image.image_type = CL_MEM_OBJECT_IMAGE3D;
        image.image_depth = object->size[2];
        break;
    }
    if (kind != kind_buffer)
    {
        DXGI_FORMAT dxgi = kind == kind_texture2d ? desc.texture2d.Format : desc.texture3d.Format;

        for (i = 0; i < ARRAYSIZE(formats) && formats[i].dxgi != dxgi; i++) ;
        ret = CL_INVALID_IMAGE_FORMAT_DESCRIPTOR;
        if (i == ARRAYSIZE(formats)) goto done;
        format = formats[i].cl;
        image.image_width = object->size[0];
        image.image_height = object->size[1];
    }

    /* One memory object for each subresource. The list's lock keeps it so. */
    AcquireSRWLockExclusive( &objects_lock );
    for (other = objects; other; other = other->next)
        if (other->resource == resource && other->subresource == subresource) break;
    ret = bad_resource;
    if (!other)
    {
        if (kind == kind_buffer) object->mem = clCreateBufferWithProperties( context, properties, flags, object->size[0], NULL, &ret );
        else object->mem = clCreateImageWithProperties( context, properties, flags, &format, &image, NULL, &ret );
        if (ret == CL_IMAGE_FORMAT_NOT_SUPPORTED) ret = CL_INVALID_IMAGE_FORMAT_DESCRIPTOR;
        if (object->mem)
        {
            object->resource = resource;
            IUnknown_AddRef( object->resource );
            object->next = objects;
            objects = object;
        }
    }
    ReleaseSRWLockExclusive( &objects_lock );

done:
    if (error) *error = ret;
    if (!ret) return object->mem;
    free( object );
    return NULL;
}

static cl_int get_devices( cl_platform_id platform, BOOL source, void *object, BOOL set, cl_uint count, cl_device_id *devices, cl_uint *ret_count )
{
    /* There is one GPU, and contents are copied, so every Direct3D device will do. */
    if (!source || !set || !object) return CL_INVALID_VALUE;
    return clGetDeviceIDs( platform, CL_DEVICE_TYPE_ALL, count, devices, ret_count );
}

/* ------------------------------------------------------------------ commands */

static cl_int move( struct shared *object, BOOL acquire, cl_command_queue queue, cl_uint wait_count, const cl_event *wait, cl_event *event )
{
    static const size_t origin[3];
    D3D11_MAPPED_SUBRESOURCE mapped;
    cl_int ret;

    if (FAILED(map( object, !acquire, &mapped ))) return CL_OUT_OF_RESOURCES;
    /* A blocking write returns when the contents have been taken, not when it is done. */
    if (object->kind == kind_buffer)
    {
        if (acquire) ret = clEnqueueWriteBuffer( queue, object->mem, CL_TRUE, 0, object->size[0], mapped.pData, wait_count, wait, event );
        else ret = clEnqueueReadBuffer( queue, object->mem, CL_TRUE, 0, object->size[0], mapped.pData, wait_count, wait, event );
    }
    else
    {
        size_t slice = object->kind == kind_texture3d ? mapped.DepthPitch : 0;

        if (acquire)
            ret = clEnqueueWriteImage( queue, object->mem, CL_TRUE, origin, object->size, mapped.RowPitch, slice, mapped.pData, wait_count, wait, event );
        else
            ret = clEnqueueReadImage( queue, object->mem, CL_TRUE, origin, object->size, mapped.RowPitch, slice, mapped.pData, wait_count, wait, event );
    }
    unmap( object );
    return ret;
}

static cl_int hand_over( int version, BOOL acquire, cl_command_queue queue, cl_uint count, const cl_mem *mems, cl_uint wait_count,
                         const cl_event *wait, cl_event *event )
{
    const cl_command_type give_back = version == 10 ? CL_COMMAND_RELEASE_D3D10_OBJECTS_KHR : CL_COMMAND_RELEASE_D3D11_OBJECTS_KHR;
    const cl_command_type take = version == 10 ? CL_COMMAND_ACQUIRE_D3D10_OBJECTS_KHR : CL_COMMAND_ACQUIRE_D3D11_OBJECTS_KHR;
    const cl_command_type type = acquire ? take : give_back;
    cl_command_queue_properties properties = 0;
    cl_event *events = NULL;
    cl_uint i, queued = 0;
    cl_int ret;

    if ((ret = clHandOverDirect3DObjectsMCL( queue, type, CL_FALSE, count, mems, wait_count, wait, NULL ))) return ret;
    if (!count) return clHandOverDirect3DObjectsMCL( queue, type, CL_TRUE, 0, NULL, wait_count, wait, event );

    if (!(events = calloc( count, sizeof(*events) ))) ret = CL_OUT_OF_HOST_MEMORY;
    for (i = 0; i < count && !ret; i++)
    {
        struct shared *object = find_object( mems[i] );

        if (!object) ret = CL_INVALID_MEM_OBJECT;
        else if (!object->staging && FAILED(create_staging( object ))) ret = CL_OUT_OF_RESOURCES;
        else if (acquire) copy( object, TRUE ); /* all of them, before waiting for the first */
    }
    if (!acquire && !ret)
    {
        /* What was queued before comes first, in any queue. */
        ret = clGetCommandQueueInfo( queue, CL_QUEUE_PROPERTIES, sizeof(properties), &properties, NULL );
        if (!ret && properties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE) ret = clEnqueueBarrierWithWaitList( queue, 0, NULL, NULL );
    }
    for (i = 0; i < count && !ret; i++)
        if (!(ret = move( find_object( mems[i] ), acquire, queue, wait_count, wait, &events[i] ))) queued++;
    if (!ret && !acquire)
        for (i = 0; i < count; i++) copy( find_object( mems[i] ), FALSE );

    if (!ret) ret = clHandOverDirect3DObjectsMCL( queue, type, CL_TRUE, count, mems, queued, events, event );
    else if (acquire) clHandOverDirect3DObjectsMCL( queue, give_back, CL_TRUE, count, mems, 0, NULL, NULL );
    for (i = 0; i < queued; i++) clReleaseEvent( events[i] );
    free( events );
    return ret;
}

/* --------------------------------------------------------------- the functions */

#define FUNCTIONS( v )                                                                                                          \
    cl_int CL_API_CALL clGetDeviceIDsFromD3D##v##KHR( cl_platform_id platform, cl_d3d##v##_device_source_khr source, void *object, \
                                                      cl_d3d##v##_device_set_khr set, cl_uint count, cl_device_id *devices,     \
                                                      cl_uint *ret_count )                                                      \
    {                                                                                                                           \
        return get_devices( platform, source == CL_D3D##v##_DEVICE_KHR || source == CL_D3D##v##_DXGI_ADAPTER_KHR, object,       \
                            set == CL_PREFERRED_DEVICES_FOR_D3D##v##_KHR || set == CL_ALL_DEVICES_FOR_D3D##v##_KHR, count,      \
                            devices, ret_count );                                                                               \
    }                                                                                                                           \
    cl_mem CL_API_CALL clCreateFromD3D##v##BufferKHR( cl_context context, cl_mem_flags flags, ID3D##v##Buffer *resource, cl_int *error ) \
    {                                                                                                                           \
        return create( v, kind_buffer, context, flags, resource, 0, error );                                                    \
    }                                                                                                                           \
    cl_mem CL_API_CALL clCreateFromD3D##v##Texture2DKHR( cl_context context, cl_mem_flags flags, ID3D##v##Texture2D *resource,  \
                                                         UINT subresource, cl_int *error )                                      \
    {                                                                                                                           \
        return create( v, kind_texture2d, context, flags, resource, subresource, error );                                       \
    }                                                                                                                           \
    cl_mem CL_API_CALL clCreateFromD3D##v##Texture3DKHR( cl_context context, cl_mem_flags flags, ID3D##v##Texture3D *resource,  \
                                                         UINT subresource, cl_int *error )                                      \
    {                                                                                                                           \
        return create( v, kind_texture3d, context, flags, resource, subresource, error );                                       \
    }                                                                                                                           \
    cl_int CL_API_CALL clEnqueueAcquireD3D##v##ObjectsKHR( cl_command_queue queue, cl_uint count, const cl_mem *mems,           \
                                                           cl_uint wait_count, const cl_event *wait, cl_event *event )          \
    {                                                                                                                           \
        return hand_over( v, TRUE, queue, count, mems, wait_count, wait, event );                                               \
    }                                                                                                                           \
    cl_int CL_API_CALL clEnqueueReleaseD3D##v##ObjectsKHR( cl_command_queue queue, cl_uint count, const cl_mem *mems,           \
                                                           cl_uint wait_count, const cl_event *wait, cl_event *event )          \
    {                                                                                                                           \
        return hand_over( v, FALSE, queue, count, mems, wait_count, wait, event );                                              \
    }

FUNCTIONS( 10 )
FUNCTIONS( 11 )
