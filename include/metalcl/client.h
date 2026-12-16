/* How a host such as Wine's opencl module adapts libMetalCL.dylib to its programs. */
#ifndef METALCL_CLIENT_H
#define METALCL_CLIENT_H
#include <stddef.h>

struct mcl_client {
    size_t size;            /* sizeof(struct mcl_client) */
    /* What every handle's first word points to: the functions an ICD loader in the program
     * calls, in the order of cl_icd.h. */
    const void *dispatch;
    /* Size of the program's handles and pointers, 4 or 8. With 4, alloc and free must be set. */
    size_t pointer_size;
    /* Zeroed or not, 16 KB aligned memory that the program can address. alloc is only called
     * on threads that called into the library; free on any thread. */
    void *(*alloc)( size_t size );
    void (*free)( void *memory, size_t size );
};

/* Before any other call. Returns 0, or -1 if the library does not know the struct's size. */
#ifdef __cplusplus
extern "C"
#endif
int mcl_set_client( const struct mcl_client *client );

#endif
