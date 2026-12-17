#!/usr/bin/env python3
"""Generates the Wine module's call layer:
  gen_wine.py --xml cl.xml --icd cl_icd.h --out DIR runtime-sources...

  params.gen.h      one parameter struct per function, the same for 32- and 64-bit programs
  pe.gen.c          the functions, for Windows programs; 32-bit ones widen arrays here
  unix.gen.c        the calls into libMetalCL.dylib
  metalcl.def, opencl.def, names.gen.h
"""
import argparse, os, re

ap = argparse.ArgumentParser()
ap.add_argument("--xml", required=True)
ap.add_argument("--icd", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("sources", nargs="+")
a = ap.parse_args()

HANDLES = {f"cl_{n}" for n in "platform_id device_id context command_queue mem program kernel event sampler command_buffer_khr mutable_command_khr semaphore_khr".split()}
# How many elements the arrays hold.
COUNT = {"event_wait_list": "num_events_in_wait_list", "event_list": "num_events", "device_list": "num_devices", "devices": "num_devices",
         "mem_objects": "num_mem_objects", "mem_list": "num_mem_objects", "input_headers": "num_input_headers",
         "header_include_names": "num_input_headers", "input_programs": "num_input_programs", "strings": "count", "lengths": "count",
         "binaries": "num_devices", "svm_pointers": "num_svm_pointers", "sizes": "num_svm_pointers",
         "args_mem_loc": "0", "args_mem_list": "0", "queues": "num_queues", "sema_objects": "num_sema_objects"}
OUT_COUNT = {"platforms": "num_entries", "devices": "num_entries", "kernels": "num_kernels", "out_devices": "num_devices",
             "suggested_local_work_size": "work_dim"}
INFO = {  # queries whose results are pointer-sized
    "clGetPlatformInfo": "",
    "clGetDeviceInfo": "MAX_WORK_GROUP_SIZE MAX_WORK_ITEM_SIZES IMAGE2D_MAX_WIDTH IMAGE2D_MAX_HEIGHT IMAGE3D_MAX_WIDTH IMAGE3D_MAX_HEIGHT "
                       "IMAGE3D_MAX_DEPTH MAX_PARAMETER_SIZE PROFILING_TIMER_RESOLUTION PLATFORM PARENT_DEVICE PARTITION_PROPERTIES "
                       "PARTITION_TYPE IMAGE_MAX_BUFFER_SIZE IMAGE_MAX_ARRAY_SIZE PRINTF_BUFFER_SIZE MAX_GLOBAL_VARIABLE_SIZE "
                       "GLOBAL_VARIABLE_PREFERRED_TOTAL_SIZE PREFERRED_WORK_GROUP_SIZE_MULTIPLE "
                       "SPIRV_EXTENDED_INSTRUCTION_SETS SPIRV_EXTENSIONS",
    "clGetContextInfo": "DEVICES PROPERTIES",
    "clGetCommandQueueInfo": "CONTEXT DEVICE DEVICE_DEFAULT",
    "clGetMemObjectInfo": "SIZE HOST_PTR CONTEXT ASSOCIATED_MEMOBJECT OFFSET D3D10_RESOURCE_KHR D3D11_RESOURCE_KHR",
    "clGetImageInfo": "ELEMENT_SIZE ROW_PITCH SLICE_PITCH WIDTH HEIGHT DEPTH ARRAY_SIZE BUFFER",
    "clGetPipeInfo": "",
    "clGetSamplerInfo": "CONTEXT",
    "clGetProgramInfo": "CONTEXT DEVICES BINARY_SIZES BINARIES NUM_KERNELS",
    "clGetProgramBuildInfo": "BUILD_GLOBAL_VARIABLE_TOTAL_SIZE",
    "clGetKernelInfo": "CONTEXT PROGRAM",
    "clGetKernelArgInfo": "",
    "clGetKernelWorkGroupInfo": "WORK_GROUP_SIZE COMPILE_WORK_GROUP_SIZE PREFERRED_WORK_GROUP_SIZE_MULTIPLE GLOBAL_WORK_SIZE",
    "clGetKernelSubGroupInfo": "ALL",
    "clGetEventInfo": "COMMAND_QUEUE CONTEXT",
    "clGetEventProfilingInfo": "",
    "clGetCommandBufferInfo": "QUEUES_KHR CONTEXT_KHR",
    "clGetDeviceCooperativeMatrixInfo": "",
    "clGetSemaphoreInfo": "CONTEXT_KHR DEVICE_HANDLE_LIST_KHR",
    "clGetGLTextureInfo": "",
    "clGetGLContextInfo": "ALL",
}
PREFIX = {"clGetDeviceInfo": "DEVICE", "clGetContextInfo": "CONTEXT", "clGetCommandQueueInfo": "QUEUE", "clGetMemObjectInfo": "MEM",
          "clGetImageInfo": "IMAGE", "clGetSamplerInfo": "SAMPLER", "clGetProgramInfo": "PROGRAM", "clGetProgramBuildInfo": "PROGRAM",
          "clGetKernelInfo": "KERNEL", "clGetKernelWorkGroupInfo": "KERNEL", "clGetEventInfo": "EVENT",
          "clGetCommandBufferInfoKHR": "COMMAND_BUFFER", "clGetSemaphoreInfoKHR": "SEMAPHORE"}
CALLBACK = {"clCreateContext": "context_error", "clCreateContextFromType": "context_error", "clBuildProgram": "program", "clCompileProgram": "program",
            "clLinkProgram": "program", "clSetEventCallback": "event", "clSetMemObjectDestructorCallback": "object",
            "clSetContextDestructorCallback": "object", "clSetProgramReleaseCallback": "object", "clEnqueueSVMFree": "svm_free"}
PATHS = {"clBuildProgram", "clCompileProgram"}  # their options can name directories
# These look at OpenGL objects: the calls that WineMetalGL has put together for later run first.
USES_GL = {"clCreateFromGLBuffer", "clCreateFromGLTexture", "clCreateFromGLTexture2D", "clCreateFromGLTexture3D",
           "clCreateFromGLRenderbuffer", "clEnqueueAcquireGLObjects", "clEnqueueReleaseGLObjects"}
HAND_WRITTEN = {"clGetExtensionFunctionAddress", "clGetExtensionFunctionAddressForPlatform"}
DIRECT3D = {f"cl{n}KHR" for v in ("D3D10", "D3D11") for n in (f"GetDeviceIDsFrom{v}", f"CreateFrom{v}Buffer", f"CreateFrom{v}Texture2D",
            f"CreateFrom{v}Texture3D", f"EnqueueAcquire{v}Objects", f"EnqueueRelease{v}Objects")}  # direct3d.c
# The generated function is core_*, and a hand-written one calls it.
WRAPPED = {"clReleaseMemObject"}
PRIVATE = {"clHandOverDirect3DObjectsMCL": ("cl_int", [("command_queue", "cl_command_queue", None), ("command_type", "cl_command_type", None),
    ("finish", "cl_bool", None), ("num_objects", "cl_uint", None), ("mem_objects", "const cl_mem*", None),
    ("num_events_in_wait_list", "cl_uint", None), ("event_wait_list", "const cl_event*", None), ("event", "cl_event*", None)])}

src = "".join(open(f).read() for f in a.sources)
have = set(re.findall(r"CL_API_CALL (cl[A-Z]\w+)\(", src))

xml = open(a.xml).read()
funcs = {}
for m in re.finditer(r"<command\b[^>]*>(.*?)</command>", xml, re.S):
    body = m.group(1)
    p = re.search(r"<proto>(.*?)</proto>", body, re.S)
    if not p:
        continue
    name = re.search(r"<name>(\w+)</name>", p.group(1)).group(1)
    ret = re.sub(r"<[^>]+>", "", p.group(1)).replace(name, "").strip()
    params = []
    for q in re.findall(r"<param>(.*?)</param>", body, re.S):
        n = re.search(r"<name>(\w+)</name>", q).group(1)
        if "CL_CALLBACK" in q:
            params.append((n, "callback", re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", q))))
            continue
        arr = re.search(r"</name>\s*\[\]", q) is not None
        t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", re.sub(r"<name>.*", "", q, flags=re.S))).strip()
        params.append((n, t + ("*" if arr else ""), None))
    funcs[name] = (ret, params)
funcs.update(PRIVATE)
names = sorted(n for n in have if n in funcs and n not in HAND_WRITTEN)
missing = sorted(have - set(funcs) - HAND_WRITTEN)
assert not missing, f"not in cl.xml: {missing}"


def decl(n, t, cb):
    if t == "callback":
        return cb
    return f"{t} {n}"


os.makedirs(a.out, exist_ok=True)
note = "/* Generated by tools/gen/gen_wine.py. */\n"
H, P, U = [note], [note, '#include "metalcl_pe.h"\n'], [note, '#include "metalcl_unix.h"\n']

H.append("enum mcl_call\n{\n    call_init,\n    call_wait_callback,\n    call_take_output,\n" + "".join(f"    call_{n},\n" for n in names) + "    call_count\n};\n")
for n in names:
    ret, params = funcs[n]
    H.append(f"struct {n}_params\n{{\n" + "".join(f"    UINT64 {p[0]};\n" for p in params) + "    UINT64 ret;\n" + ("    UINT64 host_options;\n" if n in PATHS else "") + "};\n")

for n in names:
    ret, params = funcs[n]
    info = INFO.get(n.removesuffix("KHR"))
    before, after = [], []
    for p, t, cb in params:
        base = t.replace("const ", "").replace("*", "").strip()
        const, stars = t.startswith("const "), t.count("*")
        if t == "callback":
            if n in CALLBACK:
                before.append(f"    if ({p}) mcl_start_callbacks();")
            before.append(f"    p.{p} = (ULONG_PTR){p};")
        elif not stars:
            before.append(f"    p.{p} = {'(ULONG_PTR)' if base in HANDLES else '(UINT64)'}{p};")
        elif base in ("cl_context_properties", "cl_device_partition_property"):
            before.append(f"    p.{p} = WIDEN_LIST( {p} );")
        elif base == "cl_image_desc":
            before.append(f"    p.{p} = WIDEN_IMAGE_DESC( {p} );")
        elif n == "clCreateSubBuffer" and p == "buffer_create_info":
            before.append(f"    p.{p} = WIDEN_REGION( {p}, buffer_create_type );")
        elif info is not None and p in ("param_value", "param_value_size_ret"):
            pass
        elif n.startswith("clGetKernelSubGroupInfo") and p == "input_value":
            before.append(f"    p.{p} = WIDEN( {p}, input_value_size / sizeof(size_t) );")
            before.append(f"    p.input_value_size = INFO_SIZE( input_value_size );")
        elif (base in HANDLES or base == "size_t") and (const or p == "queues") or stars == 2:
            count = ("num_devices" if n == "clCreateProgramWithBinary" else "num_objects" if p == "mem_objects" and any(x[0] == "num_objects" for x in params) else COUNT.get(p)) or ("work_dim" if "work" in p else "3" if re.search("origin|region", p) else None)
            assert count, (n, p, t)
            before.append(f"    p.{p} = WIDEN( {p}, {count} );")
        elif base in HANDLES or base == "size_t":
            count = OUT_COUNT.get(p, "1")
            before.append(f"    p.{p} = RESULT( {p}, {count} );")
            after.append(f"    NARROW( {p}, p.{p}, {count} );")
        else:
            before.append(f"    p.{p} = (ULONG_PTR){p};")
    sig = f"{ret} CL_API_CALL {'core_' if n in WRAPPED else ''}{n}( {', '.join(decl(*p) for p in params) or 'void'} )"
    P.append(f"{sig}\n{{\n    struct {n}_params p;\n    SCRATCH;\n")
    if n in USES_GL:
        P.append("    mcl_flush_gl();")
    P += before
    if n in PATHS:
        P.append("    char *host_options = mcl_host_options( options );\n    p.host_options = (ULONG_PTR)host_options;")
        after.append("    free( host_options );")
    if n == "clEnqueueSVMFree":
        P.append("    if (pfn_free_func) p.user_data = mcl_svm_free_record( pfn_free_func, user_data, num_svm_pointers, svm_pointers );")
    if info is not None:
        if info == "ALL":
            wide = "TRUE"
        elif info:
            wide = " || ".join(f"param_name == CL_{PREFIX[n]}_{x}" for x in info.split())
            wide = wide.replace("CL_PROGRAM_BUILD_GLOBAL", "CL_PROGRAM_BUILD_GLOBAL")
        else:
            wide = "FALSE"
        first = params[0][0]
        P.append(f"    INFO( {wide}, {'TRUE' if n == 'clGetProgramInfo' else 'FALSE'} );")
    P.append(f"    if (mcl_call( call_{n}, &p )) p.ret = {'(UINT64)CL_OUT_OF_HOST_MEMORY' if ret == 'cl_int' else '0'};")
    if info is not None:
        P.append("    INFO_DONE;")
    P += after
    P.append("    DONE;")
    if ret != "void":
        P.append(f"    return ({ret}){'(ULONG_PTR)' if ret != 'cl_int' else ''}p.ret;")
    P.append("}\n")

    # unix
    args, cbname = [], None
    for p, t, cb in params:
        if t == "callback":
            if n in CALLBACK:
                cbname = p
                args.append(f"p->{p} ? {'(void *)' if CALLBACK[n] == 'object' else ''}mcl_{CALLBACK[n]}_callback : NULL")
            else:
                args.append(f"(void *)(uintptr_t)p->{p}")
        elif p == "user_data" and cbname:
            args.append("record")
        else:
            args.append(f"({t}){'(uintptr_t)' if '*' in t or t in HANDLES else ''}p->{p}")
    U.append(f"static NTSTATUS unix_{n}( void *args )\n{{\n    struct {n}_params *p = args;")
    if cbname:
        U.append(f"    void *record = p->{cbname} ? mcl_callback_record( p->{cbname}, p->user_data ) : (void *)(uintptr_t)p->user_data;")
    if n in PATHS:
        U.append("    mcl_build_options = (const char *)(uintptr_t)p->host_options;")
    call = f"{n}( {', '.join(args)} )".replace("(  )", "()")
    if ret == "void":
        U.append(f"    {call};\n    p->ret = 0;")
    else:
        U.append(f"    p->ret = (UINT64){'(uintptr_t)' if ret != 'cl_int' else ''}{call};")
    if cbname:
        failed = "p->ret != 0" if ret == "cl_int" else "!p->ret"
        U.append(f"    if (p->{cbname} && ({failed})) free( record );")
    if n in PATHS:
        U.append("    mcl_build_options = NULL;")
    U.append("    return mcl_status();\n}\n")

U.append("#define FUNCS \\\n    mcl_unix_init, \\\n    mcl_unix_wait_callback, \\\n    mcl_unix_take_output, \\\n" + " \\\n".join(f"    unix_{n}," for n in names) + "\n")
U.append("""/* 32-bit programs' calls have the same parameters: their side converts. */
const unixlib_entry_t __wine_unix_call_funcs[] = { FUNCS };
const unixlib_entry_t __wine_unix_call_wow64_funcs[] = { FUNCS };
""")

icd = open(a.icd).read()
body = icd[icd.index("typedef struct _cl_icd_dispatch {"):icd.index("} cl_icd_dispatch;")]
body = re.sub(r"#else.*?#endif", "#endif", body, flags=re.S)
table = [x for x in re.findall(r"\*?\s*(cl\w+);", body) if not x.endswith("_icd2_tag")]
known = set(names) | HAND_WRITTEN | DIRECT3D
P.append("const void *const mcl_dispatch[] =\n{\n" + "".join(f"    {x if x in known else 'NULL'}, /* {x} */\n" if x not in known else f"    {x},\n" for x in table) + "};\n")
ext = [n for n in names if n.endswith("KHR") or "GL" in n] + sorted(DIRECT3D)
P.append("const struct mcl_extension mcl_extensions[] =\n{\n" + "".join(f'    {{ "{n}", {n} }},\n' for n in ext) + "    { NULL, NULL }\n};\n")

exports = sorted([n for n in names if not n.endswith("KHR") and n not in PRIVATE] + list(HAND_WRITTEN) + ["clIcdGetPlatformIDsKHR"])
open(os.path.join(a.out, "params.gen.h"), "w").write("\n".join(H))
open(os.path.join(a.out, "pe.gen.c"), "w").write("\n".join(P))
open(os.path.join(a.out, "unix.gen.c"), "w").write("\n".join(U))
open(os.path.join(a.out, "metalcl.def"), "w").write("LIBRARY metalcl.dll\nEXPORTS\n" + "".join(f"  {n}\n" for n in exports))
open(os.path.join(a.out, "opencl.def"), "w").write("LIBRARY OpenCL.dll\nEXPORTS\n" + "".join(f"  {n}=metalcl.{n}\n" for n in exports))
print(f"{len(names)} functions, {len(exports)} exports")
