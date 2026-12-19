cmake_minimum_required(VERSION 3.25)
project(MetalCL VERSION 1.4.0 LANGUAGES C CXX OBJCXX ASM)

# One architecture per build directory: -DCMAKE_OSX_ARCHITECTURES=arm64 or x86_64, with
# -DMETALCL_LLVM pointing at LLVM and Clang 23 for that architecture. scripts/build.sh
# builds both and joins them.
set(METALCL_LLVM "" CACHE PATH "LLVM, Clang and SPIRV-LLVM-Translator 23 for the target architecture")
set(METALCL_LLVM_TOOLS "${METALCL_LLVM}" CACHE PATH "The same for this machine, to build the kernel library")
option(METALCL_TESTS "Build the tests" ON)

# -DCMAKE_SYSTEM_NAME=iOS builds the iOS core (docs/ios.md): the two libraries as frameworks, as an iOS app
# carries them, without the parts that only a Mac has.
if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
  set(METALCL_IOS ON)
  set(METALCL_TESTS OFF CACHE BOOL "" FORCE)
  if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET 17.0)
  endif()
else()
  set(METALCL_IOS OFF)
endif()
if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(CMAKE_OSX_DEPLOYMENT_TARGET 15.0)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_OBJCXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(LLVM REQUIRED CONFIG PATHS ${METALCL_LLVM}/lib/cmake/llvm NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
find_package(Clang REQUIRED CONFIG PATHS ${METALCL_LLVM}/lib/cmake/clang NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)

if(NOT LLVM_VERSION_MAJOR EQUAL 23)
  message(FATAL_ERROR "MetalCL needs LLVM 23 (found ${LLVM_PACKAGE_VERSION}): earlier ones do not know OpenCL C 3.1")
endif()

set(CORE ${CMAKE_SOURCE_DIR}/src/core)
set(GEN ${CMAKE_BINARY_DIR}/gen)
file(MAKE_DIRECTORY ${GEN})

# --- Kernel library ---------------------------------------------------------------------
file(GLOB_RECURSE KERNELLIB_SOURCES CONFIGURE_DEPENDS ${CORE}/kernellib/* vendor/libclc/*.cl vendor/libclc/*.inc vendor/libclc/*.h)
add_custom_command(
  OUTPUT ${GEN}/kernellib.bc
  COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tools/gen/build_kernellib.py --llvm ${METALCL_LLVM_TOOLS} --out ${GEN}/kernellib.bc
  DEPENDS ${KERNELLIB_SOURCES} tools/gen/build_kernellib.py tools/gen/gen_kernellib.py
  COMMENT "Building the kernel library" VERBATIM)

file(WRITE ${GEN}/embed.S.in "
.const
.globl _mcl_kernel_library, _mcl_kernel_library_size, _mcl_opencl_c_base_h, _mcl_opencl_c_base_h_size
.private_extern _mcl_kernel_library, _mcl_kernel_library_size, _mcl_opencl_c_base_h, _mcl_opencl_c_base_h_size
.p2align 4
_mcl_kernel_library: .incbin \"${GEN}/kernellib.bc\"
1: .p2align 2
_mcl_kernel_library_size: .long 1b - _mcl_kernel_library
_mcl_opencl_c_base_h: .incbin \"${METALCL_LLVM}/lib/clang/23/include/opencl-c-base.h\"
2: .byte 0
.p2align 2
_mcl_opencl_c_base_h_size: .long 2b - _mcl_opencl_c_base_h
")
configure_file(${GEN}/embed.S.in ${GEN}/embed.S COPYONLY)
set_source_files_properties(${GEN}/embed.S PROPERTIES OBJECT_DEPENDS ${GEN}/kernellib.bc)

# --- Compiler library -------------------------------------------------------------------
set(LLDG vendor/llvm-downgrade)
add_library(downgrade OBJECT
  ${LLDG}/src/BitcodeWriter140.cpp ${LLDG}/src/ModuleRewriter140.cpp ${LLDG}/src/ValueEnumerator140.cpp
  ${LLDG}/src/HostLowering.cpp ${LLDG}/src/PointerRewriter.cpp ${LLDG}/common/legacy_opts.cpp)
target_include_directories(downgrade BEFORE PUBLIC ${LLDG}/include ${LLDG}/common ${LLDG}/src)
target_compile_options(downgrade PRIVATE -include ${CMAKE_SOURCE_DIR}/${LLDG}/common/LegacyOpts.h -w)

add_library(MetalCLCompiler SHARED
  ${CORE}/compiler/compiler.cc ${CORE}/compiler/options.cc ${CORE}/compiler/frontend.cc ${CORE}/compiler/air_lower.cc
  ${CORE}/compiler/air_ops.cc ${CORE}/compiler/generic.cc ${CORE}/compiler/matrix.cc ${CORE}/compiler/spirv.cc ${CORE}/compiler/fp64.cc ${CORE}/compiler/metallib.cc ${GEN}/embed.S)
set_source_files_properties(${CORE}/compiler/spirv.cc PROPERTIES COMPILE_OPTIONS "-I${CMAKE_SOURCE_DIR}/vendor/spirv-headers")
set_source_files_properties(${CORE}/compiler/metallib.cc PROPERTIES COMPILE_OPTIONS "-I${CMAKE_SOURCE_DIR}/${LLDG}/include;-I${CMAKE_SOURCE_DIR}/${LLDG}/common")
target_compile_definitions(MetalCLCompiler PRIVATE METALCL_VERSION="${PROJECT_VERSION}")
foreach(t downgrade MetalCLCompiler)
  target_include_directories(${t} SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS})
  target_compile_options(${t} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti -fexceptions>)
endforeach()
llvm_map_components_to_libnames(LLVM_LIBS passes linker bitreader bitwriter irreader core support ipo instcombine scalaropts transformutils analysis demangle)
target_link_libraries(MetalCLCompiler PRIVATE downgrade ${METALCL_LLVM}/lib/libLLVMSPIRVLib.a clangCodeGen clangFrontend clangBasic ${LLVM_LIBS})
target_link_options(MetalCLCompiler PRIVATE -Wl,-dead_strip -Wl,-exported_symbol,_mcl_compiler_create)
set_target_properties(MetalCLCompiler PROPERTIES INSTALL_NAME_DIR "@rpath")

# --- Runtime ----------------------------------------------------------------------------
set(RT ${CORE}/runtime)
set(RUNTIME ${RT}/api.mm ${RT}/client.mm ${RT}/device.mm ${RT}/context.mm ${RT}/queue.mm ${RT}/memory.mm ${RT}/svm.mm ${RT}/enqueue.mm ${RT}/command_buffer.mm ${RT}/image.mm ${RT}/gl_sharing.mm ${RT}/external.mm ${RT}/direct3d.mm ${RT}/program.mm ${RT}/printf.cc ${RT}/cache.cc)
add_custom_command(
  OUTPUT ${GEN}/dispatch.inc
  COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tools/gen/gen_dispatch.py ${CMAKE_SOURCE_DIR}/vendor/opencl-headers/CL/cl_icd.h ${RUNTIME} > ${GEN}/dispatch.inc
  DEPENDS tools/gen/gen_dispatch.py ${RUNTIME} VERBATIM)
add_library(MetalCL SHARED ${RUNTIME} ${GEN}/dispatch.inc)
target_include_directories(MetalCL PRIVATE ${GEN} vendor/opencl-headers vendor/spirv-headers)
target_compile_definitions(MetalCL PRIVATE METALCL_VERSION="${PROJECT_VERSION}")
target_compile_options(MetalCL PRIVATE -fobjc-arc -Wall -Wno-unguarded-availability-new -Wno-deprecated-declarations)
target_link_libraries(MetalCL PRIVATE "-framework Metal" "-framework Foundation" "-framework CoreFoundation")
if(NOT METALCL_IOS)
  target_link_libraries(MetalCL PRIVATE "-framework IOKit")
endif()
target_link_options(MetalCL PRIVATE -Wl,-dead_strip)
set_target_properties(MetalCL PROPERTIES INSTALL_NAME_DIR "@rpath")
add_dependencies(MetalCL MetalCLCompiler) # loaded at run time

if(METALCL_IOS)
  foreach(t MetalCL MetalCLCompiler)
    set_target_properties(${t} PROPERTIES FRAMEWORK TRUE MACOSX_FRAMEWORK_IDENTIFIER org.metalsharp.metalcl.${t}
      MACOSX_FRAMEWORK_SHORT_VERSION_STRING ${PROJECT_VERSION} MACOSX_FRAMEWORK_BUNDLE_VERSION ${PROJECT_VERSION}
      XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED NO)
  endforeach()
  return() # iOS has no OpenCL.framework of Apple's to stand in for, and the tests run on a Mac
endif()

# Stands in for Apple's framework: MetalCL, and the functions that only Apple has.
add_library(OpenCL SHARED src/native/apple.c)
target_include_directories(OpenCL PRIVATE vendor/opencl-headers)
target_compile_options(OpenCL PRIVATE -fvisibility=hidden -Wno-deprecated-declarations)
target_link_options(OpenCL PRIVATE -Wl,-reexport_library,$<TARGET_FILE:MetalCL>)
add_dependencies(OpenCL MetalCL)
set_target_properties(OpenCL PROPERTIES FRAMEWORK TRUE FRAMEWORK_VERSION A MACOSX_FRAMEWORK_IDENTIFIER org.metalsharp.metalcl.opencl
  MACOSX_FRAMEWORK_SHORT_VERSION_STRING ${PROJECT_VERSION} MACOSX_FRAMEWORK_BUNDLE_VERSION ${PROJECT_VERSION}
  INSTALL_NAME_DIR "@rpath" BUILD_WITH_INSTALL_RPATH TRUE INSTALL_RPATH "@loader_path/../../../../lib;@loader_path/../../../")

if(METALCL_TESTS)
  add_executable(mclc tests/host/mclc.cc)
  target_include_directories(mclc PRIVATE ${CORE}/compiler)
  target_link_libraries(mclc PRIVATE MetalCLCompiler)
endif()
