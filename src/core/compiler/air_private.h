// Pieces of the AIR lowering.
#pragma once
#include "internal.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Demangle/Demangle.h"

namespace mcl {

// Address spaces: the same numbers in SPIR and AIR.
enum { kPrivate = 0, kDevice = 1, kConstant = 2, kThreadgroup = 3, kGeneric = 4 };

// LLVM atomics to air.atomic.*, and LLVM intrinsics to air.* functions or plain code.
bool lowerWideAtomics(llvm::Module &, std::string &why);
bool lowerAtomics(llvm::Module &, std::string &why);
void defineConversions(llvm::Module &m); // before optimizing
bool lowerIntrinsics(llvm::Module &, bool fast_math, std::string &why);
void guardPrivateReads(llvm::Function &);

// The generic address space (generic.cc): built-ins that take generic pointers, defined before
// the kernel library is linked, and what inlining leaves of generic pointers, after it.
void dispatchGeneric(llvm::Module &, llvm::function_ref<bool(llvm::StringRef)> available);
bool lowerGeneric(llvm::Module &, std::string &why);

// Double precision (fp64.cc): operations on doubles to calls of the kernel library, as it is
// linked; and what the optimizer makes of them again later, which needs no library.
bool softenDouble(llvm::Module &, std::string &why);
bool lateDouble(llvm::Module &, std::string &why);
void doublesAsBits(llvm::Module &); // after both, what is left: Metal's compiler crashes on it
bool freezesWide(const llvm::Function &); // and on this, unless the vectors are taken apart

// Declares an AIR function: `pure` ones neither touch memory nor depend on other threads.
llvm::FunctionCallee airFunction(llvm::Module &, const llvm::Twine &name, llvm::Type *ret, llvm::ArrayRef<llvm::Type *> args, bool pure);

} // namespace mcl
