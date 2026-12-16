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
bool lowerAtomics(llvm::Module &, std::string &why);
void defineConversions(llvm::Module &m); // before optimizing
bool lowerIntrinsics(llvm::Module &, bool fast_math, std::string &why);
void guardPrivateReads(llvm::Function &);

// Declares an AIR function: `pure` ones neither touch memory nor depend on other threads.
llvm::FunctionCallee airFunction(llvm::Module &, const llvm::Twine &name, llvm::Type *ret, llvm::ArrayRef<llvm::Type *> args, bool pure);

} // namespace mcl
