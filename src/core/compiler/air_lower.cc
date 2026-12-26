// Lowers a linked spir64 module to Apple's AIR and describes its kernels.
//
// Every kernel becomes
//   void k(constant Root *root [[buffer(0)]], threadgroup uchar *local [[threadgroup(0)]], inputs...)
// and loads its arguments from the root buffer (abi.h). All calls are inlined: OpenCL has no
// recursion, and Apple's back end would inline them anyway.
#include "abi.h"
#include "air_private.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/ReplaceConstant.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Transforms/IPO/AlwaysInliner.h"
#include "llvm/Transforms/IPO/GlobalDCE.h"
#include "llvm/Transforms/IPO/StripDeadPrototypes.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/ADCE.h"
#include "llvm/Transforms/Scalar/DCE.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/GVN.h"
#include "llvm/Transforms/Scalar/InferAddressSpaces.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Scalar/Scalarizer.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/Analysis/CallGraph.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/IR/Dominators.h"
#include "llvm/Support/Regex.h"
#include <set>
#include <map>
#include <set>

using namespace llvm;

namespace mcl {
namespace {

// Kernel inputs, by the accessor the kernel library calls.
struct Input {
  const char *accessor, *air;
  bool vector;
};
const Input kInputs[] = {
    {"__mcl_global_pos", "air.thread_position_in_grid", true},
    {"__mcl_local_pos", "air.thread_position_in_threadgroup", true},
    {"__mcl_group_pos", "air.threadgroup_position_in_grid", true},
    {"__mcl_local_size", "air.threads_per_threadgroup", true},
    {"__mcl_simd_lane", "air.thread_index_in_simdgroup", false},
    {"__mcl_matrix_lane", "air.thread_index_in_simdgroup", false}, // matrix.cc: counts on 32 lanes
    {"__mcl_simd_size", "air.threads_per_simdgroup", false},
    {"__mcl_simd_id", "air.simdgroup_index_in_threadgroup", false},
    {"__mcl_simd_count", "air.simdgroups_per_threadgroup", false},
    {"__mcl_simd_enqueued_count", "air.dispatch_simdgroups_per_threadgroup", false},
};

const char kAirLayout[] =
    "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-"
    "v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32";

class Lower {
public:
  Lower(Module &m, const BuildOptions &o, Program &p, std::string &log)
      : M(m), C(m.getContext()), O(o), P(p), log(log), I32(Type::getInt32Ty(C)), I8(Type::getInt8Ty(C)) {}
  bool run();

private:
  Module &M;
  LLVMContext &C;
  const BuildOptions &O;
  Program &P;
  std::string &log;
  Type *I32, *I8;
  std::vector<Function *> kernels;
  std::vector<Function *> called; // functions that stay functions, callees first
  std::map<Function *, std::vector<const Input *>> inputs;
  std::map<GlobalVariable *, uint64_t> globals; // in the program-scope buffer

  bool fail(const Twine &msg) { return log += ("error: " + msg + "\n").str(), false; }

  std::set<std::string> enqueuers; // kernels that enqueue

  Type *plainType(Type *t);
  void replaceOpaqueTypes();
  bool blockKernels();
  void lowerHelpers();
  void dropNoUndef();
  bool checkCalls();
  void optimize();
  std::vector<Function *> worthCalling();
  bool inlineAll();
  void threadInputs();
  bool moveConstants();
  bool collectGlobals();
  bool writeConstant(Constant *c, uint64_t at);
  bool rewriteKernel(Function *f, unsigned index);
  void lowerPrintf(Function *f, Value *root);
  void describe(Function *f, KernelInfo &k);
  void metadata();
  template <class F> void passes(F add);
};

unsigned pointerSpace(Type *t) { return t->isPointerTy() ? t->getPointerAddressSpace() : ~0u; }

// --- OpenCL's opaque types -------------------------------------------------------------

// Clang gives images, samplers, events and pipes target extension types, the SPIR-V translator
// plain pointers. An image is a pointer to its descriptor, a sampler its bits as a pointer, a
// pipe its buffer (kernellib/pipe.cl), and a pipe's reservation the index of its first packet.
Type *Lower::plainType(Type *t) {
  auto *e = dyn_cast<TargetExtType>(t);
  if (!e) return t;
  StringRef n = e->getName();
  if (n == "spirv.Image") return PointerType::get(C, kDevice);
  if (n == "spirv.Sampler") return PointerType::get(C, kConstant);
  if (n == "spirv.Pipe" || n == "spirv.Queue") return PointerType::get(C, kDevice);
  if (n == "spirv.ReserveId" || n == "spirv.DeviceEvent") return Type::getInt64Ty(C);
  return PointerType::get(C, kPrivate);
}

void Lower::replaceOpaqueTypes() {
  auto mapFn = [&](FunctionType *t) {
    SmallVector<Type *, 8> ps;
    for (Type *p : t->params()) ps.push_back(plainType(p));
    return FunctionType::get(plainType(t->getReturnType()), ps, t->isVarArg());
  };
  for (Function &f : make_early_inc_range(M)) {
    if (f.isIntrinsic()) continue;
    for (Instruction &i : instructions(f)) {
      for (Use &u : i.operands())
        if (auto *k = dyn_cast<Constant>(u.get()); k && isa<TargetExtType>(k->getType())) {
          Type *t = plainType(k->getType());
          u.set(isa<PoisonValue>(k) ? PoisonValue::get(t) : Constant::getNullValue(t));
        }
      if (isa<TargetExtType>(i.getType())) i.mutateType(plainType(i.getType()));
      if (auto *a = dyn_cast<AllocaInst>(&i)) a->setAllocatedType(plainType(a->getAllocatedType()));
      if (auto *cb = dyn_cast<CallBase>(&i)) cb->mutateFunctionType(mapFn(cb->getFunctionType()));
    }
    FunctionType *nt = mapFn(f.getFunctionType());
    if (nt == f.getFunctionType()) continue;
    Function *n = Function::Create(nt, f.getLinkage(), f.getAddressSpace(), "", &M);
    n->copyAttributesFrom(&f);
    n->copyMetadata(&f, 0);
    n->takeName(&f);
    n->splice(n->begin(), &f);
    for (auto [from, to] : zip(f.args(), n->args())) {
      from.mutateType(to.getType());
      from.replaceAllUsesWith(&to);
      to.takeName(&from);
    }
    f.replaceAllUsesWith(n);
    f.eraseFromParent();
  }
}

// --- Blocks, for enqueue_kernel --------------------------------------------------------

// Clang makes a kernel of each block that is enqueued, which takes the block's literal (its
// captures) through a generic pointer, then its __local pointers. Here they take a global
// pointer, to the copy that the runtime makes of the literal, and enqueue_kernel takes the
// kernel's number among them. The functions that blocks call (literals hold their addresses,
// which nothing uses) are only called.
bool Lower::blockKernels() {
  static const Regex block("_block_invoke(_[0-9]+)?_kernel$"), invoke("_block_invoke(_[0-9]+)?$");
  std::vector<Function *> bks;
  for (Function &f : M)
    if (!f.isDeclaration() && f.getCallingConv() == CallingConv::SPIR_KERNEL && block.match(f.getName())) bks.push_back(&f);
  llvm::sort(bks, [](Function *a, Function *b) { return a->getName() < b->getName(); });
  Type *I64 = Type::getInt64Ty(C);
  for (unsigned id = 0; id < bks.size(); id++) {
    Function *f = bks[id];
    P.block_kernels.push_back(f->getName().str());
    for (User *u : make_early_inc_range(f->users())) {
      if (auto *call = dyn_cast<CallBase>(u); call && call->getCalledOperand() == f) continue;
      // A constant cast from Clang, an instruction from the SPIR-V reader.
      if (auto *k = dyn_cast<Constant>(u); k && k->getType()->isPointerTy()) k->replaceAllUsesWith(ConstantExpr::getIntToPtr(ConstantInt::get(I64, id), k->getType()));
      else if (auto *c = dyn_cast<CastInst>(u); c && c->getType()->isPointerTy()) {
        c->replaceAllUsesWith(ConstantExpr::getIntToPtr(ConstantInt::get(I64, id), c->getType()));
        c->eraseFromParent();
      }
    }
    if (f->arg_size() == 0 || pointerSpace(f->getArg(0)->getType()) != kGeneric) continue;
    SmallVector<Type *, 8> params;
    for (Argument &a : f->args()) params.push_back(a.getType());
    params[0] = PointerType::get(C, kDevice);
    Function *n = Function::Create(FunctionType::get(f->getReturnType(), params, false), f->getLinkage(), f->getAddressSpace(), "", &M);
    n->copyAttributesFrom(f);
    n->copyMetadata(f, 0);
    n->takeName(f);
    n->splice(n->begin(), f);
    IRBuilder<> b(&*n->getEntryBlock().getFirstInsertionPt());
    f->getArg(0)->replaceAllUsesWith(b.CreateAddrSpaceCast(n->getArg(0), f->getArg(0)->getType()));
    for (unsigned i = 1; i < f->arg_size(); i++) f->getArg(i)->replaceAllUsesWith(n->getArg(i));
    f->replaceAllUsesWith(n);
    f->eraseFromParent();
  }
  for (Function &f : M) {
    if (!invoke.match(f.getName())) continue;
    for (User *u : make_early_inc_range(f.users())) {
      if (auto *call = dyn_cast<CallBase>(u); call && call->getCalledOperand() == &f) continue;
      if (auto *k = dyn_cast<Constant>(u); k && k->getType()->isPointerTy()) k->replaceAllUsesWith(Constant::getNullValue(k->getType()));
      else if (isa<Instruction>(u)) u->replaceUsesOfWith(&f, Constant::getNullValue(f.getType()));
    }
  }
  // The kernels that enqueue, through however many calls.
  static const char *const enqueue[] = {"__enqueue_kernel_basic", "__enqueue_kernel_basic_events", "__enqueue_kernel_varargs",
                                        "__enqueue_kernel_events_varargs", "_Z14enqueue_marker9ocl_queuejPU3AS4K12ocl_clkeventPU3AS4S0_",
                                        "_Z14enqueue_marker9ocl_queuejPK12ocl_clkeventPS0_"};
  SmallVector<Function *, 16> work;
  SmallPtrSet<Function *, 16> seen;
  for (const char *name : enqueue)
    if (Function *f = M.getFunction(name)) work.push_back(f);
  while (!work.empty()) {
    Function *f = work.pop_back_val();
    if (!seen.insert(f).second) continue;
    if (f->getCallingConv() == CallingConv::SPIR_KERNEL) enqueuers.insert(f->getName().str());
    for (User *u : f->users())
      if (auto *call = dyn_cast<CallBase>(u)) work.push_back(call->getFunction());
  }
  return true;
}

void Lower::lowerHelpers() {
  for (Function &f : make_early_inc_range(M)) {
    StringRef n = f.getName();
    bool sampler = n == "__mcl_sampler", literal = n == "__translate_sampler_initializer";
    bool image = n.starts_with("__mcl_image.");
    bool canon = f.getIntrinsicID() == Intrinsic::canonicalize;
    if (!sampler && !literal && !image && !canon) continue;
    for (User *u : make_early_inc_range(f.users())) {
      auto *c = cast<CallInst>(u);
      IRBuilder<> b(c);
      Value *x = c->getArgOperand(0), *r = x;
      if (sampler) r = b.CreateTrunc(b.CreatePtrToInt(x, b.getInt64Ty()), I32);
      if (image) r = b.CreateIntToPtr(b.CreatePtrToInt(x, b.getInt64Ty()), c->getType()); // in constant memory
      if (literal) r = b.CreateIntToPtr(b.CreateZExt(x, b.getInt64Ty()), c->getType());
      // Where the GPU flushes single-precision denormals, canonicalize is a flush. Doing it
      // here, on the bits, lets the kernel library's "are denormals zero" test fold.
      if (canon && !O.denormals && x->getType()->getScalarType()->isFloatTy()) {
        Type *it = x->getType()->getWithNewType(I32);
        Value *bits = b.CreateBitCast(x, it);
        Value *sub = b.CreateICmpEQ(b.CreateAnd(bits, ConstantInt::get(it, 0x7f800000)), Constant::getNullValue(it));
        r = b.CreateBitCast(b.CreateSelect(sub, b.CreateAnd(bits, ConstantInt::get(it, 0x80000000)), bits), x->getType());
      }
      c->replaceAllUsesWith(r);
      c->eraseFromParent();
    }
    if (f.use_empty()) f.eraseFromParent();
  }
}

// --- Optimization ----------------------------------------------------------------------

template <class F> void Lower::passes(F add) {
  PipelineTuningOptions tune;
  // Vectors wider than four, and unrolling, are the GPU compiler's business.
  tune.LoopVectorization = tune.SLPVectorization = tune.LoopUnrolling = tune.LoopInterleaving = false;
  PassBuilder pb(nullptr, tune);
  LoopAnalysisManager lam;
  FunctionAnalysisManager fam;
  CGSCCAnalysisManager cgam;
  ModuleAnalysisManager mam;
  // No C library: keep LLVM from recognizing or creating calls to one.
  TargetLibraryInfoImpl tli(M.getTargetTriple());
  tli.disableAllFunctions();
  fam.registerPass([&] { return TargetLibraryAnalysis(tli); });
  pb.registerModuleAnalyses(mam);
  pb.registerCGSCCAnalyses(cgam);
  pb.registerFunctionAnalyses(fam);
  pb.registerLoopAnalyses(lam);
  pb.crossRegisterProxies(lam, fam, cgam, mam);
  ModulePassManager mpm;
  add(pb, mpm);
  mpm.run(M, mam);
}

// LLVM makes nested loops of a loop with several back edges (LoopSimplify). Lanes that
// leave the inner loop then wait for the others, which a loop with "continue" in it did not
// ask for: LuxMark's ray traversal took 2.8 times as long. One back edge prevents it, and a
// convergent call there keeps it; dropLatchMarks() removes the calls again.
const char kLatch[] = "mcl.latch";

void joinBackEdges(Function &f) {
  DominatorTree dt(f);
  LoopInfo li(dt);
  for (Loop *l : li.getLoopsInPreorder()) {
    SmallVector<BasicBlock *, 8> latches;
    l->getLoopLatches(latches);
    BasicBlock *b = latches.size() == 1 ? latches[0] : nullptr;
    if (b) { // which will not last if several blocks lead to it and it does nothing
      if (!b->hasNPredecessorsOrMore(2) || any_of(*b, [](Instruction &i) {
            return !i.isTerminator() && !isa<PHINode, LoadInst, StoreInst>(i) && !i.isLifetimeStartOrEnd() && !i.isDebugOrPseudoInst();
          })) continue;
    } else {
      b = SplitBlockPredecessors(l->getHeader(), latches, ".latch", &dt, &li);
    }
    Module &m = *f.getParent();
    auto *mark = cast<Function>(m.getOrInsertFunction(kLatch, Type::getVoidTy(m.getContext())).getCallee());
    mark->setConvergent();
    mark->setDoesNotThrow();
    mark->setWillReturn();
    mark->setOnlyAccessesInaccessibleMemory();
    CallInst::Create(mark, "", b->getTerminator()->getIterator())->setConvergent();
  }
}

void dropLatchMarks(Module &m) {
  Function *f = m.getFunction(kLatch);
  if (!f) return;
  for (User *u : make_early_inc_range(f->users())) cast<Instruction>(u)->eraseFromParent();
  f->eraseFromParent();
}

// Short loops over private arrays are worth unrolling far beyond LLVM's usual limit: the
// arrays then become registers. LLVM's GPU back ends do the same.
struct UnrollPrivateLoops : PassInfoMixin<UnrollPrivateLoops> {
  PreservedAnalyses run(Loop &l, LoopAnalysisManager &, LoopStandardAnalysisResults &r, LPMUpdater &) {
    constexpr unsigned kMostTrips = 64, kMostInstructions = 2700;
    unsigned trips = r.SE.getSmallConstantTripCount(&l), size = 0;
    if (!trips || trips > kMostTrips || !l.isInnermost() || hasUnrollTransformation(&l) != TM_Unspecified) return PreservedAnalyses::all();
    bool indexes = false;
    for (BasicBlock *b : l.blocks())
      for (Instruction &i : *b) {
        size++;
        auto *g = dyn_cast<GetElementPtrInst>(&i);
        if (!g || g->getAddressSpace() != kPrivate || !isa<AllocaInst>(getUnderlyingObject(g))) continue;
        indexes |= any_of(g->indices(), [&](Value *v) { return !l.isLoopInvariant(v) && r.SE.isSCEVable(v->getType()) && isa<SCEVAddRecExpr>(r.SE.getSCEV(v)); });
      }
    if (indexes && size * trips <= kMostInstructions) addStringMetadataToLoop(&l, "llvm.loop.unroll.full", 1);
    return PreservedAnalyses::all();
  }
};

void Lower::optimize() {
  if (!O.opt_disable)
    for (Function &f : M)
      if (!f.isDeclaration()) joinBackEdges(f);
  for (Function &f : M) {
    f.removeFnAttr(Attribute::OptimizeNone);
    f.removeFnAttr(Attribute::NoInline);
    for (User *u : f.users())
      if (auto *c = dyn_cast<CallBase>(u)) c->removeFnAttr(Attribute::NoInline);
    if (f.isDeclaration() || f.getCallingConv() == CallingConv::SPIR_KERNEL) continue;
    f.setLinkage(GlobalValue::InternalLinkage);
  }
  for (GlobalVariable &g : M.globals())
    if (!g.isDeclaration()) g.setLinkage(GlobalValue::InternalLinkage);
  passes([&](PassBuilder &pb, ModulePassManager &mpm) {
    pb.registerLateLoopOptimizationsEPCallback([](LoopPassManager &lpm, OptimizationLevel) { lpm.addPass(UnrollPrivateLoops()); });
    mpm.addPass(AlwaysInlinerPass());
    if (!O.opt_disable) mpm.addPass(pb.buildPerModuleDefaultPipeline(OptimizationLevel::O2));
  });
}

// Inlining everything is best for most programs, and the simplest: only kernels have inputs.
// But a program with many layers can grow a thousandfold. Where a kernel would get too large,
// large functions with several callers are called. Returns them with callees first.
std::vector<Function *> Lower::worthCalling() {
  uint64_t kernel_limit = 20000, worth_a_call = 200; // instructions
  unsigned callers = 2;
  if (getenv("METALCL_CALLS")) kernel_limit = worth_a_call = callers = 0; // for tests: call what can be called
  std::map<Function *, uint64_t> size;
  std::map<Function *, unsigned> sites;
  std::vector<Function *> order;
  std::set<Function *> no;
  CallGraph cg(M);
  for (auto scc = scc_begin(&cg); !scc.isAtEnd(); ++scc)
    for (CallGraphNode *node : *scc) {
      Function *f = node->getFunction();
      if (!f || f->isDeclaration()) continue;
      order.push_back(f);
      if (scc.hasCycle() || f->hasAddressTaken() || f->isVarArg()) no.insert(f);
      for (Argument &a : f->args())
        if (pointerSpace(a.getType()) == kGeneric) no.insert(f);
      if (pointerSpace(f->getReturnType()) == kGeneric) no.insert(f);
      uint64_t &n = size[f];
      for (Instruction &i : instructions(*f)) {
        n++;
        auto *c = dyn_cast<CallInst>(&i);
        Function *g = c ? c->getCalledFunction() : nullptr;
        if (!g) continue;
        sites[g]++;
        if (g->getName() == "printf") no.insert(f);
        if (!g->isDeclaration()) n += size[g];
      }
    }
  // A variable in local memory is the kernel's.
  for (GlobalVariable &g : M.globals())
    if (g.getAddressSpace() == kThreadgroup) {
      SmallVector<User *, 8> work(g.users());
      while (!work.empty()) {
        User *u = work.pop_back_val();
        if (auto *i = dyn_cast<Instruction>(u)) no.insert(i->getFunction());
        else work.append(u->user_begin(), u->user_end());
      }
    }
  bool large = any_of(order, [&](Function *f) { return f->getCallingConv() == CallingConv::SPIR_KERNEL && size[f] > kernel_limit; });
  std::vector<Function *> r;
  if (!large) return r;
  for (Function *f : order) {
    uint64_t n = 0;
    for (Instruction &i : instructions(*f)) {
      n++;
      auto *c = dyn_cast<CallInst>(&i);
      if (Function *g = c ? c->getCalledFunction() : nullptr; g && !g->isDeclaration()) {
        n += size[g];
        if (no.count(g) && !is_contained(r, g)) no.insert(f); // it will be part of this one
      }
    }
    size[f] = n;
    if (f->getCallingConv() == CallingConv::SPIR_KERNEL || no.count(f) || n < worth_a_call || sites[f] < callers) continue;
    r.push_back(f);
    size[f] = 1;
  }
  return r;
}

// Gives the called functions what only a kernel has: the root pointer and the inputs.
void Lower::threadInputs() {
  SmallVector<std::string, 12> names{"__mcl_root"};
  for (const Input &in : kInputs) names.push_back(in.accessor);
  for (Function *&f : called) {
    IRBuilder<> b(&*f->getEntryBlock().getFirstInsertionPt());
    // A structure passed by value becomes a pointer to copy from.
    for (Argument &a : f->args()) {
      if (!a.hasByValAttr()) continue;
      Type *t = a.getParamByValType();
      auto *copy = b.CreateAlloca(t);
      copy->setAlignment(a.getParamAlign().valueOrOne());
      a.replaceAllUsesWith(copy);
      b.CreateMemCpy(copy, copy->getAlign(), &a, copy->getAlign(), M.getDataLayout().getTypeAllocSize(t));
    }
    SmallVector<std::pair<Function *, SmallVector<CallInst *, 8>>, 4> uses;
    bool hides = any_of(instructions(*f), [](Instruction &i) { // see hide()
      auto *c = dyn_cast<CallInst>(&i);
      return c && c->getCalledFunction() && c->getCalledFunction()->getName().starts_with("mcl.");
    });
    for (auto &name : names) {
      Function *a = M.getFunction(name);
      if (!a && hides && name == "__mcl_root") a = Function::Create(FunctionType::get(PointerType::get(C, kConstant), false), GlobalValue::ExternalLinkage, name, M);
      if (!a) continue;
      SmallVector<CallInst *, 8> calls;
      for (User *u : a->users())
        if (auto *c = cast<CallInst>(u); c->getFunction() == f) calls.push_back(c);
      if (!calls.empty() || (hides && name == "__mcl_root")) uses.push_back({a, calls});
    }
    SmallVector<Type *, 12> params(f->getFunctionType()->params());
    for (auto &[a, calls] : uses) params.push_back(a->getReturnType());
    Function *n = Function::Create(FunctionType::get(f->getReturnType(), params, false), GlobalValue::InternalLinkage, f->getName() + ".called", M);
    n->splice(n->begin(), f);
    n->addFnAttr(Attribute::NoInline);
    n->addFnAttr(Attribute::NoUnwind);
    if (f->hasFnAttribute(Attribute::Convergent)) n->addFnAttr(Attribute::Convergent);
    unsigned own = f->arg_size();
    for (unsigned i = 0; i < own; i++) f->getArg(i)->replaceAllUsesWith(n->getArg(i));
    for (unsigned i = 0; i < uses.size(); i++) {
      if (uses[i].first->getName() == "__mcl_root") n->addFnAttr("mcl-root", std::to_string(own + i));
      for (CallInst *c : uses[i].second) c->replaceAllUsesWith(n->getArg(own + i)), c->eraseFromParent();
    }
    for (User *u : make_early_inc_range(f->users())) {
      auto *c = cast<CallInst>(u);
      b.SetInsertPoint(c);
      SmallVector<Value *, 12> args(c->args());
      for (auto &[a, calls] : uses) args.push_back(b.CreateCall(a));
      CallInst *r = b.CreateCall(n, args);
      c->replaceAllUsesWith(r);
      c->eraseFromParent();
    }
    f->eraseFromParent();
    f = n;
  }
}

bool Lower::inlineAll() {
  if (!O.opt_disable) called = worthCalling();
  for (Function &f : M) {
    if (f.isDeclaration() || f.getCallingConv() == CallingConv::SPIR_KERNEL || is_contained(called, &f)) continue;
    f.addFnAttr(Attribute::AlwaysInline);
  }
  for (Function *f : called) f->addFnAttr(Attribute::NoInline);
  passes([&](PassBuilder &, ModulePassManager &mpm) {
    mpm.addPass(AlwaysInlinerPass());
    mpm.addPass(GlobalDCEPass());
    FunctionPassManager fpm;
    fpm.addPass(SROAPass(SROAOptions::ModifyCFG));
    fpm.addPass(EarlyCSEPass(true));
    if (!O.opt_disable) {
      fpm.addPass(InstCombinePass());
      fpm.addPass(SimplifyCFGPass());
      fpm.addPass(GVNPass());
      fpm.addPass(InstCombinePass());
    }
    fpm.addPass(ADCEPass());
    fpm.addPass(SimplifyCFGPass(SimplifyCFGOptions().convertSwitchToLookupTable(!O.opt_disable)));
    mpm.addPass(createModuleToFunctionPassAdaptor(std::move(fpm)));
    mpm.addPass(GlobalDCEPass());
  });
  for (Function &f : M)
    if (!f.isDeclaration() && f.getCallingConv() != CallingConv::SPIR_KERNEL && !is_contained(called, &f))
      return fail("function '" + f.getName() + "' is recursive or called through a pointer, which OpenCL C does not allow");
  return true;
}

bool Lower::checkCalls() {
  static const StringSet<> other = {"__mcl_root", "printf"};
  std::set<std::string> missing;
  for (Function &f : M) {
    if (!f.isDeclaration() || f.use_empty() || f.isIntrinsic()) continue;
    StringRef n = f.getName();
    if (n.starts_with("air.") || n.starts_with("mcl.") || other.contains(n) || any_of(kInputs, [&](const Input &i) { return n == i.accessor; })) continue;
    missing.insert(n.str());
  }
  for (GlobalVariable &g : M.globals())
    if (g.isDeclaration() && !g.use_empty()) missing.insert(g.getName().str());
  for (auto &n : missing) fail("undefined reference to '" + demangle(n) + "'");
  return missing.empty();
}

// --- Variables -------------------------------------------------------------------------

// Constant data in the private address space (switch tables, mostly) belongs in the
// constant one.
bool Lower::moveConstants() {
  bool moved = false;
  for (GlobalVariable &g : make_early_inc_range(M.globals())) {
    if (g.getAddressSpace() != kPrivate || !g.hasInitializer()) continue;
    if (!g.isConstant()) return fail("program-scope variable '" + g.getName() + "' is in the private address space");
    auto *n = new GlobalVariable(M, g.getValueType(), true, GlobalValue::InternalLinkage, g.getInitializer(), "",
                                 nullptr, GlobalValue::NotThreadLocal, kConstant);
    n->takeName(&g);
    n->setAlignment(g.getAlign());
    g.replaceAllUsesWith(ConstantExpr::getAddrSpaceCast(n, g.getType()));
    g.eraseFromParent();
    moved = true;
  }
  // Generic pointers, where a module uses them, resolve the same way.
  passes([&](PassBuilder &, ModulePassManager &mpm) {
    FunctionPassManager fpm;
    if (moved) fpm.addPass(InferAddressSpacesPass(kPrivate));
    fpm.addPass(InferAddressSpacesPass(kGeneric));
    mpm.addPass(createModuleToFunctionPassAdaptor(std::move(fpm)));
  });
  return true;
}

bool holdsPointer(Constant *c) {
  if (c->getType()->isPointerTy()) return !isa<ConstantPointerNull>(c) && !isa<UndefValue>(c);
  return any_of(c->operands(), [](const Use &u) { return isa<Constant>(u.get()) && holdsPointer(cast<Constant>(u.get())); });
}

// Whether the program can see the address itself.
bool addressTaken(const Value *p, SmallPtrSetImpl<const Value *> &seen) {
  return any_of(p->uses(), [&](const Use &u) {
    const User *x = u.getUser();
    if (isa<PtrToIntInst>(x) || isa<CallBase>(x)) return !isa<IntrinsicInst>(x);
    if (auto *s = dyn_cast<StoreInst>(x)) return s->getValueOperand() == p;
    if (auto *c = dyn_cast<ConstantExpr>(x); c && c->getOpcode() == Instruction::PtrToInt) return true;
    if (!x->getType()->isPointerTy() || !seen.insert(x).second) return false;
    return !isa<LoadInst>(x) && addressTaken(x, seen);
  });
}

// Variables in global memory live in a buffer of the program's, and so does constant data
// that holds addresses, with everything it points to: Metal cannot relocate it. Metal also
// aligns its own constants to 32 bytes at most, which shows only if the address is looked at.
bool Lower::collectGlobals() {
  std::vector<GlobalVariable *> work;
  for (GlobalVariable &g : M.globals())
    if (SmallPtrSet<const Value *, 8> seen; g.getAddressSpace() == kDevice || (g.getAddressSpace() == kConstant && g.hasInitializer() &&
        (holdsPointer(g.getInitializer()) || (g.getAlign().valueOrOne() > 32 && addressTaken(&g, seen)))))
      work.push_back(&g);
  const DataLayout &dl = M.getDataLayout();
  uint64_t size = 0;
  while (!work.empty()) {
    GlobalVariable *g = work.back();
    work.pop_back();
    if (globals.count(g)) continue;
    size = alignTo(size, std::max(g->getAlign().valueOrOne(), dl.getPrefTypeAlign(g->getValueType())));
    globals[g] = size;
    size += dl.getTypeAllocSize(g->getValueType());
    if (!g->hasInitializer()) continue;
    SmallVector<Constant *, 16> walk{g->getInitializer()};
    while (!walk.empty()) {
      Constant *c = walk.pop_back_val();
      if (auto *r = dyn_cast<GlobalVariable>(c)) { work.push_back(r); continue; }
      for (Use &u : c->operands()) walk.push_back(cast<Constant>(u.get()));
    }
  }
  P.globals.assign(alignTo(size, 16), '\0');
  for (auto &[g, at] : globals)
    if (g->hasInitializer() && !writeConstant(g->getInitializer(), at)) return false;
  return true;
}

bool Lower::writeConstant(Constant *c, uint64_t at) {
  const DataLayout &dl = M.getDataLayout();
  Type *t = c->getType();
  if (isa<UndefValue>(c) || c->isNullValue()) return true;
  // A vector of equal elements can be one ConstantInt or ConstantFP of the vector's type.
  if ((isa<ConstantInt>(c) || isa<ConstantFP>(c)) && t->isVectorTy()) {
    auto *v = cast<FixedVectorType>(t);
    uint64_t step = dl.getTypeAllocSize(v->getElementType());
    for (unsigned i = 0; i < v->getNumElements(); i++)
      if (!writeConstant(c->getAggregateElement(i), at + i * step)) return false;
    return true;
  }
  if (isa<ConstantInt>(c) || isa<ConstantFP>(c)) {
    APInt v = isa<ConstantInt>(c) ? cast<ConstantInt>(c)->getValue() : cast<ConstantFP>(c)->getValueAPF().bitcastToAPInt();
    memcpy(&P.globals[at], v.getRawData(), dl.getTypeStoreSize(t));
    return true;
  }
  if (t->isPointerTy()) {
    APInt off(64, 0);
    Value *v = c->stripAndAccumulateConstantOffsets(dl, off, true);
    if (isa<ConstantPointerNull>(v)) { // such as a generic null cast to global
      uint64_t n = off.getZExtValue();
      memcpy(&P.globals[at], &n, 8);
      return true;
    }
    auto *base = dyn_cast<GlobalVariable>(v);
    if (!base || !globals.count(base)) return fail("unsupported address in a program-scope initializer");
    P.relocations.push_back({at, globals[base] + off.getSExtValue()});
    return true;
  }
  if (auto *s = dyn_cast<ConstantStruct>(c)) {
    const StructLayout *l = dl.getStructLayout(s->getType());
    for (unsigned i = 0; i < s->getNumOperands(); i++)
      if (!writeConstant(s->getOperand(i), at + l->getElementOffset(i))) return false;
    return true;
  }
  if (isa<ArrayType>(t) || isa<FixedVectorType>(t)) {
    Type *e = t->isArrayTy() ? t->getArrayElementType() : t->getScalarType();
    uint64_t n = t->isArrayTy() ? t->getArrayNumElements() : cast<FixedVectorType>(t)->getNumElements();
    uint64_t step = dl.getTypeAllocSize(e);
    for (uint64_t i = 0; i < n; i++)
      if (!writeConstant(c->getAggregateElement(i), at + i * step)) return false;
    return true;
  }
  return fail("unsupported program-scope initializer");
}

// --- Kernels ---------------------------------------------------------------------------

std::string mdString(const Function *f, const char *kind, unsigned i) {
  MDNode *n = f->getMetadata(kind);
  if (!n || i >= n->getNumOperands()) return "";
  auto *s = dyn_cast_or_null<MDString>(n->getOperand(i));
  return s ? s->getString().str() : "";
}

uint32_t mdInt(const Function *f, const char *kind, unsigned i) {
  MDNode *n = f->getMetadata(kind);
  if (!n || i >= n->getNumOperands()) return 0;
  auto *v = mdconst::dyn_extract_or_null<ConstantInt>(n->getOperand(i));
  return v ? v->getZExtValue() : 0;
}

void Lower::describe(Function *f, KernelInfo &k) {
  k.name = f->getName().str();
  if (Function *lane = M.getFunction("__mcl_matrix_lane"))
    k.uses_matrices = any_of(lane->users(), [&](User *u) { return isa<Instruction>(u) && cast<Instruction>(u)->getFunction() == f; });
  auto add = [&](const std::string &s) { k.attributes += (k.attributes.empty() ? "" : " ") + s; };
  if (MDNode *n = f->getMetadata("vec_type_hint")) {
    std::string s;
    raw_string_ostream os(s);
    Type *t = cast<ValueAsMetadata>(n->getOperand(0))->getType(), *e = t->getScalarType();
    bool sign = mdInt(f, "vec_type_hint", 1);
    const char *names[] = {"char", "short", "int", "long"};
    if (e->isIntegerTy()) os << (sign ? "" : "u") << names[Log2_32(e->getIntegerBitWidth() / 8)];
    else os << (e->isHalfTy() ? "half" : e->isDoubleTy() ? "double" : "float");
    if (auto *v = dyn_cast<FixedVectorType>(t)) os << v->getNumElements();
    add("vec_type_hint(" + s + ")");
  }
  for (auto [kind, dst] : {std::pair{"work_group_size_hint", k.wg_size_hint}, {"reqd_work_group_size", k.reqd_wg_size}}) {
    if (!f->getMetadata(kind)) continue;
    for (int i = 0; i < 3; i++) dst[i] = mdInt(f, kind, i);
    add(std::string(kind) + "(" + std::to_string(dst[0]) + "," + std::to_string(dst[1]) + "," + std::to_string(dst[2]) + ")");
  }
  if (f->getMetadata("intel_reqd_sub_group_size")) {
    k.reqd_sub_group_size = mdInt(f, "intel_reqd_sub_group_size", 0);
    add("intel_reqd_sub_group_size(" + std::to_string(k.reqd_sub_group_size) + ")");
  }
}

bool Lower::rewriteKernel(Function *f, unsigned index) {
  const DataLayout &dl = M.getDataLayout();
  KernelInfo k;
  describe(f, k);
  k.metal_name = "k" + std::to_string(index);

  auto &ins = inputs[f];
  for (const Input &in : kInputs)
    if (Function *a = M.getFunction(in.accessor))
      if (any_of(a->users(), [&](User *u) { return cast<CallInst>(u)->getFunction() == f; })) ins.push_back(&in);

  // This kernel's own local variables come first in the threadgroup block.
  std::map<GlobalVariable *, uint64_t> locals;
  uint64_t local = 0;
  for (GlobalVariable &g : M.globals()) {
    if (g.getAddressSpace() != kThreadgroup) continue;
    if (!any_of(g.users(), [&](User *u) { return isa<Instruction>(u) && cast<Instruction>(u)->getFunction() == f; })) continue;
    local = alignTo(local, std::max(g.getAlign().valueOrOne(), dl.getPrefTypeAlign(g.getValueType())));
    locals[&g] = local;
    local += dl.getTypeAllocSize(g.getValueType());
  }
  k.local_size = local;
  k.uses_local = local != 0;

  Type *rootTy = PointerType::get(C, kConstant), *localTy = PointerType::get(C, kThreadgroup);
  SmallVector<Type *, 12> params{rootTy, localTy};
  for (auto *in : ins) params.push_back(in->vector ? (Type *)FixedVectorType::get(I32, 3) : I32);
  Function *n = Function::Create(FunctionType::get(Type::getVoidTy(C), params, false), GlobalValue::ExternalLinkage, k.metal_name, &M);
  n->splice(n->begin(), f);
  Value *root = n->getArg(0), *base = n->getArg(1);
  root->setName("root"), base->setName("local");
  IRBuilder<> b(&*n->getEntryBlock().getFirstInsertionPt());
  auto rootAt = [&](uint64_t off) { return b.CreateConstInBoundsGEP1_64(I8, root, off); };

  uint64_t off = sizeof(Root);
  for (unsigned i = 0; i < f->arg_size(); i++) {
    Argument *a = f->getArg(i);
    KernelArg ka;
    ka.name = mdString(f, "kernel_arg_name", i);
    ka.type_name = mdString(f, "kernel_arg_type", i);
    // The SPIR-V reader names some types as Clang's IR once did.
    if (StringRef(ka.type_name).starts_with("opencl.")) ka.type_name.erase(0, 7);
    std::string base_type = mdString(f, "kernel_arg_base_type", i), access = mdString(f, "kernel_arg_access_qual", i),
                quals = mdString(f, "kernel_arg_type_qual", i);
    ka.access_qualifier = access == "read_only" ? 0x11A0 : access == "write_only" ? 0x11A1 : access == "read_write" ? 0x11A2 : 0x11A3;
    for (auto [q, bit] : {std::pair{"const", 1}, {"restrict", 2}, {"volatile", 4}, {"pipe", 8}})
      if (StringRef(quals).contains(q)) ka.type_qualifier |= bit;
    if (ka.type_qualifier & 8) ka.type_qualifier = 8; // a pipe is only that

    Type *t = a->getType();
    unsigned as = pointerSpace(t);
    bool byval = a->hasByValAttr();
    StringRef bt(base_type);
    bt.consume_front("opencl.");
    Type *load = t;
    uint64_t align = 8;
    if (byval || !t->isPointerTy()) {
      load = byval ? a->getParamByValType() : t;
      ka.kind = ArgKind::Pod;
      ka.size = dl.getTypeAllocSize(load);
      align = std::max<uint64_t>(dl.getABITypeAlign(load).value(), byval ? a->getParamAlign().valueOrOne().value() : 1);
    } else if (as == kDevice && bt.starts_with("image") && !bt.contains('*')) {
      ka.kind = ArgKind::Image, ka.size = 8;
      ka.image_dims = bt[5] - '0';
      ka.image_array = bt.contains("array"), ka.image_buffer = bt.contains("buffer"), ka.image_depth = bt.contains("depth");
    } else if (as == kDevice && bt == "queue_t") {
      ka.kind = ArgKind::Queue, ka.size = 8;
    } else if (as == kConstant && bt.starts_with("sampler")) {
      ka.kind = ArgKind::Sampler, ka.size = 8, align = 4;
    } else if (as == kDevice || as == kConstant) {
      ka.kind = as == kDevice ? ArgKind::Global : ArgKind::Constant, ka.size = 8;
    } else if (as == kThreadgroup) {
      ka.kind = ArgKind::Local, ka.size = 8, align = 4;
      // The pointee's alignment, as far as the kernel shows it; 16-component longs need 128.
      ka.align = std::max<uint64_t>(a->getParamAlign().valueOrOne().value(), 16);
      for (User *u : a->users())
        if (auto al = getLoadStoreAlignment(u); isa<LoadInst, StoreInst>(u)) ka.align = std::max<uint32_t>(ka.align, al.value());
      if (bt.contains("16") || bt.contains("8")) ka.align = kMaxLocalAlign;
    } else {
      return fail("kernel '" + f->getName() + "': unsupported type of argument " + Twine(i) + " (" + ka.type_name + ")");
    }
    static const uint32_t aq[] = {0x119E, 0x119B, 0x119D, 0x119C}; // private, global, constant, local
    ka.address_qualifier = ka.kind == ArgKind::Pod || ka.kind == ArgKind::Sampler || ka.kind == ArgKind::Queue ? aq[0] : aq[as];
    off = alignTo(off, align);
    ka.offset = off;

    Value *v;
    if (byval) {
      auto *copy = b.CreateAlloca(load);
      copy->setAlignment(Align(align));
      b.CreateMemCpy(copy, Align(align), rootAt(off), Align(align), ka.size);
      v = copy;
      off += ka.size;
    } else if (ka.kind == ArgKind::Sampler) {
      v = b.CreateIntToPtr(b.CreateZExt(b.CreateLoad(I32, rootAt(off)), b.getInt64Ty()), t);
      off += 4;
    } else if (ka.kind == ArgKind::Local) {
      v = b.CreateInBoundsGEP(I8, base, b.CreateZExt(b.CreateLoad(I32, rootAt(off)), b.getInt64Ty()));
      k.uses_local = true;
      off += 4;
    } else {
      v = b.CreateAlignedLoad(load, rootAt(off), Align(align));
      off += ka.size;
    }
    a->replaceAllUsesWith(v);
    k.args.push_back(std::move(ka));
  }
  k.root_size = alignTo(off, 16);

  for (auto &[g, at] : locals) {
    Value *p = b.CreateConstInBoundsGEP1_64(I8, base, at);
    g->replaceUsesWithIf(p, [&](Use &u) { return isa<Instruction>(u.getUser()) && cast<Instruction>(u.getUser())->getFunction() == n; });
  }
  for (auto &[g, at] : globals) {
    auto mine = [&](Use &u) { return isa<Instruction>(u.getUser()) && cast<Instruction>(u.getUser())->getFunction() == n; };
    if (!any_of(g->uses(), mine)) continue;
    Value *gbase = b.CreateLoad(PointerType::get(C, g->getAddressSpace()), rootAt(offsetof(Root, globals)));
    g->replaceUsesWithIf(b.CreateConstInBoundsGEP1_64(I8, gbase, at), mine);
    k.uses_globals = true;
  }

  k.uses_enqueue = enqueuers.count(k.name) != 0;
  k.block = is_contained(P.block_kernels, k.name);

  size_t formats = P.printf_formats.size();
  lowerPrintf(n, root);
  k.uses_printf = P.printf_formats.size() != formats;

  for (Instruction &i : make_early_inc_range(instructions(n))) {
    auto *c = dyn_cast<CallInst>(&i);
    if (!c || !c->getCalledFunction()) continue;
    StringRef name = c->getCalledFunction()->getName();
    Value *v = name == "__mcl_root" ? root : nullptr;
    for (unsigned j = 0; j < ins.size(); j++)
      if (name == ins[j]->accessor) v = n->getArg(2 + j);
    if (!v) continue;
    c->replaceAllUsesWith(v);
    c->eraseFromParent();
  }
  for (Instruction &i : instructions(n))
    if (auto *a = dyn_cast<AllocaInst>(&i)) k.private_size += dl.getTypeAllocSize(a->getAllocatedType());

  inputs[n] = ins;
  f->eraseFromParent();
  kernels[index] = n;
  P.kernels.push_back(std::move(k));
  return true;
}

// --- printf ----------------------------------------------------------------------------

void Lower::lowerPrintf(Function *f, Value *root) {
  std::vector<CallInst *> calls;
  for (Instruction &i : instructions(f))
    if (auto *c = dyn_cast<CallInst>(&i))
      if (c->getCalledFunction() && c->getCalledFunction()->getName() == "printf") calls.push_back(c);
  for (CallInst *c : calls) {
    PrintfFormat pf;
    StringRef s;
    if (getConstantStringInfo(c->getArgOperand(0), s)) pf.format = s.str();
    else pf.format = "(printf format is not a string literal)\n";

    IRBuilder<> b(c);
    SmallVector<Value *, 16> words{nullptr, b.getInt32(P.printf_formats.size())};
    for (unsigned i = 1; i < c->arg_size(); i++) {
      Value *v = c->getArgOperand(i);
      Type *t = v->getType(), *e = t->getScalarType();
      PrintfArg a{PrintfArg::Int, 4, 1};
      if (t->isPointerTy()) {
        if (pointerSpace(t) == kConstant && getConstantStringInfo(v, s)) {
          a.kind = PrintfArg::String;
          words.push_back(b.getInt32(P.strings.size()));
          P.strings.push_back(s.str());
          pf.args.push_back(a);
          continue;
        }
        a.kind = PrintfArg::Pointer;
        v = b.CreatePtrToInt(v, b.getInt64Ty());
        e = t = v->getType();
      } else if (e->isFloatingPointTy()) {
        a.kind = PrintfArg::Float;
      }
      a.elem_size = e->getPrimitiveSizeInBits() / 8;
      auto *vt = dyn_cast<FixedVectorType>(t);
      a.count = vt ? vt->getNumElements() : 1;
      for (unsigned j = 0; j < a.count; j++) {
        Value *x = vt ? b.CreateExtractElement(v, j) : v;
        x = b.CreateBitCast(x, b.getIntNTy(a.elem_size * 8));
        words.push_back(b.CreateZExtOrTrunc(x, I32));
        if (a.elem_size == 8) words.push_back(b.CreateTrunc(b.CreateLShr(x, 32), I32));
      }
      pf.args.push_back(a);
    }
    words[0] = b.getInt32(words.size());
    P.printf_formats.push_back(std::move(pf));

    Value *buf = b.CreateLoad(PointerType::get(C, kDevice), b.CreateConstInBoundsGEP1_64(I8, root, offsetof(Root, printf_buffer)));
    Value *cap = b.CreateLoad(I32, b.CreateConstInBoundsGEP1_64(I32, buf, 1));
    Value *at = b.CreateAtomicRMW(AtomicRMWInst::Add, buf, words[0], Align(4), AtomicOrdering::Monotonic);
    // The cursor keeps counting past the end, so the host can tell that output was lost.
    Value *fits = b.CreateICmpULE(b.CreateAdd(b.CreateZExt(at, b.getInt64Ty()), b.getInt64(words.size())), b.CreateZExt(cap, b.getInt64Ty()));
    c->replaceAllUsesWith(b.CreateSelect(fits, b.getInt32(0), b.getInt32(-1)));
    IRBuilder<> w(SplitBlockAndInsertIfThen(fits, c->getIterator(), false));
    Value *rec = w.CreateInBoundsGEP(I32, buf, w.CreateAdd(w.CreateZExt(at, w.getInt64Ty()), w.getInt64(2)));
    for (unsigned i = 0; i < words.size(); i++) w.CreateStore(words[i], w.CreateConstInBoundsGEP1_64(I32, rec, i));
    c->eraseFromParent();
  }
}

// --- Metadata --------------------------------------------------------------------------

void Lower::metadata() {
  StripDebugInfo(M);
  for (NamedMDNode &n : make_early_inc_range(M.named_metadata())) n.eraseFromParent();
  for (Function &f : M)
    for (Instruction &i : instructions(f)) i.dropUnknownNonDebugMetadata();
  for (GlobalVariable &g : M.globals()) {
    g.clearMetadata();
    // Apple's back end misfolds loads from constant tables with special floating-point
    // values after unrolling; this keeps it from looking inside them (found by PoCL).
    if (g.hasInitializer() && g.getValueType()->isAggregateType()) g.setExternallyInitialized(true);
  }
  for (Function *f : kernels) {
    bool conv = f->hasFnAttribute(Attribute::Convergent);
    f->setAttributes(AttributeList());
    f->addFnAttr(Attribute::NoUnwind);
    if (conv) f->addFnAttr(Attribute::Convergent);
    if (!O.fast_math)
      for (const char *a : {"no-infs-fp-math", "no-nans-fp-math", "no-signed-zeros-fp-math", "unsafe-fp-math",
                            "approx-func-fp-math", "less-precise-fpmad"})
        f->addFnAttr(a, "false");
  }
  for (Function &f : M) {
    f.setCallingConv(CallingConv::C);
    f.setDSOLocal(f.hasLocalLinkage());
    for (Instruction &i : instructions(f))
      if (auto *c = dyn_cast<CallInst>(&i)) c->setCallingConv(CallingConv::C);
  }
  M.setDataLayout(kAirLayout);
  M.setTargetTriple(Triple("air64_v" + std::to_string(kAirMajor) + std::to_string(kAirMinor) + "-apple-macosx" +
                           std::to_string(kMacosMajor) + ".0.0"));
  M.setSourceFileName("program.cl");

  auto num = [&](uint64_t v) -> Metadata * { return ConstantAsMetadata::get(ConstantInt::get(I32, v)); };
  auto str = [&](StringRef s) -> Metadata * { return MDString::get(C, s); };
  NamedMDNode *list = M.getOrInsertNamedMetadata("air.kernel");
  for (unsigned i = 0; i < kernels.size(); i++) {
    Function *f = kernels[i];
    const KernelInfo &k = P.kernels[i];
    SmallVector<Metadata *, 12> args;
    args.push_back(MDNode::get(C, {num(0), str("air.buffer"), str("air.buffer_size"), num(k.root_size), str("air.location_index"),
                                   num(0), num(1), str("air.read"), str("air.address_space"), num(kConstant),
                                   str("air.arg_type_size"), num(k.root_size), str("air.arg_type_align_size"), num(16),
                                   str("air.arg_type_name"), str("Root"), str("air.arg_name"), str("root")}));
    SmallVector<Metadata *, 20> tg{num(1), str("air.buffer"), str("air.location_index"), num(0), num(1), str("air.read_write"),
                                   str("air.address_space"), num(kThreadgroup), str("air.arg_type_size"), num(1),
                                   str("air.arg_type_align_size"), num(1), str("air.arg_type_name"), str("uchar"),
                                   str("air.arg_name"), str("local")};
    if (!k.uses_local) tg.push_back(str("air.arg_unused"));
    args.push_back(MDNode::get(C, tg));
    for (unsigned j = 0; j < inputs[f].size(); j++) {
      const Input *in = inputs[f][j];
      args.push_back(MDNode::get(C, {num(2 + j), str(in->air), str("air.arg_type_name"), str(in->vector ? "uint3" : "uint"),
                                     str("air.arg_name"), str(in->accessor + 6)}));
    }
    list->addOperand(MDNode::get(C, {ValueAsMetadata::get(f), MDNode::get(C, {}), MDNode::get(C, args)}));
  }
  auto flag = [&](unsigned how, StringRef name, uint64_t v) {
    M.getOrInsertNamedMetadata("llvm.module.flags")->addOperand(MDNode::get(C, {num(how), str(name), num(v)}));
  };
  flag(1, "wchar_size", 4);
  flag(7, "air.max_device_buffers", 31);
  flag(7, "air.max_constant_buffers", 31);
  flag(7, "air.max_threadgroup_buffers", 31);
  flag(7, "air.max_textures", 128);
  flag(7, "air.max_read_write_textures", 8);
  flag(7, "air.max_samplers", 16);
  M.getOrInsertNamedMetadata("llvm.ident")->addOperand(MDNode::get(C, {str("MetalCL")}));
  M.getOrInsertNamedMetadata("air.version")->addOperand(MDNode::get(C, {num(kAirMajor), num(kAirMinor), num(0)}));
  M.getOrInsertNamedMetadata("air.language_version")
      ->addOperand(MDNode::get(C, {str("Metal"), num(kMetalMajor), num(kMetalMinor), num(0)}));
  NamedMDNode *opts = M.getOrInsertNamedMetadata("air.compile_options");
  opts->addOperand(MDNode::get(C, {str(O.denormals ? "air.compile.denorms_enable" : "air.compile.denorms_disable")}));
  opts->addOperand(MDNode::get(C, {str(O.fast_math ? "air.compile.fast_math_enable" : "air.compile.fast_math_disable")}));
  opts->addOperand(MDNode::get(C, {str("air.compile.framebuffer_fetch_enable")}));
}

bool hasSmallParts(Type *t) {
  if (auto *a = dyn_cast<ArrayType>(t)) return hasSmallParts(a->getElementType());
  if (auto *s = dyn_cast<StructType>(t)) return any_of(s->elements(), hasSmallParts);
  return !t->isPointerTy() && t->getScalarSizeInBits() < 32;
}

// Private variables that hold anything smaller than a word are declared as words, for two
// reasons. Where one starts with a vector of bytes, the back end drops part of the index of
// a single byte in it. And it splits such vectors into single bytes, so that `uchar16 t[4]`
// is 2.5 times as slow as `uint4 t[4]`; for that, the access must be made of words too.
void widenPrivateBytes(Function &f) {
  const DataLayout &dl = f.getDataLayout();
  for (Instruction &i : make_early_inc_range(instructions(f))) {
    if (auto *a = dyn_cast<AllocaInst>(&i)) {
      if (a->isArrayAllocation() || !hasSmallParts(a->getAllocatedType())) continue;
      a->setAllocatedType(ArrayType::get(Type::getInt32Ty(f.getContext()), divideCeil(dl.getTypeAllocSize(a->getAllocatedType()), 4)));
      a->setAlignment(std::max(a->getAlign(), Align(4)));
      continue;
    }
    auto *l = dyn_cast<LoadInst>(&i);
    auto *s = dyn_cast<StoreInst>(&i);
    if (!l && !s) continue;
    auto *t = dyn_cast<FixedVectorType>(getLoadStoreType(&i));
    if (!t || !t->getElementType()->isIntegerTy(8) || getLoadStoreAddressSpace(&i) != kPrivate) continue;
    if (t->getNumElements() % 4 || getLoadStoreAlignment(&i) < 4 || (l ? l->isVolatile() : s->isVolatile())) continue;
    IRBuilder<> b(&i);
    unsigned n = t->getNumElements() / 4;
    Type *i32 = b.getInt32Ty();
    if (n == 1) { // a bitcast to one word becomes four stores again; through two words it does not
      if (l) {
        l->replaceAllUsesWith(b.CreateBitCast(b.CreateAlignedLoad(i32, l->getPointerOperand(), l->getAlign()), t));
      } else {
        Value *v = b.CreateShuffleVector(s->getValueOperand(), Constant::getNullValue(t), ArrayRef<int>{0, 1, 2, 3, 4, 5, 6, 7});
        v = b.CreateExtractElement(b.CreateBitCast(v, FixedVectorType::get(i32, 2)), uint64_t(0));
        b.CreateAlignedStore(v, s->getPointerOperand(), s->getAlign());
      }
    } else {
      auto *w = FixedVectorType::get(i32, n);
      if (l) l->replaceAllUsesWith(b.CreateBitCast(b.CreateAlignedLoad(w, l->getPointerOperand(), l->getAlign()), t));
      else b.CreateAlignedStore(b.CreateBitCast(s->getValueOperand(), w), s->getPointerOperand(), s->getAlign());
    }
    i.eraseFromParent();
  }
}

// Kernels pass vectors with lanes they never set, as the CTS's do, which Clang still marks
// noundef: undefined behaviour the optimizer may delete code for. Hardware conversions never
// minded, but doubles in software branch on each lane.
void Lower::dropNoUndef() {
  for (Function &f : M) {
    for (Argument &a : f.args()) a.removeAttr(Attribute::NoUndef);
    for (Instruction &i : instructions(f))
      if (auto *c = dyn_cast<CallBase>(&i))
        for (unsigned k = 0; k < c->arg_size(); k++) c->removeParamAttr(k, Attribute::NoUndef);
  }
}

struct SplitWide : PassInfoMixin<SplitWide> {
  PreservedAnalyses run(Function &f, FunctionAnalysisManager &am) {
    if (!freezesWide(f)) return PreservedAnalyses::all();
    ScalarizerPassOptions o;
    o.ScalarizeLoadStore = true;
    return ScalarizerPass(o).run(f, am);
  }
};

bool Lower::run() {
  for (GlobalVariable &g : M.globals()) // SPIR-V does not say so itself
    if (g.getAddressSpace() == kConstant && g.hasInitializer()) g.setConstant(true);
  replaceOpaqueTypes();
  if (!blockKernels()) return false;
  lowerHelpers();
  defineConversions(M);
  if (Function *f = M.getFunction("mcl.is_fast")) { // asked by the kernel library
    for (User *u : make_early_inc_range(f->users())) {
      u->replaceAllUsesWith(ConstantInt::get(f->getReturnType(), O.fast_math));
      cast<Instruction>(u)->eraseFromParent();
    }
    f->eraseFromParent();
  }
  dropNoUndef();
  optimize();
  bool inlined = inlineAll();
  dropLatchMarks(M);
  if (!inlined || !moveConstants() || !checkCalls()) return false;
  if (std::string why; !lowerGeneric(M, why) || !lowerWideAtomics(M, why)) return fail(why);

  for (Function &f : M)
    if (!f.isDeclaration() && f.getCallingConv() == CallingConv::SPIR_KERNEL) kernels.push_back(&f);
  if (!collectGlobals()) return false;
  SmallVector<Constant *, 16> vars;
  for (GlobalVariable &g : M.globals())
    if (g.getAddressSpace() == kThreadgroup || globals.count(&g)) vars.push_back(&g);
  convertUsersOfConstantsToInstructions(vars);
  bool calls_use_globals = false;
  for (Function *f : called)
    for (auto &[g, at] : globals) {
      auto mine = [&](Use &u) { return isa<Instruction>(u.getUser()) && cast<Instruction>(u.getUser())->getFunction() == f; };
      if (!any_of(g->uses(), mine)) continue;
      IRBuilder<> b(&*f->getEntryBlock().getFirstInsertionPt());
      Value *root = b.CreateCall(M.getOrInsertFunction("__mcl_root", FunctionType::get(PointerType::get(C, kConstant), false)));
      Value *base = b.CreateLoad(PointerType::get(C, g->getAddressSpace()), b.CreateConstInBoundsGEP1_64(I8, root, offsetof(Root, globals)));
      g->replaceUsesWithIf(b.CreateConstInBoundsGEP1_64(I8, base, at), mine);
      calls_use_globals = true;
    }
  threadInputs();
  for (unsigned i = 0, n = kernels.size(); i < n; i++)
    if (!rewriteKernel(kernels[i], i)) return false;
  if (calls_use_globals)
    for (KernelInfo &k : P.kernels) k.uses_globals = true;
  for (GlobalVariable &g : make_early_inc_range(M.globals())) {
    if (g.getAddressSpace() != kThreadgroup && !globals.count(&g)) continue;
    g.replaceAllUsesWith(PoisonValue::get(g.getType()));
    g.eraseFromParent();
  }

  passes([&](PassBuilder &, ModulePassManager &mpm) {
    FunctionPassManager fpm;
    fpm.addPass(SROAPass(SROAOptions::ModifyCFG));
    fpm.addPass(EarlyCSEPass(true));
    if (!O.opt_disable) fpm.addPass(InstCombinePass());
    fpm.addPass(ADCEPass());
    mpm.addPass(createModuleToFunctionPassAdaptor(std::move(fpm)));
  });
  std::string why;
  if (!lateDouble(M, why) || !lowerAtomics(M, why) || !lowerIntrinsics(M, O.fast_math, why)) return fail(why);
  doublesAsBits(M);
  passes([&](PassBuilder &, ModulePassManager &mpm) {
    mpm.addPass(createModuleToFunctionPassAdaptor(SplitWide()));
    mpm.addPass(createModuleToFunctionPassAdaptor(DCEPass()));
    mpm.addPass(GlobalDCEPass());
    mpm.addPass(StripDeadPrototypesPass());
  });
  for (Function &f : M)
    if (!f.isDeclaration()) widenPrivateBytes(f), guardPrivateReads(f);
  metadata();

  raw_string_ostream os(why);
  if (verifyModule(M, &os)) return fail("internal error: invalid AIR: " + why);
  return true;
}

} // namespace

bool lowerToAir(Module &m, const BuildOptions &o, Program &p, std::string &log) { return Lower(m, o, p, log).run(); }

} // namespace mcl
