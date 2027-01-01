//===- HIPSPVLowerToHLSLShape.cpp - HIP kernels to Vulkan shaders ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// For each spir_kernel function this pass creates a compute entry point
// (hlsl.shader="compute") without parameters:
// - a pointer argument becomes a StorageBuffer resource at descriptor set 0,
//   bound by the runtime to the buffer it points into; every pointer derived
//   from it must be a whole number of elements from it, and each load/store
//   goes through llvm.spv.resource.getpointer;
// - each argument becomes a field of one push constant block: a scalar its
//   value (a bool as i8), a struct passed by value its contents (copied to a
//   local the kernel may write), a pointer its byte offset into its buffer
//   (an i64, followed by its address when the kernel uses that);
// - OpenCL work-item builtins become the matching llvm.spv intrinsics.
// The work-group size of kernels without reqd_work_group_size, and
// get_local_size outside the body of a kernel with it, are spec constants 0-2:
// the runtime must specialize them with the block size of every launch,
// including launches of reqd_work_group_size kernels.
//
//===----------------------------------------------------------------------===//

#include "SPIRV.h"
#include "SPIRVBuiltins.h"
#include "SPIRVUtils.h"
#include "llvm/Analysis/Loads.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicsSPIRV.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ReplaceConstant.h"
#include "llvm/Pass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/LowerAtomic.h"
#include <functional>

using namespace llvm;
using namespace llvm::PatternMatch;

static cl::opt<bool> DeferUnsupported(
    "hipspv-defer-unsupported",
    cl::desc("Report kernels that cannot be lowered as warnings, and in an "
             "entry point named \"__hipspv_error: <message>\" for the runtime "
             "to report when it loads the module"),
    cl::init(false));

namespace llvm::SPIRV {
#define GET_BuiltinGroup_DECL
#include "SPIRVGenTables.inc"
} // namespace llvm::SPIRV

namespace {
struct WorkItemBuiltin {
  StringLiteral Name;
  Intrinsic::ID ID;
  // Result for a dimension other than 0, 1 or 2.
  uint64_t OutOfRange;
};

} // namespace

// OpenCL C work-item functions as mangled by Clang (uint dimension argument).
static constexpr WorkItemBuiltin WorkItemBuiltins[] = {
    {"_Z12get_local_idj", Intrinsic::spv_thread_id_in_group, 0},
    {"_Z13get_global_idj", Intrinsic::not_intrinsic, 0},
    {"_Z12get_group_idj", Intrinsic::spv_group_id, 0},
    {"_Z14get_num_groupsj", Intrinsic::spv_num_workgroups, 1},
    // Spec constants 0-2, see lowerKernel.
    {"_Z14get_local_sizej", Intrinsic::not_intrinsic, 1},
};

// Work-group size dimension D as seen from CI's function.
static Value *localSize(IRBuilder<> &B, CallInst *CI, unsigned D) {
  if (MDNode *N = CI->getFunction()->getMetadata("reqd_work_group_size");
      N && D < N->getNumOperands())
    return B.getInt32(
        mdconst::extract<ConstantInt>(N->getOperand(D))->getZExtValue());
  FunctionCallee SpecConstant = CI->getModule()->getOrInsertFunction(
      "_Z20__spirv_SpecConstantii", B.getInt32Ty(), B.getInt32Ty(),
      B.getInt32Ty());
  return B.CreateCall(SpecConstant, {B.getInt32(D), B.getInt32(1)});
}

// Global ID dimension D in 64 bits, which GlobalInvocationId is not.
static Value *globalId(IRBuilder<> &B, CallInst *CI, unsigned D) {
  Type *I64 = B.getInt64Ty();
  Value *Group =
      B.CreateZExt(B.CreateIntrinsic(B.getInt32Ty(), Intrinsic::spv_group_id,
                                     {B.getInt32(D)}),
                   I64);
  Value *Size = B.CreateZExt(localSize(B, CI, D), I64);
  Value *Local = B.CreateZExt(
      B.CreateIntrinsic(B.getInt32Ty(), Intrinsic::spv_thread_id_in_group,
                        {B.getInt32(D)}),
      I64);
  Value *Base = B.CreateMul(Group, Size);
  return B.CreateAdd(Base, Local);
}

// Replaces calls to the work-item builtins with a constant dimension. The
// builtins return size_t; the Vulkan builtins are 32-bit.
static bool lowerWorkItemBuiltins(Module &M) {
  bool Changed = false;
  for (const WorkItemBuiltin &WB : WorkItemBuiltins) {
    Function *F = M.getFunction(WB.Name);
    if (!F || !F->isDeclaration() || F->arg_size() != 1 ||
        !F->getArg(0)->getType()->isIntegerTy(32) ||
        !F->getReturnType()->isIntegerTy())
      continue;
    for (User *U : make_early_inc_range(F->users())) {
      auto *CI = dyn_cast<CallInst>(U);
      if (!CI || CI->getCalledFunction() != F)
        continue;
      auto *Dim = dyn_cast<ConstantInt>(CI->getArgOperand(0));
      if (!Dim)
        continue;
      IRBuilder<> B(CI);
      unsigned D = Dim->getZExtValue();
      Value *V;
      if (D > 2)
        V = ConstantInt::get(CI->getType(), WB.OutOfRange);
      else if (WB.ID != Intrinsic::not_intrinsic)
        V = B.CreateIntrinsic(B.getInt32Ty(), WB.ID, {B.getInt32(D)});
      else if (WB.Name == "_Z14get_local_sizej")
        V = localSize(B, CI, D);
      else
        V = globalId(B, CI, D);
      V = B.CreateZExtOrTrunc(V, CI->getType());
      CI->replaceAllUsesWith(V);
      CI->eraseFromParent();
      Changed = true;
    }
  }
  return Changed;
}

// 8- to 64-bit integers, half, float, double, and vectors of up to four of
// them: the types a shader stores at their own size.
static bool isPlainDataTy(Type *T) {
  auto *VT = dyn_cast<VectorType>(T);
  if (VT && (isa<ScalableVectorType>(VT) ||
             cast<FixedVectorType>(VT)->getNumElements() > 4))
    return false;
  Type *S = T->getScalarType();
  if (S->isIntegerTy())
    return S->getIntegerBitWidth() >= 8 && S->getIntegerBitWidth() <= 64 &&
           isPowerOf2_32(S->getIntegerBitWidth());
  return S->isHalfTy() || S->isFloatTy() || S->isDoubleTy();
}

// Structs and arrays of plain data, as passed by value.
static bool isPlainAggregate(Type *T) {
  if (auto *AT = dyn_cast<ArrayType>(T))
    return isPlainDataTy(AT->getElementType()) ||
           isPlainAggregate(AT->getElementType());
  auto *ST = dyn_cast<StructType>(T);
  return ST && !ST->isOpaque() && all_of(ST->elements(), [](Type *E) {
           return isPlainDataTy(E) || isPlainAggregate(E);
         });
}

// The number of plain-data leaves in T.
static uint64_t countLeaves(Type *T) {
  if (auto *AT = dyn_cast<ArrayType>(T))
    return AT->getNumElements() * countLeaves(AT->getElementType());
  if (auto *ST = dyn_cast<StructType>(T))
    return sum_of(map_range(ST->elements(), countLeaves));
  return 1;
}

// T with its packed structs unpacked where that keeps every offset, so that
// it is aligned as its members require. Trailing padding that an unpacked
// member covers is dropped; the other members keep their indices.
static Type *unpackedTy(const DataLayout &DL, Type *T) {
  if (auto *AT = dyn_cast<ArrayType>(T))
    return ArrayType::get(unpackedTy(DL, AT->getElementType()),
                          AT->getNumElements());
  auto *ST = dyn_cast<StructType>(T);
  if (!ST)
    return T;
  SmallVector<Type *, 8> Elts;
  bool Changed = ST->isPacked();
  for (unsigned I = 0, N = ST->getNumElements(); I != N; ++I) {
    Type *E = ST->getElementType(I);
    Elts.push_back(unpackedTy(DL, E));
    // A packed member that needs tail padding can take the padding after it.
    auto *P = dyn_cast<StructType>(E);
    auto *Pad =
        I + 2 == N ? dyn_cast<ArrayType>(ST->getElementType(I + 1)) : nullptr;
    if (Elts.back() == E && P && P->isPacked() && Pad &&
        Pad->getElementType()->isIntegerTy(8)) {
      SmallVector<Type *, 8> Members;
      for (Type *M : P->elements())
        Members.push_back(unpackedTy(DL, M));
      auto *G = StructType::get(T->getContext(), Members);
      if (DL.getTypeAllocSize(G) ==
              DL.getTypeAllocSize(P) + Pad->getNumElements() &&
          DL.getStructLayout(G)->getMemberOffsets() ==
              DL.getStructLayout(P)->getMemberOffsets()) {
        Elts.back() = G;
        Changed = true;
        break;
      }
    }
    Changed |= Elts.back() != E;
  }
  // The runtime finds some structs by name.
  if (!Changed)
    return T;
  auto *UT = StructType::get(T->getContext(), Elts);
  const StructLayout *SL = DL.getStructLayout(ST), *UL = DL.getStructLayout(UT);
  if (SL->getSizeInBytes() != UL->getSizeInBytes() ||
      SL->getMemberOffsets().take_front(Elts.size()) != UL->getMemberOffsets())
    return T;
  return UT;
}

// Copies the plain-data leaves of a T from Src, laid out as a SrcTy, to Dst.
static void copyLeaves(IRBuilder<> &B, Type *T, Value *Src, Value *Dst,
                       SmallVectorImpl<Value *> &Idx, Type *RootTy,
                       Type *SrcTy) {
  if (isPlainDataTy(T)) {
    Value *V = B.CreateLoad(T, B.CreateInBoundsGEP(SrcTy, Src, Idx));
    B.CreateStore(V, B.CreateInBoundsGEP(RootTy, Dst, Idx));
    return;
  }
  uint64_t Leaves = countLeaves(T);
  if (Leaves == 0)
    return;
  // A long array is copied by a loop: drivers can take minutes on the unroll.
  if (isa<ArrayType>(T) && T->getArrayNumElements() > 1 && Leaves > 128) {
    Instruction *Next = &*B.GetInsertPoint();
    auto [Body, I] = SplitBlockAndInsertSimpleForLoop(
        B.getInt32(T->getArrayNumElements()), Next->getIterator());
    IRBuilder<> LB(Body);
    Idx.push_back(I);
    copyLeaves(LB, T->getArrayElementType(), Src, Dst, Idx, RootTy, SrcTy);
    Idx.pop_back();
    B.SetInsertPoint(Next);
    return;
  }
  unsigned N = isa<ArrayType>(T) ? T->getArrayNumElements()
                                 : T->getStructNumElements();
  for (unsigned I = 0; I < N; ++I) {
    Idx.push_back(B.getInt32(I));
    copyLeaves(B, isa<ArrayType>(T) ? T->getArrayElementType()
                                    : T->getStructElementType(I),
               Src, Dst, Idx, RootTy, SrcTy);
    Idx.pop_back();
  }
}

// The pointer operand of a memory access, or ~0u for other instructions.
static unsigned pointerOperandIndex(const Instruction *I) {
  if (isa<StoreInst>(I))
    return StoreInst::getPointerOperandIndex();
  return isa<LoadInst, AtomicRMWInst, AtomicCmpXchgInst>(I) ? 0 : ~0u;
}

// The alignment of a memory access.
static Align accessAlign(const Instruction *I) {
  if (auto *RMW = dyn_cast<AtomicRMWInst>(I))
    return RMW->getAlign();
  if (auto *CX = dyn_cast<AtomicCmpXchgInst>(I))
    return CX->getAlign();
  return getLoadStoreAlignment(I);
}

// The type a memory access reads or writes.
static Type *accessType(const Instruction *I) {
  if (auto *RMW = dyn_cast<AtomicRMWInst>(I))
    return RMW->getType();
  if (auto *CX = dyn_cast<AtomicCmpXchgInst>(I))
    return CX->getNewValOperand()->getType();
  return getLoadStoreType(I);
}

// Splits each simple load or store of global memory that is not aligned to its
// whole size, such as a <3 x i32> in a 12-byte struct or an i32 at a byte
// offset, into one access per lane or byte: a buffer view is indexed in units
// of its element type. A generic pointer holds a physical address, which only
// needs scalar alignment, so it is split into alignment-sized pieces.
static void scalarizeUnalignedAccesses(Function &F) {
  const DataLayout &DL = F.getDataLayout();
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    auto *L = dyn_cast<LoadInst>(&I);
    auto *S = dyn_cast<StoreInst>(&I);
    if (!(L && L->isSimple()) && !(S && S->isSimple()))
      continue;
    Type *Ty = getLoadStoreType(&I);
    auto *VT = dyn_cast<FixedVectorType>(Ty);
    auto *IT = dyn_cast<IntegerType>(Ty);
    if (Ty->isFloatingPointTy()) // split as the integer of the same width
      IT = IntegerType::get(F.getContext(), Ty->getPrimitiveSizeInBits());
    Value *Ptr = getLoadStorePointerOperand(&I);
    unsigned AS = Ptr->getType()->getPointerAddressSpace();
    Align Known = getLoadStoreAlignment(&I);
    if ((AS != 1 && AS != 4) || (!VT && !IT) ||
        Known >= DL.getTypeAllocSize(AS == 4 ? Ty->getScalarType() : Ty))
      continue;
    // Lanes would still be under-aligned: split the vector's bits instead.
    if (VT && !VT->getElementType()->isPointerTy() &&
        Known < DL.getTypeAllocSize(VT->getElementType())) {
      IT = IntegerType::get(F.getContext(), DL.getTypeSizeInBits(VT));
      VT = nullptr;
    }
    if (!VT && IT->getBitWidth() % 8 != 0)
      continue;
    uint64_t Chunk =
        !VT && AS == 4 ? MinAlign(Known.value(), IT->getBitWidth() / 8) : 1;
    Type *EltTy = VT ? VT->getElementType()
                     : Type::getIntNTy(F.getContext(), 8 * Chunk);
    uint64_t EltSize = DL.getTypeAllocSize(EltTy);
    if (DL.getTypeSizeInBits(EltTy) != EltSize * 8)
      continue;
    unsigned N =
        VT ? VT->getNumElements() : IT->getBitWidth() / (8 * Chunk);
    IRBuilder<> B(&I);
    Value *Stored = S ? S->getValueOperand() : nullptr;
    if (S && !VT)
      Stored = B.CreateBitCast(Stored, IT);
    Value *V = nullptr;
    if (L)
      V = VT ? static_cast<Value *>(PoisonValue::get(VT))
             : ConstantInt::get(IT, 0);
    for (unsigned K = 0; K < N; ++K) {
      Value *P = B.CreateConstInBoundsGEP1_64(EltTy, Ptr, K);
      Align A = commonAlignment(Known, K * EltSize);
      if (L && VT) {
        V = B.CreateInsertElement(V, B.CreateAlignedLoad(EltTy, P, A), K);
      } else if (L) {
        Value *Piece = B.CreateZExt(B.CreateAlignedLoad(EltTy, P, A), IT);
        V = B.CreateOr(V, B.CreateShl(Piece, 8 * Chunk * K));
      } else if (VT) {
        B.CreateAlignedStore(B.CreateExtractElement(Stored, K), P, A);
      } else {
        Value *Piece =
            B.CreateTrunc(B.CreateLShr(Stored, 8 * Chunk * K), EltTy);
        B.CreateAlignedStore(Piece, P, A);
      }
    }
    if (L && !VT)
      V = B.CreateBitCast(V, Ty);
    if (L)
      L->replaceAllUsesWith(V);
    I.eraseFromParent();
  }
}

// Whether every pointer V may be is null or derived from a buffer argument.
static bool isBufferArgPtr(Value *V, function_ref<bool(Argument &)> IsBuffer) {
  SmallVector<const Value *, 4> Objs;
  getUnderlyingObjects(V, Objs);
  return all_of(Objs, [&](const Value *O) {
    if (isa<ConstantPointerNull, UndefValue>(O))
      return true;
    if (auto *A = dyn_cast<Argument>(O))
      return IsBuffer(const_cast<Argument &>(*A));
    auto *ITP = dyn_cast<IntToPtrInst>(O);
    auto *Src = ITP ? dyn_cast<PtrToIntInst>(ITP->getOperand(0)) : nullptr;
    return Src && isBufferArgPtr(Src->getOperand(0), IsBuffer);
  });
}

// The address space of physical storage buffer pointers.
static constexpr unsigned PhysicalAS = 14;

// The byte offset G adds, wrapping as the address does, or null.
static Value *gepByteOffset(const DataLayout &DL, GEPOperator *G, Type *IdxTy,
                            Instruction *InsertPt) {
  SmallMapVector<Value *, APInt, 4> VarOffs;
  // Offsets wrap at the index width, which must be the argument's.
  unsigned Width = IdxTy->getIntegerBitWidth();
  APInt ConstOff(Width, 0);
  if (DL.getIndexTypeSizeInBits(G->getType()) != Width ||
      !G->collectOffset(DL, Width, VarOffs, ConstOff))
    return nullptr;
  IRBuilder<> B(InsertPt);
  Value *Off = nullptr;
  auto Add = [&](Value *X) { Off = Off ? B.CreateAdd(Off, X) : X; };
  for (auto &[V, Scale] : VarOffs) {
    Value *X = B.CreateSExtOrTrunc(V, IdxTy);
    Add(Scale.isOne() ? X : B.CreateMul(X, ConstantInt::get(IdxTy, Scale)));
  }
  if (!Off || !ConstOff.isZero())
    Add(ConstantInt::get(IdxTy, ConstOff));
  return Off;
}

namespace {
// Rewrites the accesses through one pointer argument as accesses to an
// element of a storage buffer, viewed as an array of each access type.
class BufferArgRewriter {
  const DataLayout &DL;
  Argument &Arg;
  // Byte offset from Arg of every pointer derived from it, in the index type.
  DenseMap<Value *, Value *> Offset;
  // The same for the address of every pointer derived from Arg.
  DenseMap<Value *, Value *> Address;
  SmallVector<Instruction *, 8> Accesses;
  SmallVector<ICmpInst *, 4> Compares;
  SmallSetVector<Instruction *, 8> Derived;
  // ptrtoint / ptrtoaddr of a derived pointer that have an integer use.
  SmallSetVector<Instruction *, 4> IntUses;
  // The runtime's i64 byte offset of Arg and, if it passes one, address.
  Instruction *ArgBase = nullptr;
  Instruction *ArgAddr = nullptr;
  // The address of a pointer derived from another argument.
  std::function<Value *(Value *)> Foreign;
  bool InForeign = false;

public:
  /// The last user collect() looked at: the one it rejected after a failure.
  Instruction *Unsupported = nullptr;

  /// The byte offset the runtime passes for a null pointer argument.
  static constexpr uint64_t NullArgOffset = 1ull << 63;

private:

  // Collects the pointers derived from Arg and their accesses and comparisons.
  bool collect(Value *V) {
    for (Use &U : V->uses()) {
      auto *I = dyn_cast<Instruction>(U.getUser());
      if (!I)
        return false;
      Unsupported = I;
      if (isa<AddrSpaceCastInst, PHINode, SelectInst>(I) ||
          (isa<GetElementPtrInst>(I) &&
           cast<GetElementPtrInst>(I)->getPointerOperand() == V)) {
        if (Derived.insert(I) && !collect(I))
          return false;
      } else if (isa<PtrToIntInst, PtrToAddrInst>(I)) {
        if (!Derived.insert(I))
          continue;
        // Pointer arguments arrive as inttoptr(ptrtoint(arg)) after coercion.
        bool Full = I->getType()->getScalarSizeInBits() ==
                    DL.getPointerTypeSizeInBits(V->getType());
        for (User *PU : I->users()) {
          auto *ITP = dyn_cast<IntToPtrInst>(PU);
          if (!ITP || !Full || ITP->getAddressSpace() == PhysicalAS)
            IntUses.insert(I);
          else if (Derived.insert(ITP) && !collect(ITP))
            return false;
        }
      } else if (auto *Cmp = dyn_cast<ICmpInst>(I)) {
        if (!is_contained(Compares, Cmp))
          Compares.push_back(Cmp);
      } else if (U.getOperandNo() == pointerOperandIndex(I)) {
        Type *T = accessType(I);
        if (!isPlainDataTy(T) || !isPowerOf2_64(DL.getTypeAllocSize(T)))
          return false;
        Accesses.push_back(I);
      } else {
        return false;
      }
    }
    return true;
  }

  // The byte offset of V from Arg, or null if V is not derived from it. With
  // Addr, the address of V instead: Arg's address plus that offset, and 0 for
  // null.
  Value *offsetOf(Value *V, Type *IdxTy, bool Addr = false) {
    auto &Offset = Addr ? Address : this->Offset;
    if (V == &Arg)
      return Addr ? static_cast<Value *>(ArgAddr) : ConstantInt::get(IdxTy, 0);
    if (isa<PoisonValue, UndefValue>(V))
      return PoisonValue::get(IdxTy);
    if (isa<ConstantPointerNull>(V) && IdxTy->isIntegerTy(64)) {
      if (Addr)
        return ConstantInt::get(IdxTy, 0);
      // Null, relative to Arg: ArgBase plus it is the null argument offset.
      Value *&N = Offset[V];
      if (!N)
        N = IRBuilder<>(ArgBase->getNextNode())
                .CreateSub(ConstantInt::get(IdxTy, NullArgOffset), ArgBase);
      return N;
    }
    if (auto It = Offset.find(V); It != Offset.end())
      return It->second;
    auto *I = dyn_cast<Instruction>(V);
    if (!I || !Derived.contains(I)) {
      if (!Addr || !Foreign || InForeign)
        return nullptr;
      InForeign = true;
      Value *A = Foreign(V);
      InForeign = false;
      return A;
    }
    Value *Base = nullptr;
    if (auto *Phi = dyn_cast<PHINode>(I)) {
      auto *NP = PHINode::Create(IdxTy, Phi->getNumIncomingValues(), "",
                                 Phi->getIterator());
      Offset[V] = NP;
      for (auto [In, BB] : zip(Phi->incoming_values(), Phi->blocks())) {
        Value *O = offsetOf(In, IdxTy, Addr);
        if (!O)
          return Offset[V] = nullptr;
        NP->addIncoming(O, BB);
      }
      return NP;
    }
    if (auto *Sel = dyn_cast<SelectInst>(I)) {
      Value *T = offsetOf(Sel->getTrueValue(), IdxTy, Addr);
      Value *F = T ? offsetOf(Sel->getFalseValue(), IdxTy, Addr) : nullptr;
      if (F)
        Base = IRBuilder<>(Sel).CreateSelect(Sel->getCondition(), T, F);
    } else if (auto *ITP = dyn_cast<IntToPtrInst>(I)) {
      Base = offsetOf(cast<Instruction>(ITP->getOperand(0))->getOperand(0),
                      IdxTy, Addr);
    } else if (auto *ASC = dyn_cast<AddrSpaceCastInst>(I)) {
      Base = offsetOf(ASC->getPointerOperand(), IdxTy, Addr);
    } else if (auto *G = dyn_cast<GetElementPtrInst>(I)) {
      Value *Off = gepByteOffset(DL, cast<GEPOperator>(G), IdxTy, G);
      Value *PO =
          Off ? offsetOf(G->getPointerOperand(), IdxTy, Addr) : nullptr;
      if (PO)
        Base = match(PO, m_Zero()) ? Off : IRBuilder<>(G).CreateAdd(PO, Off);
    }
    return Offset[V] = Base;
  }

  // Off divided by ElemSize term by term, or null unless Off is a sum of
  // products by, and constants that are, multiples of ElemSize.
  Value *unscaled(Value *Off, uint64_t ElemSize, IRBuilder<> &B,
                  unsigned Depth = 0) {
    Value *X, *Y;
    const APInt *C;
    // Signed: a negative offset or scale stays negative.
    int64_t Size = ElemSize;
    if (match(Off, m_APInt(C)))
      return C->srem(Size) ? nullptr : B.getInt(C->sdiv(Size));
    if (match(Off, m_Mul(m_Value(X), m_APInt(C)))) {
      if (C->srem(Size))
        return nullptr;
      APInt Q = C->sdiv(Size);
      return Q.isOne() ? X : B.CreateMul(X, B.getInt(Q));
    }
    if (Depth < 4 && match(Off, m_Add(m_Value(X), m_Value(Y)))) {
      Value *XI = unscaled(X, ElemSize, B, Depth + 1);
      Value *YI = XI ? unscaled(Y, ElemSize, B, Depth + 1) : nullptr;
      return YI ? B.CreateAdd(XI, YI) : nullptr;
    }
    return nullptr;
  }

  // The index of an element of ElemSize bytes at byte offset Off, or null if
  // Off is not provably a whole number of them. Wrapped intermediate offsets
  // are fine: an access in the buffer has an offset below the sign bit.
  Value *indexOf(Value *Off, uint64_t ElemSize, Instruction *InsertPt) {
    if (computeKnownBits(Off, DL).countMinTrailingZeros() < Log2_64(ElemSize))
      return nullptr;
    IRBuilder<> B(InsertPt);
    // Undo the scaling of GEP indices rather than shift their sum back; at
    // 64 bits the product of an index into a buffer cannot wrap.
    if (Off->getType()->isIntegerTy(64))
      if (Value *Idx = unscaled(Off, ElemSize, B))
        return Idx;
    return B.CreateSExt(
        B.CreateAShr(Off, Log2_64(ElemSize), "", /*isExact=*/true),
        B.getInt64Ty());
  }

  // The comparison Cmp makes, on byte offsets, or null.
  Value *compareOffsets(ICmpInst *Cmp, Value *Base, Type *IdxTy) {
    Value *L = Cmp->getOperand(0), *R = Cmp->getOperand(1);
    CmpInst::Predicate Pred = Cmp->getPredicate();
    if (isa<ConstantPointerNull>(L)) {
      std::swap(L, R);
      Pred = Cmp->getSwappedPredicate();
    }
    IRBuilder<> B(Cmp);
    Value *LO = offsetOf(L, IdxTy);
    if (!LO)
      return nullptr;
    if (isa<ConstantPointerNull>(R)) {
      if (!Cmp->isEquality()) {
        // Null's address is 0.
        Value *A = ArgAddr ? offsetOf(L, IdxTy, true) : nullptr;
        return A ? B.CreateICmp(Pred, A, B.getInt64(0)) : nullptr;
      }
      Value *Off = match(LO, m_Zero())
                       ? Base
                       : B.CreateAdd(Base, B.CreateSExtOrTrunc(LO, B.getInt64Ty()));
      return B.CreateICmp(Cmp->getPredicate(), Off, B.getInt64(NullArgOffset));
    }
    Value *RO = offsetOf(R, IdxTy);
    return RO ? B.CreateICmp(Cmp->getPredicate(), LO, RO) : nullptr;
  }

public:
  BufferArgRewriter(const DataLayout &DL, Argument &Arg) : DL(DL), Arg(Arg) {}

  bool collect() { return collect(&Arg); }

  // Whether V is Arg, null, or derived from Arg alone.
  bool isLocal(Value *V) {
    auto *I = dyn_cast<Instruction>(V);
    return V == &Arg || isa<Constant>(V) ||
           (I && Derived.contains(I) &&
            isBufferArgPtr(V, [&](Argument &A) { return &A == &Arg; }));
  }

  // Whether the kernel needs the address of Arg: an integer use of a derived
  // pointer, or a comparison with a pointer that is not derived from Arg.
  bool needsAddress(function_ref<bool(Argument &)> IsBuffer) {
    return !IntUses.empty() || any_of(Compares, [&](ICmpInst *C) {
             return (C->isRelational() &&
                     any_of(C->operands(), [](Value *Op) {
                       return isa<ConstantPointerNull>(Op);
                     })) ||
                    any_of(C->operands(), [&](Value *Op) {
               return !isLocal(Op) && isBufferArgPtr(Op, IsBuffer);
             });
           });
  }

  void setFields(Instruction *Base, Instruction *Addr,
                 std::function<Value *(Value *)> ForeignAddr) {
    ArgBase = Base;
    ArgAddr = Addr;
    Foreign = std::move(ForeignAddr);
  }

  // The address of V, or null if V is not derived from Arg.
  Value *addressOf(Value *V) {
    return offsetOf(V, DL.getIndexType(Arg.getType()), true);
  }

  bool derives(Value *V) const {
    auto *I = dyn_cast<Instruction>(V);
    return V == &Arg || (I && Derived.contains(I));
  }

  ArrayRef<ICmpInst *> compares() { return Compares; }
  void forget(ICmpInst *C) { erase(Compares, C); }

  // Replaces the integer uses of derived pointers by their addresses.
  bool lowerIntegerUses() {
    Type *IdxTy = DL.getIndexType(Arg.getType());
    for (Instruction *I : IntUses) {
      Unsupported = I;
      Value *A = offsetOf(I->getOperand(0), IdxTy, true);
      if (!A)
        return false;
      IRBuilder<> B(I);
      Value *R = B.CreateZExtOrTrunc(A, I->getType());
      I->replaceUsesWithIf(R, [](Use &U) {
        auto *ITP = dyn_cast<IntToPtrInst>(U.getUser());
        return !ITP || ITP->getAddressSpace() == PhysicalAS;
      });
    }
    return true;
  }

  // Replaces the accesses through Arg with accesses to the buffer at Binding,
  // whose byte offset ArgBase holds. Returns false if they are not all
  // element accesses; the function may then contain dead index computations.
  bool run(Function &NewF, unsigned Binding) {
    Instruction *Base = ArgBase;
    Type *IdxTy = DL.getIndexType(Arg.getType());
    // Arg is aligned to its elements, so Base is a whole number of them.
    IRBuilder<> BB(Base->getNextNode());
    SmallDenseMap<uint64_t, Value *> BaseIdx;
    SmallVector<std::pair<Type *, Value *>, 8> Idx;
    for (Instruction *I : Accesses) {
      Type *T = accessType(I);
      uint64_t Size = DL.getTypeAllocSize(T);
      Unsupported = I;
      Value *Off = offsetOf(I->getOperand(pointerOperandIndex(I)), IdxTy);
      if (!Off)
        return false;
      if (Value *X = indexOf(Off, Size, I)) {
        Value *&BI = BaseIdx[Size];
        if (!BI)
          BI = BB.CreateLShr(Base, Log2_64(Size));
        Idx.emplace_back(
            T, match(X, m_Zero()) ? BI : IRBuilder<>(I).CreateAdd(BI, X));
      } else if (accessAlign(I) >= Size) {
        // The access is aligned, so a whole number of elements from the
        // buffer's start, if not provably from Arg.
        IRBuilder<> B(I);
        Idx.emplace_back(
            T, B.CreateLShr(B.CreateAdd(Base, B.CreateSExtOrTrunc(
                                                  Off, Base->getType())),
                            Log2_64(Size)));
      } else {
        return false;
      }
    }
    SmallVector<Value *, 4> Cmps;
    for (ICmpInst *Cmp : Compares) {
      Unsupported = Cmp;
      Value *New = compareOffsets(Cmp, Base, IdxTy);
      if (!New)
        return false;
      Cmps.push_back(New);
    }
    LLVMContext &C = Arg.getContext();
    BasicBlock &Entry = NewF.getEntryBlock();
    IRBuilder<> B(&Entry, Entry.getFirstInsertionPt());
    // One view of the buffer per access type, named
    // "<kernel>.<argument number>[~<view>][.<argument name>]"; an unused
    // argument still binds.
    SmallDenseMap<Type *, Value *> Handles;
    auto HandleFor = [&](Type *T) {
      Value *&H = Handles[T];
      if (H)
        return H;
      std::string Name = (NewF.getName() + "." + Twine(Arg.getArgNo())).str();
      if (unsigned View = Handles.size() - 1)
        Name += "~" + std::to_string(View);
      if (Arg.hasName())
        Name += ("." + Arg.getName()).str();
      auto *NameGV = new GlobalVariable(
          *NewF.getParent(), ArrayType::get(B.getInt8Ty(), Name.size() + 1),
          /*isConstant=*/true, GlobalValue::PrivateLinkage,
          ConstantDataArray::getString(C, Name), ".str." + Name, nullptr,
          GlobalValue::NotThreadLocal, /*AddressSpace=*/0);
      return H = B.CreateIntrinsic(
                 TargetExtType::get(C, "spirv.VulkanBuffer",
                                    {ArrayType::get(T, 0)},
                                    {/*StorageBuffer=*/12, /*writable=*/1}),
                 Intrinsic::spv_resource_handlefrombinding,
                 {B.getInt32(0), B.getInt32(Binding), B.getInt32(1),
                  B.getInt32(0), NameGV});
    };
    Type *PtrTy = PointerType::get(C, /*StorageBuffer=*/11);
    if (Accesses.empty()) {
      Value *H = HandleFor(Type::getInt32Ty(C));
      // Without a use the binding is dropped, and the runtime would take the
      // two-word field of an argument used only for its address or a null
      // compare for a struct.
      if (ArgAddr || !Compares.empty()) {
        Value *P = B.CreateIntrinsic(PtrTy, Intrinsic::spv_resource_getpointer,
                                     {H, B.getInt64(0)});
        B.CreateLoad(B.getInt32Ty(), P)->setVolatile(true);
      }
    }
    for (auto [I, TX] : zip(Accesses, Idx)) {
      Value *P = IRBuilder<>(I).CreateIntrinsic(
          PtrTy, Intrinsic::spv_resource_getpointer,
          {HandleFor(TX.first), TX.second});
      I->setOperand(pointerOperandIndex(I), P);
    }
    for (auto [Cmp, New] : zip(Compares, Cmps)) {
      Cmp->replaceAllUsesWith(New);
      Cmp->eraseFromParent();
    }
    return true;
  }

  // The derived pointers, which only each other use once every argument ran;
  // an instruction mixing arguments is derived from each of them.
  ArrayRef<Instruction *> derived() { return Derived.getArrayRef(); }
};
} // namespace

namespace {
// Rewrites a kernel that loads pointers to buffer memory from memory: every
// such pointer becomes its 64-bit address, and every access through one an
// access through a physical storage buffer pointer made from the address.
class PhysicalPointerLowering {
  Function &F;
  const DataLayout &DL;
  Type *I64;
  // A handle: an address may be an instruction run() replaces.
  DenseMap<Value *, WeakTrackingVH> Addr;

  static bool isBufferPtr(const Value *V) {
    return V->getType()->isPointerTy() &&
           is_contained({1u, 4u}, V->getType()->getPointerAddressSpace());
  }

  // The address pointer V holds, or null.
  Value *addressOf(Value *V) {
    if (isa<ConstantPointerNull>(V))
      return ConstantInt::get(I64, 0);
    if (isa<PoisonValue, UndefValue>(V))
      return PoisonValue::get(I64);
    if (auto It = Addr.find(V); It != Addr.end())
      return It->second;
    if (isa<Argument>(V)) {
      BasicBlock &Entry = F.getEntryBlock();
      Value *A = IRBuilder<>(&Entry, Entry.getFirstInsertionPt())
                     .CreatePtrToInt(V, I64);
      Addr[V] = A;
      return A;
    }
    // A field of a null struct pointer, as SPARTA's recombination has, in
    // either of the forms it folds to.
    if (auto *CE = dyn_cast<ConstantExpr>(V)) {
      if (CE->getOpcode() == Instruction::IntToPtr)
        if (auto *C = dyn_cast<ConstantInt>(CE->getOperand(0)))
          return ConstantInt::get(I64, C->getZExtValue());
      if (auto *G = dyn_cast<GEPOperator>(CE);
          G && isa<ConstantPointerNull>(G->getPointerOperand())) {
        APInt Off(DL.getIndexTypeSizeInBits(V->getType()), 0);
        if (G->accumulateConstantOffset(DL, Off))
          return ConstantInt::get(I64, Off.getSExtValue());
      }
    }
    auto *I = dyn_cast<Instruction>(V);
    if (!I)
      return nullptr;
    IRBuilder<> B(I);
    // A value of unreachable code may use itself.
    Addr[V] = nullptr;
    Value *A = nullptr;
    if (auto *Sel = dyn_cast<SelectInst>(I)) {
      Value *T = addressOf(Sel->getTrueValue());
      Value *E = T ? addressOf(Sel->getFalseValue()) : nullptr;
      if (E)
        A = B.CreateSelect(Sel->getCondition(), T, E);
    } else if (auto *Fr = dyn_cast<FreezeInst>(I)) {
      if (Value *Op = addressOf(Fr->getOperand(0)))
        A = B.CreateFreeze(Op);
    } else if (auto *ASC = dyn_cast<AddrSpaceCastInst>(I)) {
      if (isBufferPtr(ASC->getPointerOperand()))
        A = addressOf(ASC->getPointerOperand());
    } else if (auto *ITP = dyn_cast<IntToPtrInst>(I)) {
      A = B.CreateZExtOrTrunc(ITP->getOperand(0), I64);
    } else if (auto *G = dyn_cast<GetElementPtrInst>(I)) {
      Value *Base = addressOf(G->getPointerOperand());
      Value *Off = Base ? gepByteOffset(DL, cast<GEPOperator>(G), I64, G)
                        : nullptr;
      if (Off)
        A = B.CreateAdd(Base, Off);
    } else if (auto *L = dyn_cast<LoadInst>(I)) {
      auto *NL = B.CreateAlignedLoad(I64, L->getPointerOperand(), L->getAlign(),
                                     L->isVolatile());
      NL->setAtomic(L->getOrdering(), L->getSyncScopeID());
      A = NL;
    }
    Addr[V] = A;
    return A;
  }

  // Replaces a floating-point RMW with a compare-exchange loop on its bits:
  // not every device has the float atomics, and the runtime lowers them for
  // storage buffer bindings only.
  void expandFloatRMW(AtomicRMWInst *RMW) {
    LLVMContext &C = F.getContext();
    Type *FT = RMW->getType();
    Type *IT = IntegerType::get(C, FT->getPrimitiveSizeInBits());
    Value *Ptr = RMW->getPointerOperand();
    BasicBlock *BB = RMW->getParent();
    BasicBlock *Exit = BB->splitBasicBlock(RMW->getIterator());
    BasicBlock *Loop = BasicBlock::Create(C, "", &F, Exit);
    BB->getTerminator()->eraseFromParent();
    IRBuilder<> B(BB);
    Value *Init = B.CreateAlignedLoad(IT, Ptr, RMW->getAlign());
    B.CreateBr(Loop);
    B.SetInsertPoint(Loop);
    PHINode *Old = B.CreatePHI(IT, 2);
    Old->addIncoming(Init, BB);
    Value *OldF = B.CreateBitCast(Old, FT);
    Value *New = B.CreateBitCast(
        buildAtomicRMWValue(RMW->getOperation(), B, OldF, RMW->getValOperand()),
        IT);
    Value *Pair = B.CreateAtomicCmpXchg(
        Ptr, Old, New, RMW->getAlign(), RMW->getOrdering(),
        AtomicCmpXchgInst::getStrongestFailureOrdering(RMW->getOrdering()),
        RMW->getSyncScopeID());
    Old->addIncoming(B.CreateExtractValue(Pair, 0), Loop);
    B.CreateCondBr(B.CreateExtractValue(Pair, 1), Exit, Loop);
    RMW->replaceAllUsesWith(OldF);
    RMW->eraseFromParent();
  }

public:
  PhysicalPointerLowering(Function &F)
      : F(F), DL(F.getDataLayout()), I64(Type::getInt64Ty(F.getContext())) {}

  static bool needed(Function &F) {
    return any_of(instructions(F), [](Instruction &I) {
      return isa<LoadInst>(I) && isBufferPtr(&I);
    });
  }

  // Returns the instruction it cannot lower, or null.
  Instruction *run() {
    SmallVector<AtomicRMWInst *, 4> FloatRMWs;
    for (Instruction &I : instructions(F))
      if (auto *RMW = dyn_cast<AtomicRMWInst>(&I);
          RMW && RMW->isFloatingPointOperation() &&
          isBufferPtr(RMW->getPointerOperand()))
        FloatRMWs.push_back(RMW);
    for (AtomicRMWInst *RMW : FloatRMWs)
      expandFloatRMW(RMW);
    SmallVector<Instruction *, 32> Ptrs;
    for (Instruction &I : instructions(F))
      if (isBufferPtr(&I))
        Ptrs.push_back(&I);
    // Every loop of pointers goes through a phi: give the phis their address
    // first, so the order the values are visited in does not matter.
    SmallVector<std::pair<PHINode *, PHINode *>, 8> Phis;
    for (Instruction *I : Ptrs)
      if (auto *Phi = dyn_cast<PHINode>(I)) {
        auto *NP = IRBuilder<>(Phi).CreatePHI(I64, Phi->getNumIncomingValues());
        Addr[Phi] = NP;
        Phis.push_back({Phi, NP});
      }
    for (Instruction *I : Ptrs)
      if (!addressOf(I))
        return I;
    for (auto [Phi, NP] : Phis)
      for (auto [In, BB] : zip(Phi->incoming_values(), Phi->blocks())) {
        Value *A = addressOf(In);
        if (!A)
          return Phi;
        NP->addIncoming(A, BB);
      }
    Type *PhysTy = PointerType::get(F.getContext(), PhysicalAS);
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      if (isBufferPtr(&I))
        continue;
      IRBuilder<> B(&I);
      if (auto *St = dyn_cast<StoreInst>(&I);
          St && isBufferPtr(St->getValueOperand())) {
        Value *A = addressOf(St->getValueOperand());
        if (!A)
          return &I;
        St->setOperand(0, A);
      }
      if (unsigned Idx = pointerOperandIndex(&I);
          Idx != ~0u && isBufferPtr(I.getOperand(Idx))) {
        Type *T = accessType(&I);
        Value *A = addressOf(I.getOperand(Idx));
        if (!A || !isPlainDataTy(T) || !isPowerOf2_64(DL.getTypeAllocSize(T)))
          return &I;
        I.setOperand(Idx, B.CreateIntToPtr(A, PhysTy));
        // Other invocations write this memory between barriers, and a
        // physical pointer cannot be decorated Coherent. Atomics need none, and
        // their Volatile semantics requires the Vulkan memory model.
        if (auto *L = dyn_cast<LoadInst>(&I); L && !L->isAtomic())
          L->setVolatile(true);
        else if (auto *St = dyn_cast<StoreInst>(&I); St && !St->isAtomic())
          St->setVolatile(true);
      } else if (auto *Cmp = dyn_cast<ICmpInst>(&I);
                 Cmp && any_of(Cmp->operands(), isBufferPtr)) {
        Value *L = addressOf(Cmp->getOperand(0));
        Value *R = L ? addressOf(Cmp->getOperand(1)) : nullptr;
        if (!R)
          return &I;
        Cmp->replaceAllUsesWith(B.CreateICmp(Cmp->getPredicate(), L, R));
        Cmp->eraseFromParent();
      } else if (isa<PtrToIntInst, PtrToAddrInst>(I) &&
                 isBufferPtr(I.getOperand(0)) && !isa<Argument>(I.getOperand(0))) {
        Value *A = addressOf(I.getOperand(0));
        if (!A)
          return &I;
        I.replaceAllUsesWith(B.CreateZExtOrTrunc(A, I.getType()));
        I.eraseFromParent();
      }
    }
    for (Instruction *I : Ptrs)
      for (User *U : I->users())
        if (!isBufferPtr(U))
          return cast<Instruction>(U);
    for (Instruction *I : Ptrs)
      I->replaceAllUsesWith(PoisonValue::get(I->getType()));
    for (Instruction *I : Ptrs)
      I->eraseFromParent();
    return nullptr;
  }
};
} // namespace

// Shared memory pointers have no OpSelect, OpPhi or comparison without
// VariablePointers, so those between offsets of one addrspace(3) variable
// become selects, phis and comparisons of offsets.
static void selectSharedOffsets(Function &F) {
  const DataLayout &DL = F.getDataLayout();
  Type *I64 = Type::getInt64Ty(F.getContext());
  auto IsShared = [](const Value *V) {
    return V->getType()->isPointerTy() &&
           V->getType()->getPointerAddressSpace() == /*Workgroup=*/3;
  };
  // Whether V is null or an offset of the variable GV, which is set on the way.
  SmallPtrSet<Value *, 8> Phis;
  std::function<bool(Value *, GlobalVariable *&)> FindVar =
      [&](Value *V, GlobalVariable *&GV) {
        if (isa<ConstantPointerNull, UndefValue>(V))
          return true;
        // A loop's phi is checked once.
        if (auto *Phi = dyn_cast<PHINode>(V))
          return !Phis.insert(Phi).second ||
                 all_of(Phi->incoming_values(),
                        [&](Value *In) { return FindVar(In, GV); });
        if (auto *G = dyn_cast<GlobalVariable>(V)) {
          if (GV && GV != G)
            return false;
          GV = G;
          return true;
        }
        if (auto *G = dyn_cast<GEPOperator>(V))
          return FindVar(G->getPointerOperand(), GV);
        auto *Sel = dyn_cast<SelectInst>(V);
        return Sel && FindVar(Sel->getTrueValue(), GV) &&
               FindVar(Sel->getFalseValue(), GV);
      };
  // One more than V's byte offset in its variable; zero for null.
  DenseMap<Value *, Value *> Offsets;
  std::function<Value *(Value *, Instruction *)> Offset =
      [&](Value *V, Instruction *At) -> Value * {
    if (isa<ConstantPointerNull>(V))
      return ConstantInt::get(I64, 0);
    if (isa<UndefValue>(V))
      return PoisonValue::get(I64);
    if (isa<GlobalVariable>(V))
      return ConstantInt::get(I64, 1);
    if (Value *O = Offsets.lookup(V))
      return O;
    if (auto *I = dyn_cast<Instruction>(V))
      At = I;
    Value *O;
    if (auto *Phi = dyn_cast<PHINode>(V)) {
      PHINode *New =
          IRBuilder<>(Phi).CreatePHI(I64, Phi->getNumIncomingValues());
      Offsets[V] = New; // Before the incoming values, which may use it.
      for (auto [In, BB] : zip(Phi->incoming_values(), Phi->blocks()))
        New->addIncoming(Offset(In, BB->getTerminator()), BB);
      return New;
    }
    if (auto *Sel = dyn_cast<SelectInst>(V)) {
      Value *T = Offset(Sel->getTrueValue(), At);
      Value *E = Offset(Sel->getFalseValue(), At);
      O = IRBuilder<>(At).CreateSelect(Sel->getCondition(), T, E);
    } else {
      auto *G = cast<GEPOperator>(V);
      Value *Base = Offset(G->getPointerOperand(), At);
      O = IRBuilder<>(At).CreateAdd(Base, gepByteOffset(DL, G, I64, At));
    }
    Offsets[V] = O;
    return O;
  };
  SmallVector<ICmpInst *, 8> Compares;
  SmallVector<Instruction *, 8> Selects;
  for (Instruction &I : instructions(F)) {
    GlobalVariable *GV = nullptr;
    Phis.clear();
    if (auto *Cmp = dyn_cast<ICmpInst>(&I)) {
      Value *L = Cmp->getOperand(0), *R = Cmp->getOperand(1);
      if (IsShared(L) && FindVar(L, GV) && FindVar(R, GV))
        Compares.push_back(Cmp);
    } else if (isa<SelectInst>(I) && IsShared(&I) && FindVar(&I, GV) && GV) {
      Selects.push_back(&I);
    } else if (isa<PHINode>(I) && IsShared(&I) && FindVar(&I, GV) && GV) {
      // Only a byte array can be indexed by the offset the phi becomes.
      auto *AT = dyn_cast<ArrayType>(GV->getValueType());
      if (AT && AT->getElementType()->isIntegerTy(8))
        Selects.push_back(&I);
    }
  }
  for (ICmpInst *Cmp : Compares) {
    Value *L = Offset(Cmp->getOperand(0), Cmp);
    Value *R = Offset(Cmp->getOperand(1), Cmp);
    Cmp->replaceAllUsesWith(
        IRBuilder<>(Cmp).CreateICmp(Cmp->getPredicate(), L, R));
    Cmp->eraseFromParent();
  }
  SmallVector<std::pair<Instruction *, Value *>, 8> Pointers;
  for (Instruction *Sel : Selects) {
    GlobalVariable *GV = nullptr;
    Phis.clear();
    FindVar(Sel, GV);
    Value *O = Offset(Sel, Sel);
    IRBuilder<> B(Sel);
    if (isa<PHINode>(Sel))
      B.SetInsertPoint(Sel->getParent(), Sel->getParent()->getFirstInsertionPt());
    Pointers.push_back({Sel, B.CreateGEP(B.getInt8Ty(), GV,
                                         B.CreateSub(O, B.getInt64(1)))});
  }
  for (auto [Sel, Ptr] : Pointers)
    Sel->replaceAllUsesWith(Ptr);
  for (auto [Sel, Ptr] : Pointers)
    Sel->eraseFromParent();
}

// Whether type T, value V, or a constant V uses, holds a pointer to module
// globals or generic memory, which have no Vulkan storage class.
static bool hasUnsupportedPtrTy(Type *T) {
  if (auto *PT = dyn_cast<PointerType>(T))
    return is_contained({1u, 2u, 4u}, PT->getAddressSpace());
  return any_of(T->subtypes(), hasUnsupportedPtrTy);
}

static bool usesUnsupportedPtr(const Value *V) {
  if (hasUnsupportedPtrTy(V->getType()))
    return true;
  if (auto *GA = dyn_cast<GlobalAlias>(V))
    if (const GlobalObject *O = GA->getAliaseeObject())
      V = O;
  // The backend gives each function its own copy of an addrspace(0) global;
  // dynamic shared memory is a declared addrspace(3) array.
  if (auto *GV = dyn_cast<GlobalVariable>(V))
    return hasUnsupportedPtrTy(GV->getValueType()) ||
           (GV->getAddressSpace() == 0 && !GV->isConstant()) ||
           (GV->getAddressSpace() == 3 && GV->isDeclaration());
  if (auto *GEP = dyn_cast<GEPOperator>(V);
      GEP && hasUnsupportedPtrTy(GEP->getSourceElementType()))
    return true;
  auto *C = dyn_cast<Constant>(V);
  return C && !isa<GlobalValue>(C) && any_of(C->operands(), usesUnsupportedPtr);
}

// Returns why a shader cannot express G's static call tree, or "" if it can.
// Path holds the functions on the current call path, Done those checked.
static std::string findUnsupported(Function &G,
                                   SmallPtrSetImpl<Function *> &Path,
                                   SmallPtrSetImpl<Function *> &Done) {
  if (Done.contains(&G))
    return "";
  // Vulkan forbids recursion.
  if (!Path.insert(&G).second)
    return ("recursive call to " + G.getName()).str();
  for (Instruction &I : instructions(G)) {
    auto *AI = dyn_cast<AllocaInst>(&I);
    if (usesUnsupportedPtr(&I) || any_of(I.operands(), usesUnsupportedPtr) ||
        (AI && hasUnsupportedPtrTy(AI->getAllocatedType()))) {
      std::string What = I.getOpcodeName();
      for (Value *Op : I.operands())
        if (auto *GV = dyn_cast<GlobalVariable>(getUnderlyingObject(Op)))
          What = ("@" + GV->getName()).str();
      return "unsupported global or generic pointer in " + What;
    }
    auto *CB = dyn_cast<CallBase>(&I);
    if (!CB)
      continue;
    if (CB->isInlineAsm())
      return "inline assembly";
    auto *Callee = dyn_cast<Function>(
        CB->getCalledOperand()->stripPointerCastsAndAliases());
    if (!Callee)
      return "indirect call";
    if (Callee->isIntrinsic())
      continue;
    // An entry point cannot be called; lowered kernels are entry points.
    if (Callee->getCallingConv() == CallingConv::SPIR_KERNEL ||
        Callee->hasFnAttribute("hlsl.shader"))
      return ("call to kernel " + Callee->getName()).str();
    if (Callee->isDeclaration()) {
      // Builtins the backend lowers to instructions, except extended ones,
      // which it lowers for OpenCL.std only; Vulkan has no linking.
      std::string Demangled =
          getOclOrSpirvBuiltinDemangledName(Callee->getName());
      const auto Set = SPIRV::InstructionSet::GLSL_std_450;
      if (!Demangled.empty() && SPIRV::isBuiltinCall(Demangled, Set) &&
          std::get<0>(SPIRV::mapBuiltinToOpcode(Demangled, Set)) !=
              SPIRV::Extended)
        continue;
      return ("call to undefined function " + Callee->getName()).str();
    }
    if (std::string Msg = findUnsupported(*Callee, Path, Done); !Msg.empty())
      return Msg;
  }
  Path.erase(&G);
  Done.insert(&G);
  return "";
}

// T with each pointer to buffer memory replaced by an address of its size.
static Type *addressTy(Type *T) {
  if (auto *PT = dyn_cast<PointerType>(T))
    return is_contained({1u, 4u}, PT->getAddressSpace())
               ? Type::getInt64Ty(T->getContext())
               : T;
  if (auto *AT = dyn_cast<ArrayType>(T))
    return ArrayType::get(addressTy(AT->getElementType()),
                          AT->getNumElements());
  auto *ST = dyn_cast<StructType>(T);
  if (!ST)
    return T;
  SmallVector<Type *, 8> Elts;
  for (Type *E : ST->elements())
    Elts.push_back(addressTy(E));
  if (equal(Elts, ST->elements()))
    return T;
  return StructType::get(T->getContext(), Elts, ST->isPacked());
}

// Once PhysicalPointerLowering has made the loads and stores of such pointers
// addresses, the types of shared variables and their GEPs say so too.
static void storeAddressesInShared(Function &F) {
  Module &M = *F.getParent();
  for (GlobalVariable &GV : make_early_inc_range(M.globals())) {
    if (GV.getAddressSpace() != /*Workgroup=*/3 || GV.isDeclaration())
      continue;
    // A constant GEP keeps the old type.
    convertUsersOfConstantsToInstructions({&GV}, &F);
    Type *T = addressTy(GV.getValueType());
    if (T == GV.getValueType())
      continue;
    auto *New = new GlobalVariable(
        M, T, GV.isConstant(), GV.getLinkage(), PoisonValue::get(T), "", &GV,
        GV.getThreadLocalMode(), GV.getAddressSpace());
    New->copyAttributesFrom(&GV);
    New->copyMetadata(&GV, 0);
    New->takeName(&GV);
    GV.replaceAllUsesWith(New);
    GV.eraseFromParent();
  }
  for (Instruction &I : instructions(F))
    if (auto *G = dyn_cast<GetElementPtrInst>(&I)) {
      G->setSourceElementType(addressTy(G->getSourceElementType()));
      G->setResultElementType(addressTy(G->getResultElementType()));
    }
}

// Stores of a pointer to global memory store its address instead, which the
// host reads back as the pointer.
static void storePointersAsAddresses(Function &F,
                                     function_ref<bool(Argument &)> IsBuffer) {
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    auto *St = dyn_cast<StoreInst>(&I);
    if (!St || !St->getValueOperand()->getType()->isPointerTy() ||
        St->getPointerAddressSpace() != /*CrossWorkgroup=*/1 ||
        !isBufferArgPtr(St->getValueOperand(), IsBuffer))
      continue;
    IRBuilder<> B(St);
    Type *IntTy = B.getIntNTy(
        F.getParent()->getDataLayout().getPointerTypeSizeInBits(
            St->getValueOperand()->getType()));
    Value *A = B.CreatePtrToInt(St->getValueOperand(), IntTy);
    StoreInst *New = B.CreateAlignedStore(A, St->getPointerOperand(),
                                          St->getAlign(), St->isVolatile());
    New->copyMetadata(*St);
    St->eraseFromParent();
  }
}

// A load through a choice of two locals becomes a choice of two loads, so that
// each local is addressed on its own.
static void splitLoadsOfLocalSelects(Function &F) {
  const DataLayout &DL = F.getDataLayout();
  SmallVector<SelectInst *, 8> Selects;
  for (Instruction &I : instructions(F))
    if (auto *Sel = dyn_cast<SelectInst>(&I);
        Sel && Sel->getType()->isPointerTy() && !Sel->use_empty())
      Selects.push_back(Sel);
  for (SelectInst *Sel : Selects) {
    Value *T = Sel->getTrueValue(), *E = Sel->getFalseValue();
    if (!all_of(Sel->users(), [&](User *U) {
          auto *L = dyn_cast<LoadInst>(U);
          return L && L->isSimple() && L->getType()->isSingleValueType() &&
                 all_of(ArrayRef<Value *>{T, E}, [&](Value *P) {
                   return isa<AllocaInst>(getUnderlyingObject(P)) &&
                          isDereferenceableAndAlignedPointer(P, L->getType(),
                                                             L->getAlign(), DL);
                 });
        }))
      continue;
    for (User *U : make_early_inc_range(Sel->users())) {
      auto *L = cast<LoadInst>(U);
      IRBuilder<> B(L);
      Value *LT = B.CreateAlignedLoad(L->getType(), T, L->getAlign());
      Value *LE = B.CreateAlignedLoad(L->getType(), E, L->getAlign());
      L->replaceAllUsesWith(B.CreateSelect(Sel->getCondition(), LT, LE));
      L->eraseFromParent();
    }
    Sel->eraseFromParent();
  }
}

// A phi of one local and null, only dereferenced, is that local: the null path
// cannot reach a load or store.
static void forwardPhisOfLocalOrNull(Function &F) {
  DominatorTree DT(F);
  std::function<bool(Value *)> Dereferenced = [&](Value *V) {
    return all_of(V->users(), [&](User *U) {
      if (auto *G = dyn_cast<GetElementPtrInst>(U))
        return Dereferenced(G);
      return getLoadStorePointerOperand(U) == V;
    });
  };
  SmallVector<PHINode *, 8> Phis;
  for (BasicBlock &BB : F)
    for (PHINode &Phi : BB.phis())
      if (Phi.getType()->isPointerTy())
        Phis.push_back(&Phi);
  for (PHINode *Phi : Phis) {
    Value *Local = nullptr;
    if (!all_of(Phi->incoming_values(), [&](Value *V) {
          if (isa<ConstantPointerNull, UndefValue>(V))
            return true;
          if (Local && Local != V)
            return false;
          Local = V;
          return true;
        }))
      continue;
    auto *I = dyn_cast_or_null<Instruction>(Local);
    if (!I || !isa<AllocaInst>(getUnderlyingObject(I)) || !Dereferenced(Phi))
      continue;
    if (!DT.dominates(I, Phi)) {
      // A constant offset into a local can be computed again here.
      auto *G = dyn_cast<GetElementPtrInst>(I);
      auto *AI = G ? dyn_cast<AllocaInst>(G->getPointerOperand()) : nullptr;
      if (!AI || !AI->isStaticAlloca() || !G->hasAllConstantIndices())
        continue;
      I = G->clone();
      I->insertBefore(Phi->getParent()->getFirstInsertionPt());
    }
    Phi->replaceAllUsesWith(I);
    Phi->eraseFromParent();
  }
}

// A struct local indexed by a variable byte stride, a scalar local indexed at
// run time, or a shared byte array stepped through byte by byte, has no access
// chain: address it as one byte array, indexed by the byte offset, which the
// pointer cast legalizer handles.
static void addressByByteOffset(Function &F) {
  const DataLayout &DL = F.getDataLayout();
  SmallVector<Value *, 4> Bases;
  for (Instruction &I : instructions(F))
    if (auto *AI = dyn_cast<AllocaInst>(&I);
        AI && AI->isStaticAlloca() && !AI->isArrayAllocation() &&
        (AI->getAllocatedType()->isStructTy() ||
         AI->getAllocatedType()->isIntegerTy() ||
         AI->getAllocatedType()->isFloatingPointTy()))
      Bases.push_back(AI);
  for (GlobalVariable &GV : F.getParent()->globals())
    if (auto *AT = dyn_cast<ArrayType>(GV.getValueType());
        AT && AT->getElementType()->isIntegerTy(8) &&
        GV.getAddressSpace() == /*Workgroup=*/3) {
      // A constant address of it is a user too.
      convertUsersOfConstantsToInstructions({&GV}, &F);
      Bases.push_back(&GV);
    }
  for (Value *Base : Bases) {
    auto *AI = dyn_cast<AllocaInst>(Base);
    SmallVector<Value *, 32> Ptrs{Base};
    SmallVector<Use *, 32> Accesses;
    SmallVector<Instruction *, 4> Lifetimes;
    bool ByteStride = false, Simple = true;
    for (unsigned N = 0; N < Ptrs.size(); ++N)
      for (Use &U : Ptrs[N]->uses()) {
        auto *I = dyn_cast<Instruction>(U.getUser());
        // Other kernels share a global, by instruction or constant address.
        if (I ? I->getFunction() != &F : isa<ConstantExpr>(U.getUser()))
          continue;
        if (auto *G = dyn_cast_or_null<GetElementPtrInst>(I)) {
          Type *Stride = G->getSourceElementType();
          if (auto *AT = dyn_cast<ArrayType>(Stride); AI && AT)
            Stride = AT->getElementType();
          // A scalar has nothing to index, whatever the stride.
          bool Scalar = AI && !AI->getAllocatedType()->isStructTy();
          ByteStride |= (Scalar || Stride->isIntegerTy(8)) &&
                        (!AI || !G->hasAllConstantIndices());
          // Elements of a byte array do not chain: a step from a step.
          ByteStride |= !AI && G->getPointerOperand() != Base;
          Ptrs.push_back(G);
        } else if (I && (isa<LoadInst>(I) || isa<StoreInst>(I)) &&
                   U.getOperandNo() == pointerOperandIndex(I)) {
          Accesses.push_back(&U);
        } else if (I && I->isLifetimeStartOrEnd()) {
          Lifetimes.push_back(I);
        } else {
          Simple = false;
        }
      }
    if (!ByteStride || !Simple)
      continue;
    // Optional hints, and they do not apply to the new byte array.
    for (Instruction *I : Lifetimes)
      I->eraseFromParent();
    IRBuilder<> B(F.getContext());
    Type *IdxTy = DL.getIndexType(Base->getType());
    Type *BytesTy;
    Value *Bytes = Base;
    if (AI) {
      BytesTy = ArrayType::get(B.getInt8Ty(),
                               DL.getTypeAllocSize(AI->getAllocatedType()));
      B.SetInsertPoint(AI);
      AllocaInst *New = B.CreateAlloca(BytesTy, AI->getAddressSpace());
      New->setAlignment(AI->getAlign());
      Bytes = New;
    } else {
      BytesTy = cast<GlobalVariable>(Base)->getValueType();
    }
    DenseMap<Value *, Value *> Offset{{Base, ConstantInt::get(IdxTy, 0)}};
    // Ptrs lists every GEP after its base.
    for (Value *P : drop_begin(Ptrs)) {
      auto *G = cast<GetElementPtrInst>(P);
      Value *Off = gepByteOffset(DL, cast<GEPOperator>(G), IdxTy, G);
      assert(Off && "GEP of a fixed size type has a byte offset");
      B.SetInsertPoint(G);
      Offset[G] = B.CreateAdd(Offset.lookup(G->getPointerOperand()), Off);
    }
    for (Use *U : Accesses) {
      B.SetInsertPoint(cast<Instruction>(U->getUser()));
      // Not folded at offset 0: the access would then retype the array.
      U->set(B.Insert(GetElementPtrInst::CreateInBounds(
          BytesTy, Bytes,
          {ConstantInt::get(IdxTy, 0), Offset.lookup(U->get())})));
    }
    for (Value *P : reverse(Ptrs))
      if (auto *I = dyn_cast<Instruction>(P); I && I->use_empty())
        I->eraseFromParent();
  }
}

static void lowerKernel(Function &F, ArrayRef<unsigned> FPWidths) {
  Module &M = *F.getParent();
  LLVMContext &C = M.getContext();
  const DataLayout &DL = M.getDataLayout();

  Function *NewF =
      Function::Create(FunctionType::get(Type::getVoidTy(C), false),
                       F.getLinkage(), F.getAddressSpace(), "", &M);
  NewF->copyAttributesFrom(&F);
  NewF->setSubprogram(F.getSubprogram());
  if (MDNode *WGSize = F.getMetadata("reqd_work_group_size"))
    NewF->setMetadata("reqd_work_group_size", WGSize);
  NewF->setAttributes(AttributeList::get(C, F.getAttributes().getFnAttrs(),
                                         AttributeSet(), {}));
  NewF->removeFnAttr(Attribute::Memory);
  NewF->removeFnAttr(Attribute::AllocSize);
  NewF->setCallingConv(CallingConv::SPIR_FUNC);
  NewF->addFnAttr("hlsl.shader", "compute");
  // The launch's block size, given as spec constants 0-2.
  if (!NewF->hasFnAttribute("hlsl.numthreads") &&
      !NewF->hasMetadata("reqd_work_group_size"))
    NewF->addFnAttr("spirv.workgroup-size-spec-ids", "0,1,2");
  NewF->takeName(&F);
  NewF->splice(NewF->begin(), &F);

  // Every argument is a push constant field: a scalar its value, a pointer
  // its byte offset into the buffer the runtime binds for it.
  SmallVector<Type *, 8> FieldTys;
  GlobalVariable *PC = nullptr;
  // Leave an empty body so the module, including aliases of the kernel, stays
  // valid after the diagnostic.
  auto Fail = [&](const Twine &Msg) {
    C.diagnose(DiagnosticInfoUnsupported(
        *NewF, Msg, DiagnosticLocation(),
        DeferUnsupported ? DS_Warning : DS_Error));
    if (DeferUnsupported) {
      Function *Err = Function::Create(
          FunctionType::get(Type::getVoidTy(C), false),
          GlobalValue::ExternalLinkage,
          "__hipspv_error: in function " + NewF->getName() + ": " + Msg, M);
      Err->addFnAttr("hlsl.shader", "compute");
      Err->addFnAttr("hlsl.numthreads", "1,1,1");
      ReturnInst::Create(C, BasicBlock::Create(C, "", Err));
    }
    GlobalValue::LinkageTypes Linkage = NewF->getLinkage();
    NewF->deleteBody();
    NewF->setLinkage(Linkage);
    ReturnInst::Create(C, BasicBlock::Create(C, "", NewF));
    if (PC)
      PC->eraseFromParent();
    F.replaceAllUsesWith(NewF);
    F.eraseFromParent();
  };
  // Execution modes requested for a kernel are kernel modes.
  if (NamedMDNode *EM = M.getNamedMetadata("spirv.ExecutionMode"))
    for (const MDNode *N : EM->operands())
      if (N->getNumOperands() &&
          mdconst::dyn_extract_or_null<Function>(N->getOperand(0)) == &F)
        return Fail("unsupported spirv.ExecutionMode");
  auto IsBuffer = [](Argument &A) {
    return A.getType()->isPointerTy() && !A.hasByValAttr() &&
           A.getType()->getPointerAddressSpace() == /*CrossWorkgroup=*/1;
  };
  scalarizeUnalignedAccesses(*NewF);
  if (PhysicalPointerLowering::needed(*NewF)) {
    if (Instruction *I = PhysicalPointerLowering(*NewF).run())
      return Fail(Twine("unsupported use of a pointer loaded from memory by ") +
                  I->getOpcodeName());
    storeAddressesInShared(*NewF);
  }
  selectSharedOffsets(*NewF);
  storePointersAsAddresses(*NewF, IsBuffer);
  SmallVector<std::unique_ptr<BufferArgRewriter>, 8> Rewriters(F.arg_size());
  SmallVector<bool, 8> NeedAddr(F.arg_size()), Collected(F.arg_size());
  for (Argument &A : F.args())
    if (IsBuffer(A)) {
      auto &R = Rewriters[A.getArgNo()];
      R = std::make_unique<BufferArgRewriter>(DL, A);
      // A failure is reported at the argument's turn below.
      if ((Collected[A.getArgNo()] = R->collect()))
        NeedAddr[A.getArgNo()] = R->needsAddress(IsBuffer);
    }
  // A pointer argument whose address is used also passes it, after its offset.
  Type *AddrTy = StructType::get(C, {Type::getInt64Ty(C), Type::getInt64Ty(C)});
  for (Argument &A : F.args()) {
    if (IsBuffer(A))
      FieldTys.push_back(NeedAddr[A.getArgNo()] ? AddrTy : Type::getInt64Ty(C));
    else if (A.getType()->isIntegerTy(1) || isPlainDataTy(A.getType()))
      // Push constants have no booleans; a bool is passed as one byte.
      FieldTys.push_back(A.getType()->isIntegerTy(1) ? Type::getInt8Ty(C)
                                                     : A.getType());
    else if (A.hasByValAttr() && isPlainAggregate(A.getParamByValType()))
      FieldTys.push_back(unpackedTy(DL, A.getParamByValType()));
    else
      return Fail("unsupported argument " + Twine(A.getArgNo()));
  }
  // A load of each scalar field, the address of each aggregate one.
  SmallVector<Value *, 8> Fields;
  SmallVector<Instruction *, 8> AddrFields(F.arg_size());
  if (!FieldTys.empty()) {
    auto *PCTy = StructType::create(C, FieldTys, NewF->getName().str() + ".pc");
    BasicBlock &Entry = NewF->getEntryBlock();
    IRBuilder<> B(&Entry, Entry.getFirstInsertionPt());
    Value *Block;
    if (DL.getTypeAllocSize(PCTy) > 128) {
      // Beyond the push constant space Vulkan guarantees, the block is a
      // read-only storage buffer "<kernel>.args" after the pointer arguments'.
      std::string Name = (NewF->getName() + ".args").str();
      auto *NameGV = new GlobalVariable(
          M, ArrayType::get(B.getInt8Ty(), Name.size() + 1),
          /*isConstant=*/true, GlobalValue::PrivateLinkage,
          ConstantDataArray::getString(C, Name), ".str." + Name, nullptr,
          GlobalValue::NotThreadLocal, /*AddressSpace=*/0);
      Value *Handle = B.CreateIntrinsic(
          TargetExtType::get(C, "spirv.VulkanBuffer", {ArrayType::get(PCTy, 0)},
                             {/*StorageBuffer=*/12, /*writable=*/0}),
          Intrinsic::spv_resource_handlefrombinding,
          {B.getInt32(0), B.getInt32(count_if(F.args(), IsBuffer)),
           B.getInt32(1), B.getInt32(0), NameGV});
      Block = B.CreateIntrinsic(PointerType::get(C, /*StorageBuffer=*/11),
                                Intrinsic::spv_resource_getpointer,
                                {Handle, B.getInt64(0)});
    } else {
      PC = new GlobalVariable(M, PCTy, /*isConstant=*/false,
                              GlobalValue::ExternalLinkage,
                              /*Initializer=*/nullptr, NewF->getName() + ".pc",
                              nullptr, GlobalValue::NotThreadLocal,
                              /*PushConstant=*/13,
                              /*isExternallyInitialized=*/true);
      PC->setVisibility(GlobalValue::HiddenVisibility);
      Block = PC;
    }
    for (auto [I, T] : enumerate(FieldTys)) {
      Value *Addr = B.CreateStructGEP(PCTy, Block, I);
      if (NeedAddr[I]) {
        Type *I64 = B.getInt64Ty();
        Fields.push_back(B.CreateLoad(I64, B.CreateStructGEP(AddrTy, Addr, 0)));
        AddrFields[I] = B.CreateLoad(I64, B.CreateStructGEP(AddrTy, Addr, 1));
      } else {
        Fields.push_back(T->isAggregateType() ? Addr : B.CreateLoad(T, Addr));
      }
    }
  }
  auto FailUse = [&](BufferArgRewriter &R, Argument &A) {
    std::string Use;
    if (R.Unsupported)
      Use = std::string(" by ") + R.Unsupported->getOpcodeName();
    if (auto *CB = dyn_cast_or_null<CallBase>(R.Unsupported);
        CB && CB->getCalledFunction())
      Use += (" to " + CB->getCalledFunction()->getName()).str();
    return Fail("unsupported use of pointer argument " + Twine(A.getArgNo()) +
                Use);
  };
  // Addresses are used across arguments: first compare them, then the rest.
  SmallPtrSet<ICmpInst *, 4> Crossed;
  for (Argument &A : F.args()) {
    BufferArgRewriter *R = Rewriters[A.getArgNo()].get();
    if (!R)
      continue;
    if (!Collected[A.getArgNo()])
      return FailUse(*R, A);
    R->setFields(cast<Instruction>(Fields[A.getArgNo()]),
                 AddrFields[A.getArgNo()], [&, R](Value *V) -> Value * {
                   for (auto &Q : Rewriters)
                     // Asking non-owners to ask each other is factorial.
                     if (Q && Q.get() != R && Q->derives(V))
                       if (Value *Addr = Q->addressOf(V))
                         return Addr;
                   return nullptr;
                 });
  }
  for (auto &R : Rewriters)
    for (ICmpInst *Cmp : to_vector(R ? R->compares() : ArrayRef<ICmpInst *>())) {
      Value *Op[2] = {Cmp->getOperand(0), Cmp->getOperand(1)};
      if ((R->isLocal(Op[0]) && R->isLocal(Op[1])) || !Crossed.insert(Cmp).second)
        continue;
      Value *Addr[2] = {};
      for (auto [Slot, V] : zip(Addr, Op))
        for (auto &Q : Rewriters)
          if (Q && (Slot = Q->addressOf(V)))
            break;
      if (!Addr[0] || !Addr[1])
        continue;
      Cmp->replaceAllUsesWith(IRBuilder<>(Cmp).CreateICmp(
          Cmp->getPredicate(), Addr[0], Addr[1]));
      for (auto &Q : Rewriters)
        if (Q)
          Q->forget(Cmp);
      Cmp->eraseFromParent();
    }
  for (Argument &A : F.args())
    if (BufferArgRewriter *R = Rewriters[A.getArgNo()].get();
        R && !R->lowerIntegerUses())
      return FailUse(*R, A);
  unsigned Binding = 0;
  for (Argument &A : F.args()) {
    Value *Field = Fields[A.getArgNo()];
    if (A.hasByValAttr()) {
      // The kernel may write its copy; push constants are read-only.
      Type *T = A.getParamByValType();
      IRBuilder<> B(&*NewF->getEntryBlock().getFirstInsertionPt());
      AllocaInst *Copy = B.CreateAlloca(T, DL.getAllocaAddrSpace());
      Copy->setAlignment(DL.getPrefTypeAlign(T));
      if (auto *FieldI = dyn_cast<Instruction>(Field))
        B.SetInsertPoint(FieldI->getNextNode());
      SmallVector<Value *, 4> Idx{B.getInt32(0)};
      // The block's type: it has no padding where an unpacked member covers it.
      copyLeaves(B, FieldTys[A.getArgNo()], Field, Copy, Idx, T,
                 FieldTys[A.getArgNo()]);
      A.replaceAllUsesWith(Copy);
      continue;
    }
    if (!IsBuffer(A)) {
      auto *Load = cast<Instruction>(Field);
      A.replaceAllUsesWith(
          IRBuilder<>(Load->getNextNode()).CreateTrunc(Load, A.getType()));
      continue;
    }
    BufferArgRewriter &Rewriter = *Rewriters[A.getArgNo()];
    if (!Rewriter.run(*NewF, Binding++))
      return FailUse(Rewriter, A);
  }
  SetVector<Instruction *> Dead;
  for (auto &R : Rewriters)
    if (R)
      Dead.insert_range(R->derived());
  for (Instruction *I : Dead)
    I->replaceAllUsesWith(PoisonValue::get(I->getType()));
  for (Instruction *I : Dead)
    I->eraseFromParent();
  forwardPhisOfLocalOrNull(*NewF);
  splitLoadsOfLocalSelects(*NewF);
  addressByByteOffset(*NewF);
  SmallPtrSet<Function *, 8> Path, Done;
  if (std::string Msg = findUnsupported(*NewF, Path, Done); !Msg.empty())
    return Fail(Msg);
  // HIP keeps infinities, NaNs and signed zeros, which a Vulkan implementation
  // may otherwise assume absent, and denormals unless the kernel flushes them.
  NamedMDNode *EM = M.getOrInsertNamedMetadata("spirv.ExecutionMode");
  Type *I32 = Type::getInt32Ty(C);
  auto AddMode = [&](unsigned Mode, unsigned Width) {
    EM->addOperand(MDNode::get(
        C, {ValueAsMetadata::get(NewF),
            ConstantAsMetadata::get(ConstantInt::get(I32, Mode)),
            ConstantAsMetadata::get(ConstantInt::get(I32, Width))}));
  };
  for (unsigned Width : FPWidths) {
    AddMode(SPIRV::ExecutionMode::SignedZeroInfNanPreserve, Width);
    bool Flush =
        Width != 16 &&
        F.getDenormalMode(Width == 32 ? APFloat::IEEEsingle()
                                      : APFloat::IEEEdouble())
                .Output != DenormalMode::IEEE;
    AddMode(Flush ? SPIRV::ExecutionMode::DenormFlushToZero
                  : SPIRV::ExecutionMode::DenormPreserve,
            Width);
  }
  F.replaceAllUsesWith(NewF);
  F.eraseFromParent();
}

// __builtin_sqrtf may become a libm call, undefined without the device library
// (-nogpulib, which CMake's chipStar HIP support passes).
static bool lowerSqrtfLibcall(Module &M) {
  Function *F = M.getFunction("sqrtf");
  if (!F || !F->isDeclaration())
    return false;
  Type *FloatTy = Type::getFloatTy(M.getContext());
  if (F->getFunctionType() != FunctionType::get(FloatTy, {FloatTy}, false))
    return false;
  for (User *U : make_early_inc_range(F->users()))
    if (auto *CI = dyn_cast<CallInst>(U); CI && CI->getCalledFunction() == F) {
      Value *Sqrt = IRBuilder<>(CI).CreateUnaryIntrinsic(Intrinsic::sqrt,
                                                         CI->getArgOperand(0),
                                                         CI);
      CI->replaceAllUsesWith(Sqrt);
      CI->eraseFromParent();
    }
  return true;
}

static bool lowerModule(Module &M) {
  bool Changed = lowerWorkItemBuiltins(M);
  Changed |= lowerSqrtfLibcall(M);
  SmallVector<Function *, 8> Kernels;
  for (Function &F : M)
    if (F.getCallingConv() == CallingConv::SPIR_KERNEL && !F.isDeclaration())
      Kernels.push_back(&F);
  // The floating-point widths the module computes with.
  SmallSetVector<unsigned, 3> FPWidths;
  auto AddFP = [&](Type *T) {
    if (T->getScalarType()->isFloatingPointTy())
      FPWidths.insert(T->getScalarSizeInBits());
  };
  for (Function &F : M)
    for (Instruction &I : instructions(F)) {
      AddFP(I.getType());
      for (Value *Op : I.operands())
        AddFP(Op->getType());
    }
  for (Function *F : Kernels)
    lowerKernel(*F, FPWidths.getArrayRef());
  return Changed || !Kernels.empty();
}

PreservedAnalyses HIPSPVLowerToHLSLShapePass::run(Module &M,
                                                  ModuleAnalysisManager &) {
  return lowerModule(M) ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

namespace {
class HIPSPVLowerToHLSLShapeLegacy final : public ModulePass {
public:
  static char ID;
  HIPSPVLowerToHLSLShapeLegacy() : ModulePass(ID) {}
  bool runOnModule(Module &M) override { return lowerModule(M); }
};
} // namespace

char HIPSPVLowerToHLSLShapeLegacy::ID = 0;
INITIALIZE_PASS(HIPSPVLowerToHLSLShapeLegacy, "hipspv-lower-to-hlsl-shape",
                "Lower HIP kernels to Vulkan compute shaders", false, false)

ModulePass *llvm::createHIPSPVLowerToHLSLShapeLegacyPass() {
  return new HIPSPVLowerToHLSLShapeLegacy();
}
