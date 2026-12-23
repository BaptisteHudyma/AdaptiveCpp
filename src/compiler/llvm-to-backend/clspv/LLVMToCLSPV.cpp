/*
 * This file is part of AdaptiveCpp, an implementation of SYCL and C++ standard
 * parallelism for CPUs and GPUs.
 *
 * Copyright The AdaptiveCpp Contributors
 *
 * AdaptiveCpp is released under the BSD 2-Clause "Simplified" License.
 * See file LICENSE in the project root for full license details.
 */
// SPDX-License-Identifier: BSD-2-Clause
#include "hipSYCL/compiler/llvm-to-backend/clspv/LLVMToCLSPV.hpp"
#include "hipSYCL/common/debug.hpp"
#include "hipSYCL/common/filesystem.hpp"
#include "hipSYCL/compiler/llvm-to-backend/AddressSpaceInferencePass.hpp"
#include "hipSYCL/compiler/llvm-to-backend/AddressSpaceMap.hpp"
#include "hipSYCL/compiler/llvm-to-backend/LLVMToBackend.hpp"
#include "hipSYCL/compiler/llvm-to-backend/Utils.hpp"
#include "hipSYCL/compiler/llvm-to-backend/clspv/AddrSpaceCastRemovalPass.hpp"
#include "hipSYCL/compiler/llvm-to-backend/clspv/ConstantAddrSpacePass.hpp"
#include "hipSYCL/compiler/llvm-to-backend/clspv/FoldChainedGEPsPass.hpp"
#include "hipSYCL/compiler/llvm-to-backend/clspv/LegalizeIntWidthsPass.hpp"
#include "hipSYCL/compiler/llvm-to-backend/clspv/MemsetLoweringPass.hpp"
#include "hipSYCL/compiler/llvm-to-backend/clspv/RemoveUnusedIntrinsicsPass.hpp"
#include "hipSYCL/compiler/sscp/IRConstantReplacer.hpp"
#include "hipSYCL/compiler/utils/LLVMUtils.hpp"
#include "hipSYCL/glue/llvm-sscp/jit-reflection/queries.hpp"
#include <cassert>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/CallingConv.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DebugInfo.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/Program.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/Scalar/InferAddressSpaces.h>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

namespace hipsycl {
namespace compiler {

namespace {

static const char *DynamicLocalMemArrayName =
    "__acpp_sscp_spirv_dynamic_local_mem";

// Zeroing a few elements of a buffer (LLVM makes it a memset of bytes) becomes
// stores of the type the buffer is accessed with elsewhere: a byte access makes
// clspv take the whole buffer for bytes (see flattenGEPs).
void expandSmallMemsets(llvm::Module &M) {
  const llvm::DataLayout &DL = M.getDataLayout();
  llvm::Type *I8 = llvm::Type::getInt8Ty(M.getContext());
  llvm::SmallVector<llvm::MemSetInst *, 8> Memsets;
  for (auto &F : M)
    for (auto &BB : F)
      for (auto &I : BB)
        if (auto *MS = llvm::dyn_cast<llvm::MemSetInst>(&I))
          Memsets.push_back(MS);
  for (auto *MS : Memsets) {
    auto *Length = llvm::dyn_cast<llvm::ConstantInt>(MS->getLength());
    auto *Value = llvm::dyn_cast<llvm::ConstantInt>(MS->getValue());
    llvm::Value *Base = MS->getDest();
    while (auto *Op = llvm::dyn_cast<llvm::GEPOperator>(Base))
      Base = Op->getPointerOperand();
    if (!Length || !Value || !Value->isZero() || !llvm::isa<llvm::Argument>(Base))
      continue;
    llvm::Type *T = nullptr;
    llvm::SmallVector<llvm::Value *, 16> Pointers{Base};
    for (size_t P = 0; P < Pointers.size() && !T; ++P)
      for (auto *U : Pointers[P]->users()) {
        if (llvm::isa<llvm::GEPOperator>(U))
          Pointers.push_back(U);
        else if (auto *L = llvm::dyn_cast<llvm::LoadInst>(U))
          T = L->getType();
        else if (auto *S = llvm::dyn_cast<llvm::StoreInst>(U);
                 S && S->getPointerOperand() == Pointers[P])
          T = S->getValueOperand()->getType();
      }
    if (!T || !(T->isIntegerTy() || T->isFloatingPointTy()))
      continue;
    const uint64_t Size = DL.getTypeStoreSize(T).getFixedValue();
    if (Size < 4 || Length->getZExtValue() % Size != 0 ||
        Length->getZExtValue() > 64 || MS->getDestAlign().valueOrOne().value() < Size)
      continue;
    llvm::IRBuilder<> Builder(MS);
    for (uint64_t Offset = 0; Offset < Length->getZExtValue(); Offset += Size)
      Builder.CreateStore(llvm::Constant::getNullValue(T),
                          Builder.CreateGEP(I8, MS->getDest(), Builder.getInt64(Offset)));
    MS->eraseFromParent();
  }
}

// Rewrites chains of address computations as one `gep T, base, %i`, T being the
// type loaded or stored. clspv gets two forms of LLVM's canonical IR wrong:
// - `gep T, (gep i8, @localmem, C), %i` (a local accessor that is not the first):
//   the index is dropped, every element reads the same address;
// - `gep i8, base, %bytes`: a float is stored as four bytes, slow everywhere and
//   wrong on Adreno 810 (0x3d68b7cf is written as 0x686868d6).
void flattenGEPs(llvm::Module &M) {
  const llvm::DataLayout &DL = M.getDataLayout();
  llvm::Type *I32 = llvm::Type::getInt32Ty(M.getContext());
  llvm::Type *I64 = llvm::Type::getInt64Ty(M.getContext());
  llvm::SmallVector<llvm::GetElementPtrInst *, 16> GEPs;
  for (auto &F : M)
    for (auto &BB : F)
      for (auto &I : BB)
        if (auto *GEP = llvm::dyn_cast<llvm::GetElementPtrInst>(&I))
          GEPs.push_back(GEP);

  // The type of 4 bytes or more that every load and store through GEP has
  auto AccessType = [&](llvm::GetElementPtrInst *GEP) -> llvm::Type * {
    llvm::Type *T = nullptr;
    for (auto *U : GEP->users()) {
      llvm::Type *Here = nullptr;
      if (auto *L = llvm::dyn_cast<llvm::LoadInst>(U))
        Here = L->getType();
      else if (auto *S = llvm::dyn_cast<llvm::StoreInst>(U);
               S && S->getPointerOperand() == GEP)
        Here = S->getValueOperand()->getType();
      if (!Here || (T && T != Here) || Here->isVectorTy() ||
          DL.getTypeStoreSize(Here).getFixedValue() < 4)
        return nullptr;
      T = Here;
    }
    return T;
  };

  // Local memory is an array of i32; smaller elements keep their own type
  auto LocalType = [&](llvm::GetElementPtrInst *GEP) -> llvm::Type * {
    for (auto *U : GEP->users())
      if (llvm::getLoadStorePointerOperand(U) == GEP &&
          DL.getTypeStoreSize(llvm::getLoadStoreType(U)).getFixedValue() < 4)
        return llvm::getLoadStoreType(U);
    return I32;
  };

  for (auto *GEP : GEPs) {
    llvm::SmallMapVector<llvm::Value *, llvm::APInt, 4> Variables;
    llvm::APInt Constant(64, 0);
    llvm::Value *Base = GEP;
    bool Ok = true, Bytes = false;
    while (auto *Op = llvm::dyn_cast<llvm::GEPOperator>(Base)) {
      Bytes = Bytes || Op->getSourceElementType()->isIntegerTy(8);
      Ok = Ok && Op->collectOffset(DL, 64, Variables, Constant);
      Base = Op->getPointerOperand();
    }
    auto *GV = llvm::dyn_cast<llvm::GlobalVariable>(Base);
    const bool LocalMem =
        GV && GV->getName().starts_with("__acpp_sscp_spirv_dynamic_local_mem");
    const bool Argument = llvm::isa<llvm::Argument>(Base);
    llvm::Type *T = LocalMem ? LocalType(GEP) : Bytes && Argument ? AccessType(GEP) : nullptr;
    if (!Ok || !T)
      continue;
    const int64_t Size = DL.getTypeStoreSize(T).getFixedValue();
    if (Constant.srem(Size) != 0 || !llvm::isPowerOf2_64(Size))
      continue;
    llvm::IRBuilder<> Builder(GEP);
    auto Int = [&](int64_t X) { return llvm::ConstantInt::getSigned(I64, X); };
    llvm::Value *Index = Int(Constant.sdiv(Size).getSExtValue());
    llvm::Value *Odd = nullptr; // bytes from scales that are not whole elements
    for (auto &[V, Scale] : Variables) {
      llvm::Value *X = Builder.CreateSExtOrTrunc(V, I64);
      const int64_t S = Scale.getSExtValue();
      if (S % Size == 0) {
        Index = Builder.CreateAdd(Index, Builder.CreateMul(X, Int(S / Size)));
      } else {
        X = Builder.CreateMul(X, Int(S));
        Odd = Odd ? Builder.CreateAdd(Odd, X) : X;
      }
    }
    if (Odd) // their sum is a multiple of the element: accesses are aligned
      Index = Builder.CreateAdd(Index, Builder.CreateAShr(Odd, llvm::Log2_64(Size)));
    GEP->replaceAllUsesWith(Builder.CreateGEP(T, Base, {Index}));
  }
  for (auto It = GEPs.rbegin(); It != GEPs.rend(); ++It)
    if ((*It)->use_empty())
      (*It)->eraseFromParent();
}

// 8 and 16-bit kernel arguments (a captured bool) read as 0 from a uniform
// buffer on Adreno: take them as 32-bit integers, whose low bits are the value.
void widenSmallArguments(llvm::Module &M,
                         const std::vector<std::string> &KernelNames) {
  llvm::Type *I32 = llvm::Type::getInt32Ty(M.getContext());
  auto IsSmall = [](llvm::Type *T) {
    return T->isIntegerTy() && T->getIntegerBitWidth() < 32;
  };
  for (const auto &Name : KernelNames) {
    llvm::Function *F = M.getFunction(Name);
    if (!F || F->isDeclaration())
      continue;
    llvm::SmallVector<llvm::Type *> Params;
    bool Any = false;
    for (auto &A : F->args()) {
      Any = Any || IsSmall(A.getType());
      Params.push_back(IsSmall(A.getType()) ? I32 : A.getType());
    }
    if (!Any)
      continue;
    auto *New = llvm::Function::Create(
        llvm::FunctionType::get(F->getReturnType(), Params, F->isVarArg()),
        F->getLinkage(), F->getAddressSpace(), "", &M);
    New->copyAttributesFrom(F);
    New->copyMetadata(F, 0);
    New->takeName(F);
    New->splice(New->begin(), F);
    llvm::IRBuilder<> Builder(&*New->getEntryBlock().getFirstInsertionPt());
    for (auto &A : F->args()) {
      llvm::Argument *B = New->getArg(A.getArgNo());
      B->takeName(&A);
      if (IsSmall(A.getType())) {
        New->setAttributes(New->getAttributes().removeParamAttributes(
            M.getContext(), A.getArgNo()));
        A.replaceAllUsesWith(Builder.CreateTrunc(B, A.getType()));
      } else {
        A.replaceAllUsesWith(B);
      }
    }
    F->replaceAllUsesWith(New);
    F->eraseFromParent();
  }
}

bool setDynamicLocalMemoryCapacity(llvm::Module &M, unsigned numBytes) {
  llvm::GlobalVariable *GV = M.getGlobalVariable(DynamicLocalMemArrayName);

  if (!GV) {
    // If non-zero number of bytes are needed, not finding the global variable
    // is an error.
    return numBytes == 0;
  }

  const unsigned AddressSpace = GV->getAddressSpace();
  if (numBytes > 0) {
    unsigned numInts = (numBytes + 4 - 1) / 4;
    llvm::Type *T =
        llvm::ArrayType::get(llvm::Type::getInt32Ty(M.getContext()), numInts);

    // Must initialized to undef to be valid SPIR-V
    llvm::GlobalVariable *NewVar = new llvm::GlobalVariable(
        M, T, false, llvm::GlobalValue::InternalLinkage,
        llvm::UndefValue::get(T), GV->getName() + ".resized", nullptr,
        llvm::GlobalVariable::ThreadLocalMode::NotThreadLocal, AddressSpace);

    NewVar->setAlignment(GV->getAlign());
    llvm::Value *V = llvm::ConstantExpr::getPointerCast(NewVar, GV->getType());
    GV->replaceAllUsesWith(V);
    GV->eraseFromParent();
  } else {
    // If no bytes of local memory used but Global memory exists, then set
    // global variable to a nullptr.
    llvm::Type *T = llvm::PointerType::get(M.getContext(), AddressSpace);
    llvm::GlobalVariable *NewVar = new llvm::GlobalVariable(
        M, T, false, llvm::GlobalValue::InternalLinkage,
        llvm::Constant::getNullValue(T), GV->getName() + ".null", nullptr,
        llvm::GlobalVariable::ThreadLocalMode::NotThreadLocal, AddressSpace);
    GV->replaceAllUsesWith(NewVar);
    GV->eraseFromParent();
  }
  return true;
}

void assignSPIRCallConvention(llvm::Function *F) {
  if (F->getCallingConv() != llvm::CallingConv::SPIR_FUNC)
    F->setCallingConv(llvm::CallingConv::SPIR_FUNC);

  // All callers must use spir_func calling convention
  for (auto U : F->users()) {
    if (auto CI = llvm::dyn_cast<llvm::CallBase>(U)) {
      CI->setCallingConv(llvm::CallingConv::SPIR_FUNC);
    }
  }
}

void rewriteZeroSizeArrayGEPs(llvm::Module &M) {
  llvm::SmallVector<llvm::GetElementPtrInst *> GEPs;
  for (auto &F : M) {
    for (auto &BB : F) {
      for (auto &I : BB) {
        if (auto *GEPInst = llvm::dyn_cast<llvm::GetElementPtrInst>(&I)) {
          auto *SourceTy = GEPInst->getSourceElementType();

          if (GEPInst->getNumIndices() > 0 && SourceTy->isArrayTy()) {
            llvm::Value *FirstIndex = GEPInst->idx_begin()->get();
            int64_t FirstIndexVal = -1;
            if (llvm::ConstantInt *CI =
                    llvm::dyn_cast<llvm::ConstantInt>(FirstIndex)) {
              if (CI->getBitWidth() <= 64) {
                FirstIndexVal = CI->getSExtValue();
              }
            }

            if (FirstIndexVal == 0 && SourceTy->getArrayNumElements() == 0) {
              GEPs.push_back(GEPInst);
            }
          }
        }
      }
    }
  }

  for (auto *GEPInst : GEPs) {
    auto *ReplacementType = llvm::ArrayType::get(
        GEPInst->getSourceElementType()->getArrayElementType(), 1);

    llvm::SmallVector<llvm::Value *> Indices;
    for (llvm::Use &Op : GEPInst->indices()) {
      Indices.push_back(Op.get());
    }

    llvm::Value *PointerOperand = GEPInst->getPointerOperand();
    // Old LLVM needs bitcast
#if LLVM_VERSION_MAJOR < 17
    llvm::Type *BitcastTarget = llvm::PointerType::get(
        ReplacementType, GEPInst->getPointerAddressSpace());
    PointerOperand =
        new llvm::BitCastInst(PointerOperand, BitcastTarget, "", GEPInst);
#endif
    llvm::GetElementPtrInst *NewGEP = llvm::GetElementPtrInst::Create(
        ReplacementType, PointerOperand, Indices, "",
        llvmutils::makeInsertionPoint(GEPInst));
    if (GEPInst->isInBounds())
      NewGEP->setIsInBounds(true);
    GEPInst->replaceAllUsesWith(NewGEP);
    GEPInst->dropAllReferences();
    GEPInst->eraseFromParent();
  }
}

} // namespace

LLVMToCLSPVTranslator::LLVMToCLSPVTranslator(const std::vector<std::string> &KN)
    : LLVMToBackendTranslator{static_cast<int>(sycl::AdaptiveCpp_jit::
                                                   compiler_backend::clspv),
                              KN, KN},
      KernelNames{KN} {}

bool LLVMToCLSPVTranslator::toBackendFlavor(llvm::Module &M, PassHandler &PH) {

#if LLVM_VERSION_MAJOR > 20
  M.setTargetTriple(llvm::Triple("spirv64-unknown-vulkan"));
#else
  M.setTargetTriple("spirv64-unknown-vulkan");
#endif
  M.setDataLayout("e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:"
                  "256-v512:512-v1024:1024-n8:16:32:64-G1");

  rewriteZeroSizeArrayGEPs(M);

  AddressSpaceMap ASMap = getAddressSpaceMap();
  KernelFunctionParameterRewriter ParamRewriter{
      // ByVal attribute for all aggregates passed in by-value
      KernelFunctionParameterRewriter::ByValueArgAttribute::ByVal,
      // Those pointers to by-value data should be in private AS
      ASMap[AddressSpace::Private],
      // Actual pointers should be in global memory
      ASMap[AddressSpace::Global],
      // We don't need to wrap pointer types
      false};

  ParamRewriter.run(M, KernelNames, *PH.ModuleAnalysisManager);

  for (auto KernelName : KernelNames) {
    HIPSYCL_DEBUG_INFO << "LLVMToCLSPV: Setting up kernel " << KernelName
                       << "\n";
    if (auto *F = M.getFunction(KernelName)) {
      applyKernelProperties(F);
    }
  }

  // Must run before the calling convention loop below: the replacement
  // builtins are defined as spir_func, so the new declarations and calls
  // need the same calling convention.
  replaceLLVMModfWithAcppBuiltins(M);
  replaceFRemWithAcppBuiltins(M);

  for (auto &F : M) {
    if (F.getCallingConv() != llvm::CallingConv::SPIR_KERNEL) {
      // All functions must be marked as spir_func
      assignSPIRCallConvention(&F);
    }
  }

  std::string BuiltinBitcodeFile = common::filesystem::join_path(
      getBitcodePath(), "libkernel-sscp-clspv-full.bc");

#if LLVM_VERSION_MAJOR > 20
  if (!this->linkBitcodeFile(M, BuiltinBitcodeFile, M.getTargetTriple().str(),
                             M.getDataLayoutStr()))
#else
  if (!this->linkBitcodeFile(M, BuiltinBitcodeFile, M.getTargetTriple(),
                             M.getDataLayoutStr()))
#endif
    return false;

  HIPSYCL_DEBUG_INFO << "LLVMToCLSPV: Configuring kernel for "
                     << DynamicLocalMemSize << " bytes of local memory\n";
  if (!setDynamicLocalMemoryCapacity(M, DynamicLocalMemSize)) {
    HIPSYCL_DEBUG_WARNING << "Could not set dynamic local memory size; this "
                             "could imply that local memory "
                             "requested by the application is not actually "
                             "used inside kernels\n";
  }

  // kernel debugging as future work
  llvm::StripDebugInfo(M);

  return true;
}

bool LLVMToCLSPVTranslator::translateToBackendFormat(
    llvm::Module &FlavoredModule, std::string &out) {
  bool Create = true;
  auto consumeError = [&](std::error_code EC) {
    if (EC) {
      if (Create)
        this->registerError("LLVMToCLSPV: Could not create temp file: " +
                            EC.message());
      else
        this->registerError("LLVMToCLSPV: Could not remove temp file: " +
                            EC.message());
      return false;
    }
    return true;
  };

  int InputFD = 0;
  llvm::SmallVector<char> InputFileNameBuf;
  // don't use fs::TempFile, as we can't unlock the file for the clang
  // invocation later... (Windows)
  if (!consumeError(llvm::sys::fs::createTemporaryFile(
          "acpp-sscp-clspv", "bc", InputFD, InputFileNameBuf,
          llvm::sys::fs::OF_None)))
    return false;
  std::string InputFileName = InputFileNameBuf.data();

  llvm::SmallVector<char> OutputFile;
  if (!consumeError(llvm::sys::fs::createTemporaryFile(
          "acpp-sscp-clspv", "spv", OutputFile, llvm::sys::fs::OF_None)))
    return false;
  std::string OutputFileName = OutputFile.data();

  Create = false;
  AtScopeExit DestroyInputFile(
      [&]() { consumeError(llvm::sys::fs::remove(InputFileName)); });
  AtScopeExit DestroyOutputFile(
      [&]() { consumeError(llvm::sys::fs::remove(OutputFileName)); });

  {
    llvm::raw_fd_ostream InputStream{InputFD, true};

    llvm::WriteBitcodeToFile(FlavoredModule, InputStream);
    InputStream.flush();
  }

  const char *OtherCLSPV = std::getenv("ACPP_CLSPV");
  std::string CLSPV = OtherCLSPV ? OtherCLSPV : ACPP_CLSPV_PATH;

  llvm::SmallVector<std::string> Args{"-x=ir",
                                      "--physical-storage-buffers",
                                      "-spv-version=1.5",
                                      "--arch=spir64",
                                      "-long-vector",
                                      "-o=" + OutputFileName};

  // Workaround for the Qualcomm Adreno driver on Android that struggles to
  // consume SPIR-V where the physical pointer arguments are passed in a push
  // constant with non zero member index. To avoid this pass each argument as
  // its own uniform buffer.
  if (DeviceName.find("Adreno") != std::string::npos) {
    Args.push_back("--pod-ubo");
    Args.push_back("--cluster-pod-kernel-args=0");
  }

  if (!MaxPushConstantSize.empty()) {
    Args.push_back("-max-pushconstant-size=" + MaxPushConstantSize);
  }

  if (!MaxUniformBufferRange.empty()) {
    Args.push_back("-max-ubo-size=" + MaxUniformBufferRange);
  }

  llvm::SmallVector<llvm::StringRef, 16> Invocation{CLSPV};
  for (const auto &A : Args)
    Invocation.push_back(A);
  Invocation.push_back(InputFileName);

  std::string ArgString;
  for (const auto &S : Invocation) {
    ArgString += S;
    ArgString += " ";
  }
  HIPSYCL_DEBUG_INFO << "LLVMToCLSPV: Invoking " << ArgString << "\n";

  int R = executeAndWait(CLSPV, Invocation);

  if (R != 0) {
    this->registerError("LLVMToCLSPV: clspv invocation failed with exit code " +
                        std::to_string(R));
    return false;
  }

  auto ReadResult = llvm::MemoryBuffer::getFile(OutputFileName);

  if (auto Err = ReadResult.getError()) {
    this->registerError("LLVMToCLSPV: Could not read result file" +
                        Err.message());
    return false;
  }

  out = ReadResult->get()->getBuffer();

  return true;
}

bool LLVMToCLSPVTranslator::applyBuildOption(const std::string &Option,
                                             const std::string &Value) {
  if (Option == "spirv-dynamic-local-mem-allocation-size") {
    this->DynamicLocalMemSize = static_cast<unsigned>(std::stoi(Value));
    return true;
  }

  if (Option == "-max-pushconstant-size") {
    this->MaxPushConstantSize = Value;
    return true;
  }

  if (Option == "-max-ubo-size") {
    this->MaxUniformBufferRange = Value;
    return true;
  }

  if (Option == "-device-name") {
    this->DeviceName = Value;
    return true;
  }

  return false;
}

bool LLVMToCLSPVTranslator::applyBuildFlag(const std::string &Flag) {
  return false;
}

bool LLVMToCLSPVTranslator::isKernelAfterFlavoring(llvm::Function &F) {
  return F.getCallingConv() == llvm::CallingConv::SPIR_KERNEL;
}

AddressSpaceMap LLVMToCLSPVTranslator::getAddressSpaceMap() const {
  AddressSpaceMap ASMap;

  ASMap[AddressSpace::Private] = 0;
  ASMap[AddressSpace::Global] = 1;
  ASMap[AddressSpace::Constant] = 2;
  ASMap[AddressSpace::Local] = 3;
  ASMap[AddressSpace::Generic] = 4;
  ASMap[AddressSpace::AllocaDefault] = 4;
  ASMap[AddressSpace::GlobalVariableDefault] = 1;
  ASMap[AddressSpace::ConstantGlobalVariableDefault] = 1;

  return ASMap;
}

bool LLVMToCLSPVTranslator::optimizeFlavoredIR(llvm::Module &M,
                                               PassHandler &PH) {
  bool Result = LLVMToBackendTranslator::optimizeFlavoredIR(M, PH);
  if (!Result)
    return false;

  // Transformation passes to make the LLVM-IR consumable by clspv
  llvm::ModulePassManager MPM;
  MPM.addPass(
      llvm::createModuleToFunctionPassAdaptor(llvm::InferAddressSpacesPass(0)));
  MPM.addPass(
      llvm::createModuleToFunctionPassAdaptor(RemoveUnusedIntrinsicsPass()));
  MPM.addPass(llvm::createModuleToFunctionPassAdaptor(MemsetLoweringPass()));
  MPM.addPass(llvm::createModuleToFunctionPassAdaptor(FoldChainedGEPsPass()));
  MPM.addPass(
      llvm::createModuleToFunctionPassAdaptor(AddrSpaceCastRemovalPass()));
  MPM.addPass(ConstantAddrSpacePass());
  MPM.addPass(llvm::createModuleToFunctionPassAdaptor(LegalizeIntWidthsPass()));
  MPM.run(M, *PH.ModuleAnalysisManager);
  expandSmallMemsets(M); // needs the address spaces inferred above
  flattenGEPs(M);
  widenSmallArguments(M, KernelNames);

  return Result;
}

void LLVMToCLSPVTranslator::migrateKernelProperties(llvm::Function *From,
                                                    llvm::Function *To) {
  removeKernelProperties(From);
  applyKernelProperties(To);
}

void LLVMToCLSPVTranslator::applyKernelProperties(llvm::Function *F) {
  F->setCallingConv(llvm::CallingConv::SPIR_KERNEL);

  llvm::Module &M = *F->getParent();

  if (KnownGroupSizeX != 0 && KnownGroupSizeY != 0 && KnownGroupSizeZ != 0) {
    llvm::SmallVector<llvm::Metadata *> MDs;
    MDs.push_back(llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
        llvm::Type::getInt32Ty(M.getContext()), KnownGroupSizeX)));
    MDs.push_back(llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
        llvm::Type::getInt32Ty(M.getContext()), KnownGroupSizeY)));
    MDs.push_back(llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
        llvm::Type::getInt32Ty(M.getContext()), KnownGroupSizeZ)));

    static const char *ReqdWGSize = "reqd_work_group_size";
    F->setMetadata(ReqdWGSize, llvm::MDNode::get(M.getContext(), MDs));
  }
}

void LLVMToCLSPVTranslator::removeKernelProperties(llvm::Function *F) {
  assignSPIRCallConvention(F);
  for (int i = 0; i < F->getFunctionType()->getNumParams(); ++i) {
    if (F->getArg(i)->hasAttribute(llvm::Attribute::ByVal)) {
      F->getArg(i)->removeAttr(llvm::Attribute::ByVal);
    }
  }
  F->clearMetadata();
}

ACPP_DEFAULT_VISIBILITY std::unique_ptr<LLVMToBackendTranslator>
createLLVMToCLSPVTranslator(const std::vector<std::string> &KernelNames) {
  return std::make_unique<LLVMToCLSPVTranslator>(KernelNames);
}

} // namespace compiler
} // namespace hipsycl
