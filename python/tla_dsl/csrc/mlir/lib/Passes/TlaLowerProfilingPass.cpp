/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "PassesCommon.h"
#include "bishengir/Dialect/HIVM/IR/HIVMDialectExtension.h"

namespace tla {
namespace {

constexpr int kProfilingCtrlBit = 0;
constexpr int kTraceStart = 0x400;
constexpr int kTraceEnd = 0xc00;
constexpr StringRef kScalarBoundary = "__builtin_proton_scope_boundary";

// MIX splitting clones kernel-level markers into both functions. Check
// the marker order independently in each function.
using OpenTraces = DenseMap<std::pair<Operation*, int64_t>, TraceStartOp>;

static LogicalResult lowerTrace(OpBuilder& builder, Operation* op, hivm::PipeAttr pipeAll, OpenTraces& openTraces)
{
    Pipe pipe = op->getAttrOfType<PipeAttr>("pipe").getPipe();
    auto targetPipe = getHivmPipe(pipe);
    if (failed(targetPipe) || pipe == Pipe::all)
        return op->emitOpError("requires a single trace pipe");
    auto func = op->getParentOfType<func::FuncOp>();
    auto core = getFunctionCoreType(func);
    if (core != hivm::TFuncCoreType::AIC && core != hivm::TFuncCoreType::AIV)
        return op->emitOpError("requires a split AIC or AIV function");
    bool isAiv = core == hivm::TFuncCoreType::AIV;
    StringRef coreName = isAiv ? "AIV" : "AIC";
    bool vectorOnly = pipe == Pipe::vector || pipe == Pipe::mte3;
    bool cubeOnly = pipe == Pipe::cube || pipe == Pipe::mte1 || pipe == Pipe::fix;
    if ((isAiv && cubeOnly) || (!isAiv && vectorOnly))
        return op->emitError() << "trace pipe '" << ::stringifyPipe(pipe) << "' is unsupported on " << coreName;

    Location loc = op->getLoc();
    int64_t apid = op->getAttrOfType<IntegerAttr>("apid").getInt();
    auto key = std::make_pair(func.getOperation(), apid);
    if (auto start = dyn_cast<TraceStartOp>(op)) {
        if (!openTraces.try_emplace(key, start).second)
            return op->emitError() << "apid " << apid << " already has an open trace interval on " << coreName;
    } else {
        auto it = openTraces.find(key);
        if (it == openTraces.end() || it->second.getPipeAttr().getPipe() != pipe)
            return op->emitError() << "expected an unmatched trace_start for apid " << apid << " on " << coreName << "/"
                                   << ::stringifyPipe(pipe);
        openTraces.erase(it);
    }
    int64_t id = apid | (isa<TraceStartOp>(op) ? kTraceStart : kTraceEnd);
    Value regionId = builder.create<arith::ConstantIntOp>(loc, id, 32);
    builder.create<hivm::PipeBarrierOp>(loc, pipeAll);
    // The builtin is scalar-only and absent in older HIVM releases.
    // Some versions reserve 0xfff for a drain. Emit an ordinary stamp for
    // the end of interval 1023 even when the builtin is registered.
    bool builtin = pipe == Pipe::scalar && id != 0xfff && hivm::CustomOp::kBuiltins.contains(kScalarBoundary);
    auto boundary = builder.create<hivm::CustomOp>(
        loc, builtin ? kScalarBoundary : "tla_trace", ValueRange{regionId}, ValueRange{});
    if (builtin) {
        boundary.setCoreType(hivm::TCoreType::CUBE_OR_VECTOR);
    } else {
        boundary.setCoreType(isAiv ? hivm::TCoreType::VECTOR : hivm::TCoreType::CUBE);
        boundary->setAttr(hivm::CustomOp::kSymbolAttrName, builder.getStringAttr("tla_trace_" + ::stringifyPipe(pipe)));
    }
    boundary.setPipe(*targetPipe);
    boundary.setVFMode(hivm::VFMode::SIMD);
    boundary.setInlineMode(hivm::InlineMode::AlwaysInline);
    builder.create<hivm::PipeBarrierOp>(loc, pipeAll);
    return success();
}

class TlaLowerProfilingPass : public PassWrapper<TlaLowerProfilingPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TlaLowerProfilingPass)

    StringRef getArgument() const override
    {
        return "tla-lower-profiling";
    }
    StringRef getDescription() const override
    {
        return "Lower profiling and trace markers in place to native A5 controls.";
    }

    void getDependentDialects(DialectRegistry& registry) const override
    {
        registry.insert<arith::ArithDialect, hivm::HIVMDialect>();
        // The HIVM-to-Standard pass needs the library call interface for trace CustomOps.
        ::bishengir::hivm::registerHIVMDialectExtension(registry);
    }

    void runOnOperation() override
    {
        SmallVector<Operation*> markers;
        getOperation().walk([&](Operation* op) {
            if (isa<ProfStartOp, ProfEndOp, TraceStartOp, TraceEndOp>(op))
                markers.push_back(op);
        });
        auto pipeAll = hivm::PipeAttr::get(&getContext(), hivm::PIPE::PIPE_ALL);
        OpenTraces openTraces;
        for (Operation* op : markers) {
            OpBuilder builder(op);
            if (isa<TraceStartOp, TraceEndOp>(op)) {
                if (failed(lowerTrace(builder, op, pipeAll, openTraces)))
                    return signalPassFailure();
                continue;
            }
            // CANN 9.3 __clang_cce_aicore_functions.h metrics_prof_start/stop:
            // barrier(ALL); set_ctrl(sbitset{1,0}(get_ctrl(), 0)); barrier(ALL).
            // These are the native fences, not additional synchronization.
            builder.create<hivm::PipeBarrierOp>(op->getLoc(), pipeAll);
            builder.create<hivm::SetCtrlOp>(op->getLoc(), isa<::tla::ProfStartOp>(op), kProfilingCtrlBit);
            builder.create<hivm::PipeBarrierOp>(op->getLoc(), pipeAll);
        }
        if (!openTraces.empty()) {
            auto& [key, start] = *openTraces.begin();
            start.emitError() << "missing trace_end for apid " << key.second << " in "
                              << cast<func::FuncOp>(key.first).getSymName();
            return signalPassFailure();
        }
        for (Operation* op : markers)
            op->erase();
    }
};

} // namespace

std::unique_ptr<Pass> createTlaLowerProfilingPass()
{
    return std::make_unique<TlaLowerProfilingPass>();
}
void registerTlaLowerProfilingPass()
{
    PassRegistration<TlaLowerProfilingPass>();
}

} // namespace tla
