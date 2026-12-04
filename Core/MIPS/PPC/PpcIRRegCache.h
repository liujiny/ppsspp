// Copyright (c) 2026- PPSSPP Project.
// Licensed under GPL 2.0 or later.

#pragma once

#include "Common/PpcEmitter.h"
#include "Core/MIPS/IR/IRRegCache.h"

namespace MIPSComp {

class PpcIRRegCache : public IRNativeRegCacheBase {
public:
	PpcIRRegCache(MIPSComp::JitOptions *jo);

	void Init(PpcGen::PpcEmitter *emitter);

	PpcGen::PpcReg MapGPR(IRReg reg, MIPSMap mapFlags = MIPSMap::INIT);
	PpcGen::PpcFReg MapFPR(IRReg reg, MIPSMap mapFlags = MIPSMap::INIT);

	void FlushAll(bool gprs = true, bool fprs = true) override;
	void FlushBeforeCall();

	void FlushFPR(IRReg fpr) { FlushReg((IRReg)(fpr + 32)); }
	void DiscardFPR(IRReg fpr) { DiscardReg((IRReg)(fpr + 32)); }

	// Returns cached native register if already mapped, or R0/F0? Asserts if not mapped.
	PpcGen::PpcReg R(IRReg preg);
	PpcGen::PpcFReg F(IRReg preg);

	void EmitLoadStaticRegisters();
	void EmitSaveStaticRegisters();

protected:
	const StaticAllocation *GetStaticAllocations(int &count) const override;
	const int *GetAllocationOrder(MIPSLoc type, MIPSMap flags, int &count, int &base) const override;
	void AdjustNativeRegAsPtr(IRNativeReg nreg, bool state) override {}

	bool IsNativeRegCompatible(IRNativeReg nreg, MIPSLoc type, MIPSMap flags, int lanes) override;
	void LoadNativeReg(IRNativeReg nreg, IRReg first, int lanes) override;
	void StoreNativeReg(IRNativeReg nreg, IRReg first, int lanes) override;
	void SetNativeRegValue(IRNativeReg nreg, uint32_t imm) override;
	void StoreRegValue(IRReg mreg, uint32_t imm) override;

private:
	PpcGen::PpcEmitter *emit_ = nullptr;
};

}  // namespace MIPSComp
