// Copyright (c) 2026- PPSSPP Project.
// Licensed under GPL 2.0 or later.

#include "ppsspp_config.h"

#if PPSSPP_ARCH(POWERPC)

#include "Core/MIPS/JitCommon/JitState.h"
#include "Core/MIPS/PPC/PpcIRRegCache.h"

namespace MIPSComp {

using namespace PpcGen;

static constexpr int NUM_PPC_GPRS = 32;
static constexpr int NUM_PPC_FPRS = 32;
static constexpr PpcReg CTXREG = R31;
static constexpr PpcReg SCRATCH_FLUSH = R12;

PpcIRRegCache::PpcIRRegCache(MIPSComp::JitOptions *jo) : IRNativeRegCacheBase(jo) {
	config_.totalNativeRegs = NUM_PPC_GPRS + NUM_PPC_FPRS;
	config_.mapFPUSIMD = false;
	config_.mapUseVRegs = false;
}

void PpcIRRegCache::Init(PpcEmitter *emitter) {
	emit_ = emitter;
}

const PpcIRRegCache::StaticAllocation *PpcIRRegCache::GetStaticAllocations(int &count) const {
	static const StaticAllocation allocs[] = {
		{ MIPS_REG_V0, R14, MIPSLoc::REG },
		{ MIPS_REG_V1, R15, MIPSLoc::REG },
		{ MIPS_REG_A0, R16, MIPSLoc::REG },
		{ MIPS_REG_A1, R17, MIPSLoc::REG },
		{ MIPS_REG_A2, R18, MIPSLoc::REG },
		{ MIPS_REG_A3, R19, MIPSLoc::REG },
		{ MIPS_REG_S0, R20, MIPSLoc::REG },
		{ MIPS_REG_S1, R21, MIPSLoc::REG },
		{ MIPS_REG_S2, R22, MIPSLoc::REG },
		{ MIPS_REG_S3, R23, MIPSLoc::REG },
		{ MIPS_REG_S4, R24, MIPSLoc::REG },
		{ MIPS_REG_S5, R25, MIPSLoc::REG },
		{ MIPS_REG_SP, R26, MIPSLoc::REG },
		{ MIPS_REG_RA, R27, MIPSLoc::REG },
	};
	if (jo_->useStaticAlloc) {
		count = ARRAY_SIZE(allocs);
		return allocs;
	}
	return IRNativeRegCacheBase::GetStaticAllocations(count);
}

void PpcIRRegCache::EmitLoadStaticRegisters() {
	int count = 0;
	const StaticAllocation *allocs = GetStaticAllocations(count);
	for (int i = 0; i < count; ++i) {
		emit_->LWZ((PpcReg)allocs[i].nr, CTXREG, (s16)GetMipsRegOffset(allocs[i].mr));
	}
}

void PpcIRRegCache::EmitSaveStaticRegisters() {
	int count = 0;
	const StaticAllocation *allocs = GetStaticAllocations(count);
	for (int i = 0; i < count; ++i) {
		emit_->STW((PpcReg)allocs[i].nr, CTXREG, (s16)GetMipsRegOffset(allocs[i].mr));
	}
}

const int *PpcIRRegCache::GetAllocationOrder(MIPSLoc type, MIPSMap flags, int &count, int &base) const {
	if (type == MIPSLoc::REG) {
		base = R0;
		// R14-R27 are callee-saved; R7-R11 are caller-saved.
		// R0, R1(SP), R2(RTOC), R3-R6(SCRATCH1-4), R12(QuickJ), R13(SDA), R28-R31(fixed) are excluded.
		static const int gprOrder[] = {
			R14, R15, R16, R17, R18, R19, R20, R21, R22, R23, R24, R25, R26, R27,
			R7, R8, R9, R10, R11,
		};
		static const int gprOrderStatic[] = {
			R7, R8, R9, R10, R11,
		};
		if (jo_->useStaticAlloc) {
			count = ARRAY_SIZE(gprOrderStatic);
			return gprOrderStatic;
		}
		count = ARRAY_SIZE(gprOrder);
		return gprOrder;
	} else if (type == MIPSLoc::FREG) {
		base = F0 - NUM_PPC_GPRS;
		// F14-F31 are callee-saved; F2-F13 are caller-saved. F0-F1 are scratch.
		static const int fprOrder[] = {
			F14, F15, F16, F17, F18, F19, F20, F21, F22, F23, F24, F25, F26, F27, F28, F29, F30, F31,
			F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12, F13,
		};
		count = ARRAY_SIZE(fprOrder);
		return fprOrder;
	}
	count = 0;
	return nullptr;
}

bool PpcIRRegCache::IsNativeRegCompatible(IRNativeReg nreg, MIPSLoc type, MIPSMap flags, int lanes) {
	if (type == MIPSLoc::REG) {
		return nreg >= 0 && nreg < NUM_PPC_GPRS;
	} else if (type == MIPSLoc::FREG) {
		return nreg >= NUM_PPC_GPRS && nreg < NUM_PPC_GPRS + NUM_PPC_FPRS && lanes == 1;
	}
	return false;
}

PpcReg PpcIRRegCache::MapGPR(IRReg reg, MIPSMap mapFlags) {
	IRNativeReg nreg = MapNativeReg(MIPSLoc::REG, reg, 1, mapFlags);
	return (PpcReg)nreg;
}

PpcFReg PpcIRRegCache::MapFPR(IRReg reg, MIPSMap mapFlags) {
	IRNativeReg nreg = MapNativeReg(MIPSLoc::FREG, (IRReg)(reg + 32), 1, mapFlags);
	return (PpcFReg)(nreg - NUM_PPC_GPRS);
}

PpcReg PpcIRRegCache::R(IRReg preg) {
	_dbg_assert_(IsValidGPR(preg));
	_dbg_assert_(mr[preg].loc == MIPSLoc::REG || mr[preg].loc == MIPSLoc::REG_IMM);
	return (PpcReg)mr[preg].nReg;
}

PpcFReg PpcIRRegCache::F(IRReg preg) {
	_dbg_assert_(IsValidFPR(preg));
	_dbg_assert_(mr[preg + 32].loc == MIPSLoc::FREG);
	return (PpcFReg)(mr[preg + 32].nReg - NUM_PPC_GPRS);
}

void PpcIRRegCache::FlushAll(bool gprs, bool fprs) {
	IRNativeRegCacheBase::FlushAll(gprs, fprs);
}

void PpcIRRegCache::FlushBeforeCall() {
	// Flush caller-saved registers only (R7-R11, F2-F13).
	for (int r = R7; r <= R11; ++r) {
		FlushNativeReg((IRNativeReg)r);
	}
	for (int f = F2; f <= F13; ++f) {
		FlushNativeReg((IRNativeReg)(NUM_PPC_GPRS + f));
	}
}

void PpcIRRegCache::LoadNativeReg(IRNativeReg nreg, IRReg first, int lanes) {
	_dbg_assert_(lanes == 1);
	if (nreg < NUM_PPC_GPRS) {
		if (first == MIPS_REG_ZERO)
			emit_->LI((PpcReg)nreg, 0);
		else
			emit_->LWZ((PpcReg)nreg, CTXREG, (s16)GetMipsRegOffset(first));
	} else {
		PpcFReg f = (PpcFReg)(nreg - NUM_PPC_GPRS);
		emit_->LFS(f, CTXREG, (s16)GetMipsRegOffset(first));
	}
}

void PpcIRRegCache::StoreNativeReg(IRNativeReg nreg, IRReg first, int lanes) {
	_dbg_assert_(lanes == 1);
	if (nreg < NUM_PPC_GPRS) {
		if (first != MIPS_REG_ZERO)
			emit_->STW((PpcReg)nreg, CTXREG, (s16)GetMipsRegOffset(first));
	} else {
		PpcFReg f = (PpcFReg)(nreg - NUM_PPC_GPRS);
		emit_->STFS(f, CTXREG, (s16)GetMipsRegOffset(first));
	}
}

void PpcIRRegCache::SetNativeRegValue(IRNativeReg nreg, uint32_t imm) {
	_dbg_assert_(nreg >= 0 && nreg < NUM_PPC_GPRS);
	emit_->MOVI2R((PpcReg)nreg, imm);
}

void PpcIRRegCache::StoreRegValue(IRReg mreg, uint32_t imm) {
	if (mreg == MIPS_REG_ZERO)
		return;
	_dbg_assert_(IsValidGPR(mreg));
	emit_->MOVI2R(SCRATCH_FLUSH, imm);
	emit_->STW(SCRATCH_FLUSH, CTXREG, (s16)GetMipsRegOffset(mreg));
}

}  // namespace MIPSComp

#endif  // PPSSPP_ARCH(POWERPC)
