// Copyright (c) 2026- PPSSPP Project.

// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 2.0 or later versions.

// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License 2.0 for more details.

// A copy of the GPL 2.0 should have been included with the program.
// If not, see http://www.gnu.org/licenses/

// FPU, VFPU (the simple vector ops), multiplies and transfers for the PowerPC JIT.
//
// The arithmetic uses the host's single precision ops, the same ones the IR interpreter compiles to
// on this CPU, so results match it. Moves, negation and abs work on the bits in GPRs, so NaNs keep
// their payloads. Anything with special PSP rounding or edge cases goes to the interpreter.

#include "ppsspp_config.h"

#if PPSSPP_ARCH(POWERPC)

#include <cstddef>
#include <cstring>

#include "Core/MIPS/MIPS.h"
#include "Core/MIPS/PPC/PpcJit.h"

namespace MIPSComp {

using namespace PpcGen;

static constexpr PpcReg SCRATCH1 = R3;
static constexpr PpcReg SCRATCH2 = R4;
static constexpr PpcReg SCRATCH3 = R5;
static constexpr PpcReg SCRATCH4 = R6;
static constexpr PpcReg MEMBASEREG = R30;
static constexpr PpcReg CTXREG = R31;

static inline s16 FPROffset(IRReg reg) {
	return (s16)(offsetof(MIPSState, f) + reg * 4);
}

static inline s16 GPRSlot(IRReg reg) {
	return (s16)(offsetof(MIPSState, r) + reg * 4);
}

void PpcJitBackend::LoadFPRBits(PpcReg r, IRReg ir) {
	LWZ(r, CTXREG, FPROffset(ir));
}

void PpcJitBackend::StoreFPRBits(PpcReg r, IRReg ir) {
	STW(r, CTXREG, FPROffset(ir));
}

void PpcJitBackend::LoadFPR(PpcFReg f, IRReg ir) {
	LFS(f, CTXREG, FPROffset(ir));
}

void PpcJitBackend::StoreFPR(PpcFReg f, IRReg ir) {
	STFS(f, CTXREG, FPROffset(ir));
}

void PpcJitBackend::CompIR_FLoad(IRInst inst) {
	if (inst.op != IROp::LoadFloat) {
		CompIR_Generic(inst);
		return;
	}
	PpcReg addr = SCRATCH1;
	if (regs_.IsGPRImm(inst.src1)) {
		u32 ea = (regs_.GetGPRImm(inst.src1) + inst.constant) & Memory::MEMVIEW32_MASK;
		MOVI2R(addr, ea);
	} else {
		PpcReg base = regs_.MapGPR(inst.src1);
		addr = GuestAddress(base, (s32)inst.constant, SCRATCH1);
	}
	regs_.DiscardFPR(inst.dest);
	LWBRX(SCRATCH2, MEMBASEREG, addr);
	StoreFPRBits(SCRATCH2, inst.dest);
}

void PpcJitBackend::CompIR_FStore(IRInst inst) {
	if (inst.op != IROp::StoreFloat) {
		CompIR_Generic(inst);
		return;
	}
	PpcReg addr = SCRATCH1;
	if (regs_.IsGPRImm(inst.src1)) {
		u32 ea = (regs_.GetGPRImm(inst.src1) + inst.constant) & Memory::MEMVIEW32_MASK;
		MOVI2R(addr, ea);
	} else {
		PpcReg base = regs_.MapGPR(inst.src1);
		addr = GuestAddress(base, (s32)inst.constant, SCRATCH1);
	}
	regs_.FlushFPR(inst.src3);
	LoadFPRBits(SCRATCH2, inst.src3);
	STWBRX(SCRATCH2, MEMBASEREG, addr);
}

void PpcJitBackend::CompIR_VecLoad(IRInst inst) {
	if (inst.op != IROp::LoadVec4) {
		CompIR_Generic(inst);
		return;
	}
	PpcReg addr = SCRATCH1;
	if (regs_.IsGPRImm(inst.src1)) {
		u32 ea = (regs_.GetGPRImm(inst.src1) + inst.constant) & Memory::MEMVIEW32_MASK;
		MOVI2R(addr, ea);
	} else {
		PpcReg base = regs_.MapGPR(inst.src1);
		addr = GuestAddress(base, (s32)inst.constant, SCRATCH1);
	}
	for (int i = 0; i < 4; i++) {
		if (i != 0)
			ADDI(addr, addr, 4);
		regs_.DiscardFPR(inst.dest + i);
		LWBRX(SCRATCH2, MEMBASEREG, addr);
		StoreFPRBits(SCRATCH2, inst.dest + i);
	}
}

void PpcJitBackend::CompIR_VecStore(IRInst inst) {
	if (inst.op != IROp::StoreVec4) {
		CompIR_Generic(inst);
		return;
	}
	PpcReg addr = SCRATCH1;
	if (regs_.IsGPRImm(inst.src1)) {
		u32 ea = (regs_.GetGPRImm(inst.src1) + inst.constant) & Memory::MEMVIEW32_MASK;
		MOVI2R(addr, ea);
	} else {
		PpcReg base = regs_.MapGPR(inst.src1);
		addr = GuestAddress(base, (s32)inst.constant, SCRATCH1);
	}
	for (int i = 0; i < 4; i++) {
		if (i != 0)
			ADDI(addr, addr, 4);
		regs_.FlushFPR(inst.src3 + i);
		LoadFPRBits(SCRATCH2, inst.src3 + i);
		STWBRX(SCRATCH2, MEMBASEREG, addr);
	}
}

void PpcJitBackend::CompIR_FArith(IRInst inst) {
	switch (inst.op) {
	case IROp::FAdd:
	case IROp::FSub:
	case IROp::FMul:
	case IROp::FDiv:
	{
		PpcFReg f1 = regs_.MapFPR(inst.src1);
		PpcFReg f2 = regs_.MapFPR(inst.src2);
		regs_.SpillLockFPR(inst.src1, inst.src2);
		PpcFReg fd = regs_.MapFPR(inst.dest, MIPSMap::NOINIT);
		if (inst.op == IROp::FAdd)
			FADDS(fd, f1, f2);
		else if (inst.op == IROp::FSub)
			FSUBS(fd, f1, f2);
		else if (inst.op == IROp::FMul)
			FMULS(fd, f1, f2);  // inf * 0 gives PowerPC's default NaN, 0x7FC00000, as the PSP does.
		else
			FDIVS(fd, f1, f2);
		break;
	}

	case IROp::FNeg:
	{
		PpcFReg f1 = regs_.MapFPR(inst.src1);
		regs_.SpillLockFPR(inst.src1);
		PpcFReg fd = regs_.MapFPR(inst.dest, MIPSMap::NOINIT);
		FNEG(fd, f1);
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_FAssign(IRInst inst) {
	switch (inst.op) {
	case IROp::FMov:
	{
		PpcFReg f1 = regs_.MapFPR(inst.src1);
		regs_.SpillLockFPR(inst.src1);
		PpcFReg fd = regs_.MapFPR(inst.dest, MIPSMap::NOINIT);
		if (fd != f1)
			FMR(fd, f1);
		break;
	}

	case IROp::FAbs:
	{
		PpcFReg f1 = regs_.MapFPR(inst.src1);
		regs_.SpillLockFPR(inst.src1);
		PpcFReg fd = regs_.MapFPR(inst.dest, MIPSMap::NOINIT);
		FABS(fd, f1);
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_FCompare(IRInst inst) {
	if (inst.op != IROp::FCmp) {
		CompIR_Generic(inst);
		return;
	}

	if ((IRFpCompareMode)inst.dest == IRFpCompareMode::False) {
		regs_.SetGPRImm(IRREG_FPCOND, 0);
		return;
	}

	PpcFReg f1 = regs_.MapFPR(inst.src1);
	PpcFReg f2 = regs_.MapFPR(inst.src2);
	PpcReg fpcond = regs_.MapGPR(IRREG_FPCOND, MIPSMap::NOINIT);
	FCMPU(f1, f2);
	// cr0 is the top nibble of the cr: LT, GT, EQ, UN. Rotate the wanted bit down to bit 31.
	MFCR(SCRATCH1);
	auto bit = [&](PpcReg dst, int crBit) {
		RLWINM(dst, SCRATCH1, crBit + 1, 31, 31);
	};
	switch ((IRFpCompareMode)inst.dest) {
	case IRFpCompareMode::EitherUnordered:
		bit(fpcond, 3);
		break;
	case IRFpCompareMode::EqualOrdered:
		bit(fpcond, 2);
		break;
	case IRFpCompareMode::EqualUnordered:
		bit(fpcond, 2);
		bit(SCRATCH3, 3);
		OR(fpcond, fpcond, SCRATCH3);
		break;
	case IRFpCompareMode::LessEqualOrdered:
		bit(fpcond, 0);
		bit(SCRATCH3, 2);
		OR(fpcond, fpcond, SCRATCH3);
		break;
	case IRFpCompareMode::LessEqualUnordered:
		// !(a > b)
		bit(fpcond, 1);
		XORI(fpcond, fpcond, 1);
		break;
	case IRFpCompareMode::LessOrdered:
		bit(fpcond, 0);
		break;
	case IRFpCompareMode::LessUnordered:
		// !(a >= b): less, or unordered.
		bit(fpcond, 0);
		bit(SCRATCH3, 3);
		OR(fpcond, fpcond, SCRATCH3);
		break;
	default:
		LI(fpcond, 0);
		break;
	}
}

void PpcJitBackend::CompIR_Transfer(IRInst inst) {
	switch (inst.op) {
	case IROp::FMovFromGPR:
		if (regs_.IsGPRImm(inst.src1)) {
			regs_.DiscardFPR(inst.dest);
			MOVI2R(SCRATCH1, regs_.GetGPRImm(inst.src1));
			StoreFPRBits(SCRATCH1, inst.dest);
		} else {
			PpcReg s1 = regs_.MapGPR(inst.src1);
			regs_.DiscardFPR(inst.dest);
			StoreFPRBits(s1, inst.dest);
		}
		break;

	case IROp::FMovToGPR:
	{
		regs_.FlushFPR(inst.src1);
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		LoadFPRBits(d, inst.src1);
		break;
	}

	case IROp::FpCondFromReg:
		if (regs_.IsGPRImm(inst.src1)) {
			regs_.SetGPRImm(IRREG_FPCOND, regs_.GetGPRImm(inst.src1));
		} else {
			PpcReg s1 = regs_.MapGPR(inst.src1);
			regs_.SpillLockGPR(inst.src1);
			PpcReg fc = regs_.MapGPR(IRREG_FPCOND, MIPSMap::NOINIT);
			if (fc != s1)
				MR(fc, s1);
		}
		break;

	case IROp::FpCondToReg:
		if (regs_.IsGPRImm(IRREG_FPCOND)) {
			regs_.SetGPRImm(inst.dest, regs_.GetGPRImm(IRREG_FPCOND));
		} else {
			PpcReg fc = regs_.MapGPR(IRREG_FPCOND);
			regs_.SpillLockGPR(IRREG_FPCOND);
			PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
			if (d != fc)
				MR(d, fc);
		}
		break;

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Mult(IRInst inst) {
	const bool isSigned = inst.op == IROp::Mult || inst.op == IROp::Madd || inst.op == IROp::Msub;
	switch (inst.op) {
	case IROp::Mult:
	case IROp::MultU:
	case IROp::Madd:
	case IROp::MaddU:
	case IROp::Msub:
	case IROp::MsubU:
		break;
	default:
		CompIR_Generic(inst);
		return;
	}

	PpcReg s1 = regs_.MapGPR(inst.src1);
	PpcReg s2 = regs_.MapGPR(inst.src2);
	regs_.SpillLockGPR(inst.src1, inst.src2);

	// The 64-bit product in SCRATCH4 (high) : SCRATCH3 (low).
	MULLW(SCRATCH3, s1, s2);
	if (isSigned)
		MULHW(SCRATCH4, s1, s2);
	else
		MULHWU(SCRATCH4, s1, s2);

	if (inst.op == IROp::Mult || inst.op == IROp::MultU) {
		PpcReg lo = regs_.MapGPR(IRREG_LO, MIPSMap::NOINIT);
		regs_.SpillLockGPR(IRREG_LO);
		PpcReg hi = regs_.MapGPR(IRREG_HI, MIPSMap::NOINIT);
		MR(lo, SCRATCH3);
		MR(hi, SCRATCH4);
		return;
	}

	PpcReg lo = regs_.MapGPR(IRREG_LO, MIPSMap::DIRTY);
	regs_.SpillLockGPR(IRREG_LO);
	PpcReg hi = regs_.MapGPR(IRREG_HI, MIPSMap::DIRTY);
	if (inst.op == IROp::Madd || inst.op == IROp::MaddU) {
		ADDC(lo, lo, SCRATCH3);
		ADDE(hi, hi, SCRATCH4);
	} else {
		// HI:LO - product. subfc/subfe compute rb - ra.
		SUBFC(lo, SCRATCH3, lo);
		SUBFE(hi, SCRATCH4, hi);
	}
}

void PpcJitBackend::CompIR_VecAssign(IRInst inst) {
	switch (inst.op) {
	case IROp::Vec4Mov:
		for (int i = 0; i < 4; i++) {
			PpcFReg f1 = regs_.MapFPR(inst.src1 + i);
			regs_.SpillLockFPR(inst.src1 + i);
			PpcFReg fd = regs_.MapFPR(inst.dest + i, MIPSMap::NOINIT);
			if (fd != f1)
				FMR(fd, f1);
		}
		break;

	case IROp::Vec4Init:
	{
		static const float initValues[7][4] = {
			{ 0.0f, 0.0f, 0.0f, 0.0f },
			{ 1.0f, 1.0f, 1.0f, 1.0f },
			{ -1.0f, -1.0f, -1.0f, -1.0f },
			{ 1.0f, 0.0f, 0.0f, 0.0f },
			{ 0.0f, 1.0f, 0.0f, 0.0f },
			{ 0.0f, 0.0f, 1.0f, 0.0f },
			{ 0.0f, 0.0f, 0.0f, 1.0f },
		};
		if (inst.src1 >= 7) {
			CompIR_Generic(inst);
			return;
		}
		for (int i = 0; i < 4; i++) {
			regs_.DiscardFPR(inst.dest + i);
			u32 bits;
			memcpy(&bits, &initValues[inst.src1][i], 4);
			MOVI2R(SCRATCH1, bits);
			StoreFPRBits(SCRATCH1, inst.dest + i);
		}
		break;
	}

	case IROp::Vec4Shuffle:
	{
		// Read all four first: the destination can overlap the source.
		static const PpcReg lanes[4] = { R3, R4, R5, R6 };
		for (int i = 0; i < 4; i++) {
			IRReg src = inst.src1 + Vec4ShuffleLane(inst.src2, i);
			regs_.FlushFPR(src);
			LoadFPRBits(lanes[i], src);
		}
		for (int i = 0; i < 4; i++) {
			regs_.DiscardFPR(inst.dest + i);
			StoreFPRBits(lanes[i], inst.dest + i);
		}
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_VecArith(IRInst inst) {
	switch (inst.op) {
	case IROp::Vec4Add:
	case IROp::Vec4Sub:
	case IROp::Vec4Mul:
	case IROp::Vec4Div:
		for (int i = 0; i < 4; i++) {
			PpcFReg f1 = regs_.MapFPR(inst.src1 + i);
			PpcFReg f2 = regs_.MapFPR(inst.src2 + i);
			regs_.SpillLockFPR(inst.src1 + i, inst.src2 + i);
			PpcFReg fd = regs_.MapFPR(inst.dest + i, MIPSMap::NOINIT);
			if (inst.op == IROp::Vec4Add)
				FADDS(fd, f1, f2);
			else if (inst.op == IROp::Vec4Sub)
				FSUBS(fd, f1, f2);
			else if (inst.op == IROp::Vec4Mul)
				FMULS(fd, f1, f2);
			else
				FDIVS(fd, f1, f2);
		}
		break;

	case IROp::Vec4Scale:
	{
		// The factor first: it may be one of the destination lanes.
		PpcFReg fScale = regs_.MapFPR(inst.src2);
		regs_.SpillLockFPR(inst.src2);
		// Keep scale in F1 so even if inst.src2 == inst.dest + i it is safe.
		FMR(F1, fScale);
		for (int i = 0; i < 4; i++) {
			PpcFReg f1 = regs_.MapFPR(inst.src1 + i);
			regs_.SpillLockFPR(inst.src1 + i);
			PpcFReg fd = regs_.MapFPR(inst.dest + i, MIPSMap::NOINIT);
			FMULS(fd, f1, F1);
		}
		break;
	}

	case IROp::Vec4Neg:
	case IROp::Vec4Abs:
		for (int i = 0; i < 4; i++) {
			PpcFReg f1 = regs_.MapFPR(inst.src1 + i);
			regs_.SpillLockFPR(inst.src1 + i);
			PpcFReg fd = regs_.MapFPR(inst.dest + i, MIPSMap::NOINIT);
			if (inst.op == IROp::Vec4Neg)
				FNEG(fd, f1);
			else
				FABS(fd, f1);
		}
		break;

	default:
		CompIR_Generic(inst);
		break;
	}
}

}  // namespace MIPSComp

#endif  // PPSSPP_ARCH(POWERPC)
