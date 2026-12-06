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
#include "Core/MIPS/MIPSVFPUUtils.h"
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
		regs_.SpillLockFPR(inst.src1, inst.src2);
		PpcFReg f1 = regs_.MapFPR(inst.src1);
		PpcFReg f2 = regs_.MapFPR(inst.src2);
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

	case IROp::FSqrt:
		CompIR_FSpecial(inst);
		break;

	case IROp::FpCtrlToReg:
		CompIR_Generic(inst);
		break;

	case IROp::VfpuCtrlToReg:
	{
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		LWZ(d, CTXREG, (s16)(offsetof(MIPSState, vfpuCtrl) + inst.src1 * 4));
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

	case IROp::FpCtrlToReg:
		CompIR_Generic(inst);
		break;

	case IROp::VfpuCtrlToReg:
	{
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		LWZ(d, CTXREG, (s16)(offsetof(MIPSState, vfpuCtrl) + inst.src1 * 4));
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_FCompare(IRInst inst) {
	if (inst.op == IROp::FCmpVfpuBit) {
		const int op = inst.dest & 0xF;
		const int bitPos = inst.dest >> 4;
		if (bitPos >= 6) {
			CompIR_Generic(inst);
			return;
		}
		switch (op) {
		case VC_TR:
			LI(SCRATCH2, 1);
			break;
		case VC_FL:
			LI(SCRATCH2, 0);
			break;
		case VC_EZ:
		case VC_NZ:
		{
			LI(SCRATCH2, 0);
			STW(SCRATCH2, R_SP, PPC_SCRATCH_TEMP_OFFSET);
			LFS(F0, R_SP, PPC_SCRATCH_TEMP_OFFSET);
			PpcFReg f1 = regs_.MapFPR(inst.src1);
			FCMPU(f1, F0);
			MFCR(SCRATCH1);
			RLWINM(SCRATCH2, SCRATCH1, 2 + 1, 31, 31);
			if (op == VC_NZ)
				XORI(SCRATCH2, SCRATCH2, 1);
			break;
		}
		case VC_EQ:
		case VC_NE:
		case VC_LT:
		case VC_LE:
		case VC_GT:
		case VC_GE:
		{
			regs_.SpillLockFPR(inst.src1, inst.src2);
			PpcFReg f1 = regs_.MapFPR(inst.src1);
			PpcFReg f2 = regs_.MapFPR(inst.src2);
			FCMPU(f1, f2);
			MFCR(SCRATCH1);
			if (op == VC_EQ) {
				RLWINM(SCRATCH2, SCRATCH1, 2 + 1, 31, 31);
			} else if (op == VC_NE) {
				RLWINM(SCRATCH2, SCRATCH1, 2 + 1, 31, 31);
				XORI(SCRATCH2, SCRATCH2, 1);
			} else if (op == VC_LT) {
				RLWINM(SCRATCH2, SCRATCH1, 0 + 1, 31, 31);
			} else if (op == VC_LE) {
				RLWINM(SCRATCH2, SCRATCH1, 0 + 1, 31, 31);
				RLWINM(SCRATCH3, SCRATCH1, 2 + 1, 31, 31);
				OR(SCRATCH2, SCRATCH2, SCRATCH3);
			} else if (op == VC_GT) {
				RLWINM(SCRATCH2, SCRATCH1, 1 + 1, 31, 31);
			} else {
				RLWINM(SCRATCH2, SCRATCH1, 1 + 1, 31, 31);
				RLWINM(SCRATCH3, SCRATCH1, 2 + 1, 31, 31);
				OR(SCRATCH2, SCRATCH2, SCRATCH3);
			}
			break;
		}
		default:
			CompIR_Generic(inst);
			return;
		}
		const int ccOff = offsetof(MIPSState, vfpuCtrl[VFPU_CTRL_CC]);
		LWZ(SCRATCH1, CTXREG, ccOff);
		RLWIMI(SCRATCH1, SCRATCH2, bitPos, 31 - bitPos, 31 - bitPos);
		STW(SCRATCH1, CTXREG, ccOff);
		return;
	}

	if (inst.op == IROp::FCmpVfpuAggregate) {
		const u32 mask = inst.dest;
		if (mask == 0 || mask > 0x3F) {
			CompIR_Generic(inst);
			return;
		}
		const int ccOff = offsetof(MIPSState, vfpuCtrl[VFPU_CTRL_CC]);
		LWZ(SCRATCH1, CTXREG, ccOff);
		ANDI_(SCRATCH2, SCRATCH1, mask);
		RLWINM(SCRATCH1, SCRATCH1, 0, 28, 25);
		FixupBranch noAny = BC(CondEQ());
		ORI(SCRATCH1, SCRATCH1, 0x10);
		CMPWI(SCRATCH2, mask);
		FixupBranch noAll = BC(CondNE());
		ORI(SCRATCH1, SCRATCH1, 0x20);
		SetJumpTarget(noAll);
		SetJumpTarget(noAny);
		STW(SCRATCH1, CTXREG, ccOff);
		return;
	}

	if (inst.op == IROp::FCmovVfpuCC) {
		if (inst.dest == inst.src1)
			return;
		const int bitPos = inst.src2 & 0xf;
		const u32 match = (u32)inst.src2 >> 7;
		const int ccOff = offsetof(MIPSState, vfpuCtrl[VFPU_CTRL_CC]);
		regs_.SpillLockFPR(inst.src1, inst.dest);
		PpcFReg s1 = regs_.MapFPR(inst.src1);
		PpcFReg d = regs_.MapFPR(inst.dest, MIPSMap::DIRTY);
		LWZ(SCRATCH1, CTXREG, ccOff);
		RLWINM(SCRATCH1, SCRATCH1, (32 - bitPos) & 31, 31, 31);
		CMPWI(SCRATCH1, match);
		FixupBranch skip = BC(CondNE());
		FMR(d, s1);
		SetJumpTarget(skip);
		return;
	}

	if (inst.op != IROp::FCmp) {
		CompIR_Generic(inst);
		return;
	}

	if ((IRFpCompareMode)inst.dest == IRFpCompareMode::False) {
		regs_.SetGPRImm(IRREG_FPCOND, 0);
		return;
	}

	regs_.SpillLockFPR(inst.src1, inst.src2);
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

	case IROp::FpCtrlToReg:
		CompIR_Generic(inst);
		break;

	case IROp::VfpuCtrlToReg:
	{
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		LWZ(d, CTXREG, (s16)(offsetof(MIPSState, vfpuCtrl) + inst.src1 * 4));
		break;
	}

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
	case IROp::FpCtrlToReg:
		CompIR_Generic(inst);
		break;

	case IROp::VfpuCtrlToReg:
	{
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		LWZ(d, CTXREG, (s16)(offsetof(MIPSState, vfpuCtrl) + inst.src1 * 4));
		break;
	}

	default:
		CompIR_Generic(inst);
		return;
	}

	regs_.SpillLockGPR(inst.src1, inst.src2);
	PpcReg s1 = regs_.MapGPR(inst.src1);
	PpcReg s2 = regs_.MapGPR(inst.src2);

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

	case IROp::Vec4Blend:
	{
		bool hasCrossAlias = false;
		for (int i = 0; i < 4; i++) {
			IRReg s = ((inst.constant >> i) & 1) ? (inst.src2 + i) : (inst.src1 + i);
			if (s != inst.dest + i && s >= inst.dest && s < inst.dest + 4) {
				hasCrossAlias = true;
				break;
			}
		}
		if (hasCrossAlias) {
			CompIR_Generic(inst);
			break;
		}
		for (int i = 0; i < 4; i++) {
			IRReg s = ((inst.constant >> i) & 1) ? (inst.src2 + i) : (inst.src1 + i);
			if (s == inst.dest + i)
				continue;
			PpcFReg fs = regs_.MapFPR(s);
			regs_.SpillLockFPR(s);
			PpcFReg fd = regs_.MapFPR(inst.dest + i, MIPSMap::NOINIT);
			FMR(fd, fs);
		}
		break;
	}

	case IROp::FpCtrlToReg:
		CompIR_Generic(inst);
		break;

	case IROp::VfpuCtrlToReg:
	{
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		LWZ(d, CTXREG, (s16)(offsetof(MIPSState, vfpuCtrl) + inst.src1 * 4));
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_VecHoriz(IRInst inst) {
	switch (inst.op) {
	case IROp::Vec4VfpuDot:
	{
		for (int i = 0; i < 4; i++) {
			regs_.SpillLockFPR(inst.src1 + i, inst.src2 + i);
			PpcFReg f1 = regs_.MapFPR(inst.src1 + i);
			PpcFReg f2 = regs_.MapFPR(inst.src2 + i);
			if (i == 0)
				FMULS(F0, f1, f2);
			else
				FMADDS(F0, f1, f2, F0);
		}
		PpcFReg fd = regs_.MapFPR(inst.dest, MIPSMap::NOINIT);
		FMR(fd, F0);
		break;
	}
	case IROp::FpCtrlToReg:
		CompIR_Generic(inst);
		break;

	case IROp::VfpuCtrlToReg:
	{
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		LWZ(d, CTXREG, (s16)(offsetof(MIPSState, vfpuCtrl) + inst.src1 * 4));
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
			regs_.SpillLockFPR(inst.src1 + i, inst.src2 + i);
			PpcFReg f1 = regs_.MapFPR(inst.src1 + i);
			PpcFReg f2 = regs_.MapFPR(inst.src2 + i);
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

	case IROp::FpCtrlToReg:
		CompIR_Generic(inst);
		break;

	case IROp::VfpuCtrlToReg:
	{
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		LWZ(d, CTXREG, (s16)(offsetof(MIPSState, vfpuCtrl) + inst.src1 * 4));
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

static const double s_int32ToDoubleBias = 4503601774854144.0;  // 2^52 + 2^31 (0x4330000080000000)
static const float s_constZero = 0.0f;
static const float s_constOne = 1.0f;
static const float s_constMinusOne = -1.0f;

void PpcJitBackend::CompIR_FSat(IRInst inst) {
	PpcFReg s1 = regs_.MapFPR(inst.src1);
	regs_.SpillLockFPR(inst.src1);
	PpcFReg d = regs_.MapFPR(inst.dest, MIPSMap::NOINIT);
	MOVP2R(SCRATCH1, &s_constZero);
	LFS(F0, SCRATCH1, 0);
	MOVP2R(SCRATCH2, &s_constOne);
	LFS(F1, SCRATCH2, 0);
	if (inst.op == IROp::FSat0_1) {
		FSEL(d, s1, s1, F0);
		FSUBS(F0, F1, d);
		FSEL(d, F0, d, F1);
	} else if (inst.op == IROp::FSatMinus1_1) {
		// Safe when d == s1: compare with -1.0 and 1.0 before writing d.
		FCMPU(s1, s1, 0);
		FixupBranch notNaN = BC(Cond{ CrBit::SO, false, 0 });
		FMR(d, F0);
		FixupBranch doneNaN = B();
		SetJumpTarget(notNaN);
		MOVP2R(SCRATCH1, &s_constMinusOne);
		LFS(F0, SCRATCH1, 0);
		FCMPU(s1, F0, 0);
		FixupBranch geMin = BC(CondGE());
		FMR(d, F0);
		FixupBranch doneMin = B();
		SetJumpTarget(geMin);
		FCMPU(s1, F1, 0);
		FixupBranch leMax = BC(CondLE());
		FMR(d, F1);
		FixupBranch doneMax = B();
		SetJumpTarget(leMax);
		if (d != s1)
			FMR(d, s1);
		SetJumpTarget(doneNaN);
		SetJumpTarget(doneMin);
		SetJumpTarget(doneMax);
	} else {
		CompIR_Generic(inst);
	}
}

void PpcJitBackend::CompIR_FRound(IRInst inst) {
	switch (inst.op) {
	case IROp::FTrunc:
	{
		PpcFReg s1 = regs_.MapFPR(inst.src1);
		// fctiwz truncates toward zero and saturates +/-inf and out-of-range to 0x7FFFFFFF / 0x80000000.
		// Only NaN differs from PSP SaturatedFloatToInt (PPC gives 0x80000000, PSP wants 0x7FFFFFFF).
		FCTIWZ(F0, s1);
		FCMPU(s1, s1, 0);
		regs_.DiscardFPR(inst.dest);
		LI(SCRATCH1, FPROffset(inst.dest));
		STFIWX(F0, CTXREG, SCRATCH1);
		FixupBranch notNaN = BC(Cond{ CrBit::SO, false, 0 });
		MOVI2R(SCRATCH1, 0x7FFFFFFF);
		StoreFPRBits(SCRATCH1, inst.dest);
		SetJumpTarget(notNaN);
		break;
	}
	case IROp::FpCtrlToReg:
		CompIR_Generic(inst);
		break;

	case IROp::VfpuCtrlToReg:
	{
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		LWZ(d, CTXREG, (s16)(offsetof(MIPSState, vfpuCtrl) + inst.src1 * 4));
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

static const float s_pow2[32] = {
	1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f, 64.0f, 128.0f,
	256.0f, 512.0f, 1024.0f, 2048.0f, 4096.0f, 8192.0f, 16384.0f, 32768.0f,
	65536.0f, 131072.0f, 262144.0f, 524288.0f, 1048576.0f, 2097152.0f, 4194304.0f, 8388608.0f,
	16777216.0f, 33554432.0f, 67108864.0f, 134217728.0f, 268435456.0f, 536870912.0f, 1073741824.0f, 2147483648.0f,
};
static const float s_invPow2[32] = {
	1.0f, 0.5f, 0.25f, 0.125f, 1.0f / 16.0f, 1.0f / 32.0f, 1.0f / 64.0f, 1.0f / 128.0f,
	1.0f / 256.0f, 1.0f / 512.0f, 1.0f / 1024.0f, 1.0f / 2048.0f, 1.0f / 4096.0f, 1.0f / 8192.0f, 1.0f / 16384.0f, 1.0f / 32768.0f,
	1.0f / 65536.0f, 1.0f / 131072.0f, 1.0f / 262144.0f, 1.0f / 524288.0f, 1.0f / 1048576.0f, 1.0f / 2097152.0f, 1.0f / 4194304.0f, 1.0f / 8388608.0f,
	1.0f / 16777216.0f, 1.0f / 33554432.0f, 1.0f / 67108864.0f, 1.0f / 134217728.0f, 1.0f / 268435456.0f, 1.0f / 536870912.0f, 1.0f / 1073741824.0f, 1.0f / 2147483648.0f,
};

void PpcJitBackend::CompIR_FCvt(IRInst inst) {
	switch (inst.op) {
	case IROp::FCvtSW:
	case IROp::FCvtScaledSW:
	{
		regs_.FlushFPR(inst.src1);
		LoadFPRBits(SCRATCH1, inst.src1);
		PpcFReg d = regs_.MapFPR(inst.dest, MIPSMap::NOINIT);
		// Exact 32-bit signed int -> double -> float via 2^52 + (x ^ 0x80000000) - (2^52 + 2^31).
		LIS(SCRATCH2, 0x4330);
		XORIS(SCRATCH1, SCRATCH1, 0x8000);
		STW(SCRATCH2, R_SP, PPC_SCRATCH_TEMP_OFFSET);
		STW(SCRATCH1, R_SP, PPC_SCRATCH_TEMP_OFFSET + 4);
		LFD(F0, R_SP, PPC_SCRATCH_TEMP_OFFSET);
		MOVP2R(SCRATCH2, &s_int32ToDoubleBias);
		LFD(F1, SCRATCH2, 0);
		FSUB(d, F0, F1);
		FRSP(d, d);
		if (inst.op == IROp::FCvtScaledSW && (inst.src2 & 0x1F) != 0) {
			MOVP2R(SCRATCH2, &s_invPow2[inst.src2 & 0x1F]);
			LFS(F1, SCRATCH2, 0);
			FMULS(d, d, F1);
		}
		break;
	}
	case IROp::FCvtScaledWS:
	{
		IRRoundMode mode = IRRoundMode(inst.src2 >> 6);
		if (mode != IRRoundMode::RINT_0 && mode != IRRoundMode::CAST_1) {
			CompIR_Generic(inst);
			break;
		}
		PpcFReg s1 = regs_.MapFPR(inst.src1);
		int scale = inst.src2 & 0x1F;
		if (scale != 0) {
			MOVP2R(SCRATCH2, &s_pow2[scale]);
			LFS(F1, SCRATCH2, 0);
			FMULS(F0, s1, F1);
			if (mode == IRRoundMode::CAST_1)
				FCTIWZ(F0, F0);
			else
				FCTIW(F0, F0);
		} else {
			if (mode == IRRoundMode::CAST_1)
				FCTIWZ(F0, s1);
			else
				FCTIW(F0, s1);
		}
		FCMPU(s1, s1, 0);
		regs_.DiscardFPR(inst.dest);
		LI(SCRATCH1, FPROffset(inst.dest));
		STFIWX(F0, CTXREG, SCRATCH1);
		FixupBranch notNaN = BC(Cond{ CrBit::SO, false, 0 });
		MOVI2R(SCRATCH1, 0x7FFFFFFF);
		StoreFPRBits(SCRATCH1, inst.dest);
		SetJumpTarget(notNaN);
		break;
	}
	case IROp::FpCtrlToReg:
		CompIR_Generic(inst);
		break;

	case IROp::VfpuCtrlToReg:
	{
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		LWZ(d, CTXREG, (s16)(offsetof(MIPSState, vfpuCtrl) + inst.src1 * 4));
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

alignas(4) static const float s_oneFloat = 1.0f;
alignas(4) static const float s_halfFloat = 0.5f;
alignas(4) static const float s_onePointFiveFloat = 1.5f;
alignas(4) static const u32 s_floatPosInfBits = 0x7F800000u;

extern "C" {
static float PpcHelper_VfpuSin(float x) { return vfpu_sin(x); }
static float PpcHelper_VfpuCos(float x) { return vfpu_cos(x); }
static float PpcHelper_VfpuAsin(float x) { return vfpu_asin(x); }
static void PpcHelper_VfpuSinCos(float x, float *out) { vfpu_sincos(x, out[0], out[1]); }
}

void PpcJitBackend::CompIR_FSpecial(IRInst inst) {
	if (inst.op == IROp::FSin || inst.op == IROp::FCos || inst.op == IROp::FAsin) {
		PpcFReg s1 = regs_.MapFPR(inst.src1);
		FMR(F1, s1);
		regs_.FlushBeforeCall();
		const void *fn = inst.op == IROp::FSin ? (const void *)&PpcHelper_VfpuSin
			: (inst.op == IROp::FCos ? (const void *)&PpcHelper_VfpuCos : (const void *)&PpcHelper_VfpuAsin);
		QuickCallFunction(fn);
		PpcFReg d = regs_.MapFPR(inst.dest, MIPSMap::NOINIT);
		FMR(d, F1);
		return;
	}
	if (inst.op == IROp::FSinCos) {
		PpcFReg s1 = regs_.MapFPR(inst.src1);
		FMR(F1, s1);
		regs_.FlushBeforeCall();
		ADDI(R3, R_SP, PPC_SCRATCH_TEMP_OFFSET);
		QuickCallFunction((const void *)&PpcHelper_VfpuSinCos);
		PpcFReg d0 = regs_.MapFPR(inst.dest, MIPSMap::NOINIT);
		LFS(d0, R_SP, PPC_SCRATCH_TEMP_OFFSET);
		regs_.SpillLockFPR(inst.dest);
		PpcFReg d1 = regs_.MapFPR(inst.dest + 1, MIPSMap::NOINIT);
		LFS(d1, R_SP, PPC_SCRATCH_TEMP_OFFSET + 4);
		return;
	}
	if (inst.op == IROp::FRecip) {
		regs_.SpillLockFPR(inst.src1, inst.dest);
		PpcFReg s1 = regs_.MapFPR(inst.src1);
		PpcFReg d = regs_.MapFPR(inst.dest, MIPSMap::NOINIT);
		MOVP2R(SCRATCH1, &s_oneFloat);
		LFS(F0, SCRATCH1, 0);
		FDIVS(d, F0, s1);
		return;
	}

	const bool isSqrt = (inst.op == IROp::FVSqrt || inst.op == IROp::FSqrt);
	if (inst.op != IROp::FRSqrt && !isSqrt) {
		CompIR_Generic(inst);
		return;
	}

	regs_.SpillLockFPR(inst.src1, inst.dest);
	PpcFReg s1 = regs_.MapFPR(inst.src1);
	PpcFReg d = regs_.MapFPR(inst.dest, MIPSMap::NOINIT);
	const bool sameReg = (inst.src1 == inst.dest);
	if (isSqrt && sameReg) {
		STFS(s1, R_SP, PPC_SCRATCH_TEMP_OFFSET + 4);
	}

	// Fast path only for 0.0f < s1 < +Inf.
	LI(SCRATCH1, 0);
	STW(SCRATCH1, R_SP, PPC_SCRATCH_TEMP_OFFSET);
	LFS(F0, R_SP, PPC_SCRATCH_TEMP_OFFSET);
	FCMPU(s1, F0);
	FixupBranch gtZero = BC(CondGT());
	FixupBranch toSlow1 = B();
	SetJumpTarget(gtZero);

	MOVP2R(SCRATCH1, &s_floatPosInfBits);
	LFS(F0, SCRATCH1, 0);
	FCMPU(s1, F0);
	FixupBranch ltInf = BC(CondLT());
	FixupBranch toSlow2 = B();
	SetJumpTarget(ltInf);

	// Fast path: 2 Newton-Raphson iterations on frsqrte(s1).
	MOVP2R(SCRATCH1, &s_halfFloat);
	LFS(F0, SCRATCH1, 0);
	FMULS(F1, s1, F0);
	STFS(F1, R_SP, PPC_SCRATCH_TEMP_OFFSET);
	FRSQRTE(d, s1);
	MOVP2R(SCRATCH2, &s_onePointFiveFloat);

	// Iteration 1: y = y * (1.5 - halfX * y * y)
	FMUL(F0, d, d);
	FMUL(F0, F1, F0);
	LFS(F1, SCRATCH2, 0);
	FSUB(F0, F1, F0);
	FMUL(d, d, F0);

	// Iteration 2: y = y * (1.5 - halfX * y * y)
	LFS(F1, R_SP, PPC_SCRATCH_TEMP_OFFSET);
	FMUL(F0, d, d);
	FMUL(F0, F1, F0);
	LFS(F1, SCRATCH2, 0);
	FSUB(F0, F1, F0);
	FMUL(d, d, F0);

	if (isSqrt) {
		if (sameReg) {
			LFS(F0, R_SP, PPC_SCRATCH_TEMP_OFFSET + 4);
			FMULS(d, F0, d);
		} else {
			FMULS(d, s1, d);
		}
	} else {
		FRSP(d, d);
	}
	FixupBranch done = B();

	// Slow path: <= 0, NaN, +Inf
	SetJumpTarget(toSlow1);
	SetJumpTarget(toSlow2);
	if (inst.op == IROp::FRSqrt) {
		FRSQRTE(d, s1);
		FRSP(d, d);
	} else {
		LI(SCRATCH1, 0);
		STW(SCRATCH1, R_SP, PPC_SCRATCH_TEMP_OFFSET);
		LFS(F0, R_SP, PPC_SCRATCH_TEMP_OFFSET);
		FCMPU(s1, F0);
		FixupBranch notZero = BC(CondNE());
		FMR(d, F0);
		FixupBranch doneZero = B();
		SetJumpTarget(notZero);

		FixupBranch isInf = BC(CondGT());
		FRSQRTE(F1, s1);
		FMULS(d, s1, F1);
		FixupBranch doneNeg = B();
		SetJumpTarget(isInf);
		FMR(d, s1);
		SetJumpTarget(doneZero);
		SetJumpTarget(doneNeg);
	}
	SetJumpTarget(done);
}

void PpcJitBackend::CompIR_VecPack(IRInst inst) {
	switch (inst.op) {
	case IROp::Vec4Unpack8To32:
	{
		regs_.FlushFPR(inst.src1);
		for (int i = 0; i < 4; i++)
			regs_.DiscardFPR(inst.dest + i);
		LoadFPRBits(SCRATCH1, inst.src1);
		RLWINM(SCRATCH2, SCRATCH1, 24, 0, 7);
		StoreFPRBits(SCRATCH2, inst.dest + 0);
		RLWINM(SCRATCH2, SCRATCH1, 16, 0, 7);
		StoreFPRBits(SCRATCH2, inst.dest + 1);
		RLWINM(SCRATCH2, SCRATCH1, 8, 0, 7);
		StoreFPRBits(SCRATCH2, inst.dest + 2);
		RLWINM(SCRATCH2, SCRATCH1, 0, 0, 7);
		StoreFPRBits(SCRATCH2, inst.dest + 3);
		break;
	}
	case IROp::Vec4DuplicateUpperBitsAndShift1:
	{
		for (int i = 0; i < 4; i++) {
			regs_.FlushFPR(inst.src1 + i);
			regs_.DiscardFPR(inst.dest + i);
			LoadFPRBits(SCRATCH1, inst.src1 + i);
			RLWINM(SCRATCH2, SCRATCH1, 24, 8, 31);
			OR(SCRATCH1, SCRATCH1, SCRATCH2);
			RLWINM(SCRATCH2, SCRATCH1, 16, 16, 31);
			OR(SCRATCH1, SCRATCH1, SCRATCH2);
			RLWINM(SCRATCH1, SCRATCH1, 31, 1, 31);
			StoreFPRBits(SCRATCH1, inst.dest + i);
		}
		break;
	}
	case IROp::Vec4Pack31To8:
	{
		for (int i = 0; i < 4; i++) {
			regs_.FlushFPR(inst.src1 + i);
			LoadFPRBits(SCRATCH1, inst.src1 + i);
			SRAWI(SCRATCH1, SCRATCH1, 23);
			CMPWI(SCRATCH1, 0);
			FixupBranch nonNeg = BC(CondGE());
			LI(SCRATCH1, 0);
			SetJumpTarget(nonNeg);
			if (i == 0) {
				RLWINM(SCRATCH3, SCRATCH1, 0, 24, 31);
			} else {
				RLWIMI(SCRATCH3, SCRATCH1, i * 8, 24 - i * 8, 31 - i * 8);
			}
		}
		regs_.DiscardFPR(inst.dest);
		StoreFPRBits(SCRATCH3, inst.dest);
		break;
	}
	default:
		CompIR_Generic(inst);
		break;
	}
}

}  // namespace MIPSComp

#endif  // PPSSPP_ARCH(POWERPC)
