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

#include "ppsspp_config.h"
// #define PPC_JIT_VERIFY 1  // Diagnostic: check each native IR instruction against the interpreter.

#if PPSSPP_ARCH(POWERPC)

#include <cstddef>
#include <algorithm>

#include "Common/Log.h"
#include "Common/MemoryUtil.h"
#include "Core/Core.h"
#include "Core/CoreTiming.h"
#include "Core/MemMap.h"
#include "Core/MIPS/MIPS.h"
#include "Core/MIPS/IR/IRInterpreter.h"
#include "Core/MIPS/PPC/PpcJit.h"

namespace MIPSComp {

using namespace PpcGen;

// Fixed registers, all callee-saved so C calls keep them.
static constexpr PpcReg CTXREG = R31;
static constexpr PpcReg MEMBASEREG = R30;
static constexpr PpcReg JITBASEREG = R29;
static constexpr PpcReg DOWNCOUNTREG = R28;
// Volatile, free between ops. SCRATCH1/2 are also the first two argument registers.
static constexpr PpcReg SCRATCH1 = R3;
static constexpr PpcReg SCRATCH2 = R4;
static constexpr PpcReg SCRATCH3 = R5;
static constexpr PpcReg SCRATCH4 = R6;

// The code space is well under 32MB, so a jump within it is always a single b.
static constexpr int MIN_BLOCK_EXIT_LEN = 4;
// Room for the li/lis+ori of a PC and a b, which is what InvalidateBlock writes.
static constexpr int MIN_BLOCK_NORMAL_LEN = 12;

static constexpr int FPR_SAVE_OFFSET = PPC_FPR_SAVE_OFFSET;
static constexpr int FRAME_SIZE = PPC_FRAME_SIZE;

static_assert(offsetof(MIPSState, downcount) < 0x8000, "downcount must be reachable by d-form");
static_assert(offsetof(MIPSState, pc) < 0x8000, "pc must be reachable by d-form");
static_assert((u32)Memory::BLOCK_SHADOW_ENTRY_MASK == 0x0FFFFFFC, "expected 32-bit block shadow mask");
static_assert((u32)Memory::MEMVIEW32_MASK == 0x0FFFFFFF, "expected 32-bit memory mask");

static inline s16 GPROffset(IRReg reg) {
	return (s16)(offsetof(MIPSState, r) + reg * 4);
}

static int NativeCodeSpaceSize() {
	int size = 8 * 1024 * 1024;
#if PPSSPP_PLATFORM(WIIU)
	// The codegen area's size comes from the title's cos.xml, and may be smaller.
	size = std::min(size, (int)(WiiUCodegenFreeSize() & ~0xFFF));
#endif
	return size;
}

PpcJitBackend::PpcJitBackend(JitOptions &jitopt) : jo(jitopt), regs_(&jitopt) {
	jo.enablePointerify = false;
	jo.optimizeForInterpreter = false;
	jo.useStaticAlloc = true;
	// A checked entry at the start of each block.
	jo.useBackJump = false;

	regs_.Init(this);

	int size = NativeCodeSpaceSize();
	AllocCodeSpace(size);
	_assert_msg_(GetBasePtr() != nullptr, "PPC JIT: no executable memory");
	NOTICE_LOG(Log::JIT, "PPC JIT: code space %p (shadow %p), %d bytes", GetBasePtr(), GetWritablePtrFromCodePtr(GetBasePtr()), size);
}

PpcJitBackend::~PpcJitBackend() {
}

void PpcJitBackend::SaveDowncount() {
	STW(DOWNCOUNTREG, CTXREG, (s16)offsetof(MIPSState, downcount));
}

void PpcJitBackend::LoadDowncount() {
	LWZ(DOWNCOUNTREG, CTXREG, (s16)offsetof(MIPSState, downcount));
}

void PpcJitBackend::LoadGPR(PpcReg r, IRReg ir) {
	if (ir == MIPS_REG_ZERO)
		LI(r, 0);
	else
		LWZ(r, CTXREG, GPROffset(ir));
}

void PpcJitBackend::StoreGPR(PpcReg r, IRReg ir) {
	// Only ll can target $zero (for the llBit), and that goes through the interpreter.
	if (ir == MIPS_REG_ZERO)
		return;
	STW(r, CTXREG, GPROffset(ir));
}

void PpcJitBackend::GenerateFixedCode(MIPSState *mipsState) {
	const u8 *start = AlignCodePage();
	BeginWrite(GetMemoryProtectPageSize());

	NOTICE_LOG(Log::JIT, "PPC JIT: generating fixed code");
	hooks_.enterDispatcher = (IRNativeFuncNoArg)AlignCode16();

	// Prologue: a frame with LR saved in the caller's frame, as the ABI wants, and r14-r31.
	MFLR(R0);
	STWU(R_SP, R_SP, -FRAME_SIZE);
	STW(R0, R_SP, FRAME_SIZE + 4);
	STMW(R14, R_SP, 8);
	for (int f = 14; f < 32; ++f)
		STFD((PpcFReg)f, R_SP, FPR_SAVE_OFFSET + (f - 14) * 8);

	MOVI2R(MEMBASEREG, (u32)(uintptr_t)mipsState->space->base);
	MOVI2R(CTXREG, (u32)(uintptr_t)mipsState);
	MOVI2R(JITBASEREG, (u32)(uintptr_t)GetBasePtr());

	LoadDowncount();
	regs_.EmitLoadStaticRegisters();
	LWZ(SCRATCH1, CTXREG, (s16)offsetof(MIPSState, pc));

	outerLoopPCInR3_ = GetCodePtr();
	STW(SCRATCH1, CTXREG, (s16)offsetof(MIPSState, pc));
	outerLoop_ = GetCodePtr();
	// Advance can change the downcount (or thread), so must save/restore around it.
	SaveDowncount();
	regs_.EmitSaveStaticRegisters();
	MR(R3, CTXREG);
	QuickCallFunction((const void *)&CoreTiming::Advance);
	regs_.EmitLoadStaticRegisters();
	LoadDowncount();

	dispatcherCheckCoreState_ = GetCodePtr();
	MOVI2R(SCRATCH2, (u32)(uintptr_t)&coreState);
	LWZ(SCRATCH1, SCRATCH2, 0);
	CMPWI(SCRATCH1, 0);
	FixupBranch badCoreState = BC(CondNE());

	// We just checked coreState, so go to advance if downcount is negative.
	CMPWI(DOWNCOUNTREG, 0);
	BC(CondLT(), outerLoop_);
	FixupBranch skipToRealDispatch = B();

	dispatcherPCInR3_ = GetCodePtr();
	STW(SCRATCH1, CTXREG, (s16)offsetof(MIPSState, pc));

	hooks_.dispatcher = GetCodePtr();
	CMPWI(DOWNCOUNTREG, 0);
	FixupBranch bail = BC(CondLT());
	SetJumpTarget(skipToRealDispatch);

	dispatcherNoCheck_ = GetCodePtr();
	LWZ(SCRATCH1, CTXREG, (s16)offsetof(MIPSState, pc));
	// & BLOCK_SHADOW_ENTRY_MASK (0x0FFFFFFC).
	RLWINM(SCRATCH1, SCRATCH1, 0, 4, 29);
	MOVI2R(SCRATCH2, (u32)(uintptr_t)mipsState->space->blockShadow);
	hooks_.dispatchFetch = GetCodePtr();
	LWZX(SCRATCH1, SCRATCH2, SCRATCH1);
	// The entry is the block's offset into the code space, or 0 for none.
	CMPWI(SCRATCH1, 0);
	FixupBranch needsCompile = BC(CondEQ());
	ADD(SCRATCH1, JITBASEREG, SCRATCH1);
	MTCTR(SCRATCH1);
	BCTR();
	SetJumpTarget(needsCompile);

	// No block found, let's jit. A replacement hook's block shadow entry jumps here too.
	hooks_.blockShadowHook = GetCodePtr();
	MR(R3, CTXREG);
	QuickCallFunction((const void *)&MIPSComp::JitAt);
	// Dispatch again, through the coreState check: JitAt stops the core on a bad pc.
	B(dispatcherCheckCoreState_);

	SetJumpTarget(bail);
	MOVI2R(SCRATCH2, (u32)(uintptr_t)&coreState);
	LWZ(SCRATCH1, SCRATCH2, 0);
	CMPWI(SCRATCH1, 0);
	BC(CondEQ(), outerLoop_);

	const u8 *quitLoop = GetCodePtr();
	SetJumpTarget(badCoreState);
	SaveDowncount();
	regs_.EmitSaveStaticRegisters();
	for (int f = 14; f < 32; ++f)
		LFD((PpcFReg)f, R_SP, FPR_SAVE_OFFSET + (f - 14) * 8);
	LMW(R14, R_SP, 8);
	LWZ(R0, R_SP, FRAME_SIZE + 4);
	MTLR(R0);
	ADDI(R_SP, R_SP, FRAME_SIZE);
	BLR();

	hooks_.crashHandler = GetCodePtr();
	MOVI2R(SCRATCH2, (u32)(uintptr_t)&coreState);
	LI(SCRATCH1, (s16)CORE_RUNTIME_ERROR);
	STW(SCRATCH1, SCRATCH2, 0);
	B(quitLoop);

	// Let's spare the pre-generated code from unprotect-reprotect.
	AlignCodePage();
	jitStartOffset_ = (int)(GetCodePtr() - start);
	NOTICE_LOG(Log::JIT, "PPC JIT: fixed code emitted, copying %d bytes", jitStartOffset_);
	// Don't forget to zap the instruction cache! This must stay at the end of this function.
	FlushIcache();
	EndWrite();
	NOTICE_LOG(Log::JIT, "PPC JIT: fixed code ready, %d bytes", jitStartOffset_);
}

void PpcJitBackend::GetFixedCodeLabels(std::vector<IRNativeFixedCodeLabel> &labels) const {
	labels.push_back({ outerLoop_, "outerLoop", false });
	labels.push_back({ outerLoopPCInR3_, "outerLoopPCInR3", false });
	labels.push_back({ dispatcherCheckCoreState_, "dispatcherCheckCoreState", false });
	labels.push_back({ dispatcherPCInR3_, "dispatcherPCInR3", false });
	labels.push_back({ dispatcherNoCheck_, "dispatcherNoCheck", false });
}

#ifdef PPC_JIT_VERIFY
// Diagnostic: after each natively compiled IR instruction, run it again in the IR interpreter from the
// state before it, compare, log differences, and continue from the interpreter's result.
alignas(16) static u8 g_verifySnap[sizeof(MIPSState)];
alignas(16) static u8 g_verifyScratch[sizeof(MIPSState)];
static u32 g_verifyFails[256];

static void VerifySnapshot(MIPSState *mips) {
	memcpy(g_verifySnap, (const void *)mips, sizeof(MIPSState));
}

static int VerifyRegIndex(char type, int reg) {
	switch (type) {
	case 'G': return reg;
	case 'F': case 'V': case '2': return 32 + reg;
	default: return -1;
	}
}

static void VerifyCheck(u32 hi, u32 lo, MIPSState *mips) {
	u64 value = ((u64)hi << 32) | lo;
	IRInst inst[2]{};
	memcpy(&inst[0], &value, sizeof(value));
	inst[1].op = IROp::ExitToPC;
	MIPSState *scratch = (MIPSState *)g_verifyScratch;
	memcpy(g_verifyScratch, g_verifySnap, sizeof(MIPSState));
	IRInterpret(scratch, &inst[0]);
	u32 *want = (u32 *)&scratch->r[0];
	u32 *got = (u32 *)&mips->r[0];
	int first = -1, count = 0;
	for (int i = 0; i < 256; i++) {
		if (i == 241)  // pc
			continue;
		if (want[i] != got[i]) {
			if (first < 0)
				first = i;
			count++;
		}
	}
	if (count == 0)
		return;
	u32 &fails = g_verifyFails[(u8)inst[0].op];
	if (fails++ < 6) {
		char dis[128];
		DisassembleIR(dis, sizeof(dis), inst[0]);
		const u32 *before = (const u32 *)&((const MIPSState *)g_verifySnap)->r[0];
		const IRMeta *meta = GetIRMeta(inst[0].op);
		char ins[160] = "";
		int pos = 0;
		const u8 srcs[3] = { inst[0].src1, inst[0].src2, inst[0].src3 };
		for (int k = 0; k < 3; k++) {
			int idx = VerifyRegIndex(meta->types[k + 1], srcs[k]);
			if (idx >= 0 && idx < 256) {
				int lanes = meta->types[k + 1] == 'V' ? 4 : 1;
				for (int l = 0; l < lanes && idx + l < 256 && pos < 140; l++)
					pos += snprintf(ins + pos, sizeof(ins) - pos, " %08x", before[idx + l]);
				pos += snprintf(ins + pos, sizeof(ins) - pos, " |");
			}
		}
		ERROR_LOG(Log::JIT, "JIT verify: %s: %d words differ, first r[%d] native %08x interp %08x (next: %08x/%08x) inputs:%s",
			dis, count, first, got[first], want[first], first + 1 < 256 ? got[first + 1] : 0, first + 1 < 256 ? want[first + 1] : 0, ins);
	}
	// Carry on as the interpreter would.
	memcpy(got, want, 256 * 4);
	mips->pc = ((const MIPSState *)g_verifySnap)->pc;
}

static bool VerifyWanted(const IRInst &inst) {
	const IRMeta *meta = GetIRMeta(inst.op);
	if (!meta || (meta->flags & (IRFLAG_EXIT | IRFLAG_BARRIER)) != 0)
		return false;
	switch (inst.op) {
	case IROp::Downcount: case IROp::SetPC: case IROp::SetPCConst: case IROp::Interpret:
	case IROp::Store8: case IROp::Store16: case IROp::Store32: case IROp::StoreFloat: case IROp::StoreVec4:
	case IROp::Store32Left: case IROp::Store32Right: case IROp::Store32Conditional:
		return false;
	default:
		return true;
	}
}
#endif

void PpcJitBackend::CompileInst(const IRInst &inst) {
#ifdef PPC_JIT_VERIFY
	const bool verify = VerifyWanted(inst);
	if (verify) {
		MR(R3, CTXREG);
		QuickCallFunction((const void *)&VerifySnapshot);
	}
	lastGeneric_ = false;
	CompileIRInst(inst);
	if (verify && !lastGeneric_) {
		uint64_t value;
		memcpy(&value, &inst, sizeof(value));
		MOVI2R(R3, (u32)(value >> 32));
		MOVI2R(R4, (u32)value);
		MR(R5, CTXREG);
		QuickCallFunction((const void *)&VerifyCheck);
	}
#else
	CompileIRInst(inst);
#endif
}

static void NoBlockExits() {
	_assert_msg_(false, "Never exited block, invalid IR?");
}

bool PpcJitBackend::CompileBlock(int block_num, u32 startPC, const IRInst *instructions, int count) {
	if (GetSpaceLeft() < 0x1000)
		return false;

	size_t sizeEstimate = 64;
	for (int i = 0; i < count; ++i)
		sizeEstimate += 64;
#ifdef PPC_JIT_VERIFY
	sizeEstimate += count * 64;
#endif
	BeginWrite(std::min(GetSpaceLeft(), sizeEstimate));

	bool wroteCheckedOffset = false;
	if (jo.enableBlocklink && !jo.useBackJump) {
		SetBlockCheckedOffset(block_num, (int)GetOffset(GetCodePointer()));
		wroteCheckedOffset = true;

		CMPWI(DOWNCOUNTREG, 0);
		FixupBranch normalEntry = BC(CondGE());
		MOVI2R(SCRATCH1, startPC);
		QuickJ(outerLoopPCInR3_);
		SetJumpTarget(normalEntry);
	}

	const u8 *blockStart = GetCodePointer();
	SetBlockEntry(block_num, startPC, (int)GetOffset(blockStart));
	compilingBlockNum_ = block_num;
	compilingStartPC_ = startPC;

	std::vector<const u8 *> &addresses = irAddresses_;
	addresses.clear();
	static std::unordered_set<u32> dumpedHotBlocks;
	static constexpr u32 kHotPCs[] = { 0x089a0dc8, 0x088457c0, 0x08845d58, 0x0880dd1c };
	if (dumpedHotBlocks.size() < 16) {
		bool match = false;
		for (u32 hot : kHotPCs) {
			if (startPC <= hot && hot < startPC + 0x200) {
				match = true;
				break;
			}
		}
		if (!match) {
			for (int i = 0; i < count; ++i) {
				const u32 c = instructions[i].constant;
				if (c == 0x089a0dc8 || c == 0x088457c0 || c == 0x08845d58 || c == 0x0880dd1c) {
					match = true;
					break;
				}
			}
		}
		if (match && dumpedHotBlocks.insert(startPC).second) {
			NOTICE_LOG(Log::JIT, "HotBlock %08x (%d IR insts):", startPC, count);
			for (int i = 0; i < count && i < 64; ++i) {
				char dis[128];
				DisassembleIR(dis, sizeof(dis), instructions[i]);
				NOTICE_LOG(Log::JIT, "  [%d] %s", i, dis);
			}
		}
	}
	regs_.Start(startPC, instructions, count);
	for (int i = 0; i < count; ++i) {
		regs_.SetIRIndex(i);
		addresses.push_back(GetCodePtr());
		CompileInst(instructions[i]);

		// Safety check, in case we get a bunch of really large jit ops without a lot of branching.
		if (GetSpaceLeft() < 0x1000) {
			compilingBlockNum_ = -1;
			EndWrite();
			return false;
		}
	}

	if (DebugStatsEnabled()) {
		QuickCallFunction((const void *)&NoBlockExits);
		QuickJ(hooks_.crashHandler);
	}

	int len = (int)GetOffset(GetCodePointer()) - GetBlockEntry(block_num);
	if (len < MIN_BLOCK_NORMAL_LEN) {
		// We need room to invalidate blocks with.
		ReserveCodeSpace(MIN_BLOCK_NORMAL_LEN - len);
	}

	if (!wroteCheckedOffset) {
		// Always record this, even if block link disabled - it's used for size calc.
		SetBlockCheckedOffset(block_num, (int)GetOffset(GetCodePointer()));
	}

	RecordIRAddresses(block_num, addresses);

	if (logBlocks_ > 0) {
		--logBlocks_;
		INFO_LOG(Log::JIT, "=============== PPC (%08x, %d bytes) ===============", startPC, len);
	}

	EndWrite();
	FlushIcache();
	compilingBlockNum_ = -1;
	return true;
}

void PpcJitBackend::WriteConstExit(uint32_t pc) {
	int block_num = FindBlockByStart(pc);
	const IRNativeBlock *nativeBlock = block_num >= 0 ? GetNativeBlock(block_num) : nullptr;

	int exitStart = (int)GetOffset(GetCodePointer());
	if (block_num >= 0 && jo.enableBlocklink && nativeBlock && nativeBlock->checkedOffset != 0) {
		int targetOffset = (pc > compilingStartPC_ && nativeBlock->entryOffset != 0) ? nativeBlock->entryOffset : nativeBlock->checkedOffset;
		B(GetBasePtr() + targetOffset);
	} else {
		MOVI2R(SCRATCH1, pc);
		QuickJ(dispatcherPCInR3_);
	}

	if (jo.enableBlocklink) {
		int len = (int)GetOffset(GetCodePointer()) - exitStart;
		if (len < MIN_BLOCK_EXIT_LEN) {
			ReserveCodeSpace(MIN_BLOCK_EXIT_LEN - len);
			len = MIN_BLOCK_EXIT_LEN;
		}
		if (pc > compilingStartPC_)
			forwardExitOffsets_.insert(exitStart);
		AddLinkableExit(compilingBlockNum_, pc, exitStart, len);
	}
}

void PpcJitBackend::OverwriteExit(int srcOffset, int len, int block_num) {
	_dbg_assert_(len >= MIN_BLOCK_EXIT_LEN);

	const IRNativeBlock *nativeBlock = GetNativeBlock(block_num);
	if (nativeBlock) {
		u8 *writable = GetWritablePtrFromCodePtr(GetBasePtr()) + srcOffset;
		PpcEmitter emitter(GetBasePtr() + srcOffset, writable);
		bool isForward = forwardExitOffsets_.find(srcOffset) != forwardExitOffsets_.end();
		int targetOffset = (isForward && nativeBlock->entryOffset != 0) ? nativeBlock->entryOffset : nativeBlock->checkedOffset;
		emitter.B(GetBasePtr() + targetOffset);
		int bytesWritten = (int)(emitter.GetWritableCodePtr() - writable);
		if (bytesWritten < len)
			emitter.ReserveCodeSpace(len - bytesWritten);
		emitter.FlushIcache();
	}
}

void PpcJitBackend::ClearAllBlocks() {
	const size_t end = ClearCodeSpace(jitStartOffset_);
	FlushIcacheSection(region + jitStartOffset_, region + end);
	EraseAllLinks(-1);
	forwardExitOffsets_.clear();
}

void PpcJitBackend::InvalidateBlock(int block_num) {
	const IRNativeBlock *nativeBlock = GetNativeBlock(block_num);
	int offset = nativeBlock->entryOffset;
	u8 *writable = GetWritablePtrFromCodePtr(GetBasePtr()) + offset;

	// Overwrite the block with a jump to compile it again.
	u32 pc = nativeBlock->startPC;
	if (pc != 0) {
		PpcEmitter emitter(GetBasePtr() + offset, writable);
		emitter.MOVI2R(SCRATCH1, pc);
		emitter.B(dispatcherPCInR3_);
		int bytesWritten = (int)(emitter.GetWritableCodePtr() - writable);
		if (bytesWritten < MIN_BLOCK_NORMAL_LEN)
			emitter.ReserveCodeSpace(MIN_BLOCK_NORMAL_LEN - bytesWritten);
		emitter.FlushIcache();
	}

	if (nativeBlock) {
		for (int i = 0; i < nativeBlock->numExits; ++i)
			forwardExitOffsets_.erase(nativeBlock->exits[i].offset);
	}
	EraseAllLinks(block_num);
}

bool PpcJitBackend::DescribeCodePtr(const u8 *ptr, std::string &name) const {
	if (ptr == dispatcherPCInR3_) {
		name = "dispatcherPCInR3";
	} else if (ptr == outerLoopPCInR3_) {
		name = "outerLoopPCInR3";
	} else if (ptr == dispatcherNoCheck_) {
		name = "dispatcherNoCheck";
	} else if (ptr >= GetBasePtr() && ptr < GetBasePtr() + jitStartOffset_) {
		name = DescribeFixedCode(ptr);
	} else {
		return IRNativeBackend::DescribeCodePtr(ptr, name);
	}
	return true;
}

// The slow way: run the one instruction in the IR interpreter.
void PpcJitBackend::CompIR_Generic(IRInst inst) {
	lastGeneric_ = true;
	regs_.FlushAll();
	uint64_t value;
	memcpy(&value, &inst, sizeof(inst));

	SaveDowncount();
	regs_.EmitSaveStaticRegisters();
	// A u64 argument goes in r3:r4, high word first.
	MOVI2R(R3, (u32)(value >> 32));
	MOVI2R(R4, (u32)value);
	MOVI2R(R5, (u32)(uintptr_t)mips_);
	QuickCallFunction((const void *)&DoIRInst);
	regs_.EmitLoadStaticRegisters();
	LoadDowncount();

	// We only need to check the return value if it's a potential exit.
	if ((GetIRMeta(inst.op)->flags & IRFLAG_EXIT) != 0) {
		CMPWI(R3, 0);
		BC(CondNE(), dispatcherPCInR3_);
	}
}

void PpcJitBackend::CompIR_Basic(IRInst inst) {
	switch (inst.op) {
	case IROp::SetConst:
		regs_.SetGPRImm(inst.dest, inst.constant);
		break;

	case IROp::SetConstF:
		regs_.DiscardFPR(inst.dest);
		MOVI2R(SCRATCH1, inst.constant);
		StoreFPRBits(SCRATCH1, inst.dest);
		break;

	case IROp::Downcount:
		ADDI32(DOWNCOUNTREG, DOWNCOUNTREG, -(s32)inst.constant);
		break;

	case IROp::SetPC:
	{
		if (regs_.IsGPRImm(inst.src1)) {
			MOVI2R(SCRATCH1, regs_.GetGPRImm(inst.src1));
			STW(SCRATCH1, CTXREG, (s16)offsetof(MIPSState, pc));
		} else {
			PpcReg s1 = regs_.MapGPR(inst.src1);
			STW(s1, CTXREG, (s16)offsetof(MIPSState, pc));
		}
		break;
	}

	case IROp::SetPCConst:
		MOVI2R(SCRATCH1, inst.constant);
		STW(SCRATCH1, CTXREG, (s16)offsetof(MIPSState, pc));
		break;

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Arith(IRInst inst) {
	switch (inst.op) {
	case IROp::Add:
	case IROp::Sub:
	{
		if (regs_.IsGPRImm(inst.src1) && regs_.IsGPRImm(inst.src2)) {
			u32 a = regs_.GetGPRImm(inst.src1);
			u32 b = regs_.GetGPRImm(inst.src2);
			regs_.SetGPRImm(inst.dest, inst.op == IROp::Add ? a + b : a - b);
			break;
		}
		if (inst.op == IROp::Add && regs_.IsGPRImm(inst.src2)) {
			s32 c = (s32)regs_.GetGPRImm(inst.src2);
			PpcReg s1 = regs_.MapGPR(inst.src1);
			regs_.SpillLockGPR(inst.src1);
			PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
			ADDI32(d, s1, c);
			break;
		}
		if (inst.op == IROp::Add && regs_.IsGPRImm(inst.src1)) {
			s32 c = (s32)regs_.GetGPRImm(inst.src1);
			PpcReg s2 = regs_.MapGPR(inst.src2);
			regs_.SpillLockGPR(inst.src2);
			PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
			ADDI32(d, s2, c);
			break;
		}
		if (inst.op == IROp::Sub && regs_.IsGPRImm(inst.src2)) {
			s32 c = -(s32)regs_.GetGPRImm(inst.src2);
			PpcReg s1 = regs_.MapGPR(inst.src1);
			regs_.SpillLockGPR(inst.src1);
			PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
			ADDI32(d, s1, c);
			break;
		}
		regs_.SpillLockGPR(inst.src1, inst.src2);
		PpcReg s1 = regs_.MapGPR(inst.src1);
		PpcReg s2 = regs_.MapGPR(inst.src2);
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		if (inst.op == IROp::Add)
			ADD(d, s1, s2);
		else
			SUB(d, s1, s2);
		break;
	}

	case IROp::AddConst:
	case IROp::SubConst:
	{
		s32 c = inst.op == IROp::AddConst ? (s32)inst.constant : -(s32)inst.constant;
		if (regs_.IsGPRImm(inst.src1)) {
			regs_.SetGPRImm(inst.dest, regs_.GetGPRImm(inst.src1) + (u32)c);
			break;
		}
		PpcReg s1 = regs_.MapGPR(inst.src1);
		regs_.SpillLockGPR(inst.src1);
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		ADDI32(d, s1, c);
		break;
	}

	case IROp::Neg:
	{
		if (regs_.IsGPRImm(inst.src1)) {
			regs_.SetGPRImm(inst.dest, (u32)-(s32)regs_.GetGPRImm(inst.src1));
			break;
		}
		PpcReg s1 = regs_.MapGPR(inst.src1);
		regs_.SpillLockGPR(inst.src1);
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		NEG(d, s1);
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Logic(IRInst inst) {
	switch (inst.op) {
	case IROp::And:
	case IROp::Or:
	case IROp::Xor:
	{
		if (regs_.IsGPRImm(inst.src1) && regs_.IsGPRImm(inst.src2)) {
			u32 a = regs_.GetGPRImm(inst.src1);
			u32 b = regs_.GetGPRImm(inst.src2);
			u32 r = inst.op == IROp::And ? (a & b) : (inst.op == IROp::Or ? (a | b) : (a ^ b));
			regs_.SetGPRImm(inst.dest, r);
			break;
		}
		regs_.SpillLockGPR(inst.src1, inst.src2);
		PpcReg s1 = regs_.MapGPR(inst.src1);
		PpcReg s2 = regs_.MapGPR(inst.src2);
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		if (inst.op == IROp::And)
			AND(d, s1, s2);
		else if (inst.op == IROp::Or)
			OR(d, s1, s2);
		else
			XOR(d, s1, s2);
		break;
	}

	case IROp::AndConst:
	{
		if (regs_.IsGPRImm(inst.src1)) {
			regs_.SetGPRImm(inst.dest, regs_.GetGPRImm(inst.src1) & inst.constant);
			break;
		}
		PpcReg s1 = regs_.MapGPR(inst.src1);
		regs_.SpillLockGPR(inst.src1);
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		if ((inst.constant & 0xFFFF0000) == 0) {
			ANDI_(d, s1, (u16)inst.constant);
		} else if ((inst.constant & 0x0000FFFF) == 0) {
			ANDIS_(d, s1, (u16)(inst.constant >> 16));
		} else {
			MOVI2R(SCRATCH2, inst.constant);
			AND(d, s1, SCRATCH2);
		}
		break;
	}

	case IROp::OrConst:
	case IROp::XorConst:
	{
		if (regs_.IsGPRImm(inst.src1)) {
			u32 a = regs_.GetGPRImm(inst.src1);
			regs_.SetGPRImm(inst.dest, inst.op == IROp::OrConst ? (a | inst.constant) : (a ^ inst.constant));
			break;
		}
		PpcReg s1 = regs_.MapGPR(inst.src1);
		regs_.SpillLockGPR(inst.src1);
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		const u16 lo = (u16)inst.constant;
		const u16 hi = (u16)(inst.constant >> 16);
		if (inst.op == IROp::OrConst) {
			if (lo && hi) {
				ORI(d, s1, lo);
				ORIS(d, d, hi);
			} else if (lo) {
				ORI(d, s1, lo);
			} else if (hi) {
				ORIS(d, s1, hi);
			} else if (d != s1) {
				MR(d, s1);
			}
		} else {
			if (lo && hi) {
				XORI(d, s1, lo);
				XORIS(d, d, hi);
			} else if (lo) {
				XORI(d, s1, lo);
			} else if (hi) {
				XORIS(d, s1, hi);
			} else if (d != s1) {
				MR(d, s1);
			}
		}
		break;
	}

	case IROp::Not:
	{
		if (regs_.IsGPRImm(inst.src1)) {
			regs_.SetGPRImm(inst.dest, ~regs_.GetGPRImm(inst.src1));
			break;
		}
		PpcReg s1 = regs_.MapGPR(inst.src1);
		regs_.SpillLockGPR(inst.src1);
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		NOT(d, s1);
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Assign(IRInst inst) {
	switch (inst.op) {
	case IROp::Mov:
		if (regs_.IsGPRImm(inst.src1)) {
			regs_.SetGPRImm(inst.dest, regs_.GetGPRImm(inst.src1));
		} else {
			PpcReg s1 = regs_.MapGPR(inst.src1);
			regs_.SpillLockGPR(inst.src1);
			PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
			if (d != s1)
				MR(d, s1);
		}
		break;

	case IROp::Ext8to32:
		if (regs_.IsGPRImm(inst.src1)) {
			regs_.SetGPRImm(inst.dest, (u32)(s32)(s8)regs_.GetGPRImm(inst.src1));
		} else {
			PpcReg s1 = regs_.MapGPR(inst.src1);
			regs_.SpillLockGPR(inst.src1);
			PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
			EXTSB(d, s1);
		}
		break;

	case IROp::Ext16to32:
		if (regs_.IsGPRImm(inst.src1)) {
			regs_.SetGPRImm(inst.dest, (u32)(s32)(s16)regs_.GetGPRImm(inst.src1));
		} else {
			PpcReg s1 = regs_.MapGPR(inst.src1);
			regs_.SpillLockGPR(inst.src1);
			PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
			EXTSH(d, s1);
		}
		break;

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Bits(IRInst inst) {
	switch (inst.op) {
	case IROp::Clz:
	{
		if (regs_.IsGPRImm(inst.src1)) {
			u32 v = regs_.GetGPRImm(inst.src1);
			regs_.SetGPRImm(inst.dest, v == 0 ? 32 : (u32)__builtin_clz(v));
			break;
		}
		PpcReg s1 = regs_.MapGPR(inst.src1);
		regs_.SpillLockGPR(inst.src1);
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		CNTLZW(d, s1);
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Shift(IRInst inst) {
	switch (inst.op) {
	case IROp::Shl:
	case IROp::Shr:
	case IROp::Sar:
	case IROp::Ror:
	{
		if (regs_.IsGPRImm(inst.src1) && regs_.IsGPRImm(inst.src2)) {
			u32 a = regs_.GetGPRImm(inst.src1);
			int n = regs_.GetGPRImm(inst.src2) & 31;
			u32 res = 0;
			if (inst.op == IROp::Shl) res = a << n;
			else if (inst.op == IROp::Shr) res = a >> n;
			else if (inst.op == IROp::Sar) res = (u32)((s32)a >> n);
			else res = n == 0 ? a : ((a >> n) | (a << (32 - n)));
			regs_.SetGPRImm(inst.dest, res);
			break;
		}
		regs_.SpillLockGPR(inst.src1, inst.src2);
		PpcReg s1 = regs_.MapGPR(inst.src1);
		PpcReg s2 = regs_.MapGPR(inst.src2);
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		// MIPS only uses the low 5 bits; slw and friends use 6.
		ANDI_(SCRATCH2, s2, 31);
		if (inst.op == IROp::Shl) {
			SLW(d, s1, SCRATCH2);
		} else if (inst.op == IROp::Shr) {
			SRW(d, s1, SCRATCH2);
		} else if (inst.op == IROp::Sar) {
			SRAW(d, s1, SCRATCH2);
		} else {
			SUBFIC(SCRATCH2, SCRATCH2, 32);
			RLWNM(d, s1, SCRATCH2, 0, 31);
		}
		break;
	}

	case IROp::ShlImm:
	case IROp::ShrImm:
	case IROp::SarImm:
	case IROp::RorImm:
	{
		const int n = inst.src2 & 31;
		if (regs_.IsGPRImm(inst.src1)) {
			u32 a = regs_.GetGPRImm(inst.src1);
			u32 res = 0;
			if (inst.op == IROp::ShlImm) res = a << n;
			else if (inst.op == IROp::ShrImm) res = a >> n;
			else if (inst.op == IROp::SarImm) res = (u32)((s32)a >> n);
			else res = n == 0 ? a : ((a >> n) | (a << (32 - n)));
			regs_.SetGPRImm(inst.dest, res);
			break;
		}
		PpcReg s1 = regs_.MapGPR(inst.src1);
		regs_.SpillLockGPR(inst.src1);
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		if (n != 0) {
			if (inst.op == IROp::ShlImm)
				SLWI(d, s1, n);
			else if (inst.op == IROp::ShrImm)
				SRWI(d, s1, n);
			else if (inst.op == IROp::SarImm)
				SRAWI(d, s1, n);
			else
				ROTRWI(d, s1, n);
		} else if (d != s1) {
			MR(d, s1);
		}
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Compare(IRInst inst) {
	switch (inst.op) {
	case IROp::Slt:
	case IROp::SltU:
	{
		if (regs_.IsGPRImm(inst.src1) && regs_.IsGPRImm(inst.src2)) {
			u32 a = regs_.GetGPRImm(inst.src1);
			u32 b = regs_.GetGPRImm(inst.src2);
			regs_.SetGPRImm(inst.dest, inst.op == IROp::Slt ? ((s32)a < (s32)b ? 1 : 0) : (a < b ? 1 : 0));
			return;
		}
		regs_.SpillLockGPR(inst.src1, inst.src2);
		PpcReg s1 = regs_.MapGPR(inst.src1);
		PpcReg s2 = regs_.MapGPR(inst.src2);
		if (inst.op == IROp::Slt)
			CMPW(s1, s2);
		else
			CMPLW(s1, s2);
		break;
	}

	case IROp::SltConst:
		if (regs_.IsGPRImm(inst.src1)) {
			regs_.SetGPRImm(inst.dest, (s32)regs_.GetGPRImm(inst.src1) < (s32)inst.constant ? 1 : 0);
			return;
		}
		{
			PpcReg s1 = regs_.MapGPR(inst.src1);
			if ((s32)inst.constant >= -32768 && (s32)inst.constant <= 32767) {
				CMPWI(s1, (s16)(s32)inst.constant);
			} else {
				MOVI2R(SCRATCH2, inst.constant);
				CMPW(s1, SCRATCH2);
			}
		}
		break;

	case IROp::SltUConst:
		if (regs_.IsGPRImm(inst.src1)) {
			regs_.SetGPRImm(inst.dest, regs_.GetGPRImm(inst.src1) < inst.constant ? 1 : 0);
			return;
		}
		{
			PpcReg s1 = regs_.MapGPR(inst.src1);
			if (inst.constant <= 0xFFFF) {
				CMPLWI(s1, (u16)inst.constant);
			} else {
				MOVI2R(SCRATCH2, inst.constant);
				CMPLW(s1, SCRATCH2);
			}
		}
		break;

	default:
		CompIR_Generic(inst);
		return;
	}

	// cr0.lt is bit 0 of the cr: rotate it down to bit 31.
	MFCR(SCRATCH1);
	PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
	RLWINM(d, SCRATCH1, 1, 31, 31);
}

void PpcJitBackend::CompIR_CondAssign(IRInst inst) {
	switch (inst.op) {
	case IROp::MovZ:
	case IROp::MovNZ:
	{
		if (regs_.IsGPRImm(inst.src1)) {
			u32 cond = regs_.GetGPRImm(inst.src1);
			bool take = inst.op == IROp::MovZ ? (cond == 0) : (cond != 0);
			if (take) {
				if (regs_.IsGPRImm(inst.src2)) {
					regs_.SetGPRImm(inst.dest, regs_.GetGPRImm(inst.src2));
				} else {
					PpcReg s2 = regs_.MapGPR(inst.src2);
					regs_.SpillLockGPR(inst.src2);
					PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
					if (d != s2)
						MR(d, s2);
				}
			}
			break;
		}
		regs_.SpillLockGPR(inst.src1, inst.src2);
		PpcReg s1 = regs_.MapGPR(inst.src1);
		PpcReg s2 = regs_.MapGPR(inst.src2);
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::DIRTY);
		CMPWI(s1, 0);
		FixupBranch skip = BC(inst.op == IROp::MovZ ? CondNE() : CondEQ());
		if (d != s2)
			MR(d, s2);
		SetJumpTarget(skip);
		break;
	}

	case IROp::Max:
	case IROp::Min:
	{
		regs_.SpillLockGPR(inst.src1, inst.src2);
		PpcReg s1 = regs_.MapGPR(inst.src1);
		PpcReg s2 = regs_.MapGPR(inst.src2);
		PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
		CMPW(s1, s2);
		if (d == s1) {
			FixupBranch keep = BC(inst.op == IROp::Max ? CondGT() : CondLT());
			MR(d, s2);
			SetJumpTarget(keep);
		} else if (d == s2) {
			FixupBranch keep = BC(inst.op == IROp::Max ? CondLT() : CondGT());
			MR(d, s1);
			SetJumpTarget(keep);
		} else {
			MR(d, s1);
			FixupBranch keep = BC(inst.op == IROp::Max ? CondGT() : CondLT());
			MR(d, s2);
			SetJumpTarget(keep);
		}
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_HiLo(IRInst inst) {
	switch (inst.op) {
	case IROp::MtLo:
		if (regs_.IsGPRImm(inst.src1)) {
			regs_.SetGPRImm(IRREG_LO, regs_.GetGPRImm(inst.src1));
		} else {
			PpcReg s1 = regs_.MapGPR(inst.src1);
			regs_.SpillLockGPR(inst.src1);
			PpcReg lo = regs_.MapGPR(IRREG_LO, MIPSMap::NOINIT);
			if (lo != s1)
				MR(lo, s1);
		}
		break;
	case IROp::MtHi:
		if (regs_.IsGPRImm(inst.src1)) {
			regs_.SetGPRImm(IRREG_HI, regs_.GetGPRImm(inst.src1));
		} else {
			PpcReg s1 = regs_.MapGPR(inst.src1);
			regs_.SpillLockGPR(inst.src1);
			PpcReg hi = regs_.MapGPR(IRREG_HI, MIPSMap::NOINIT);
			if (hi != s1)
				MR(hi, s1);
		}
		break;
	case IROp::MfLo:
		if (regs_.IsGPRImm(IRREG_LO)) {
			regs_.SetGPRImm(inst.dest, regs_.GetGPRImm(IRREG_LO));
		} else {
			PpcReg lo = regs_.MapGPR(IRREG_LO);
			regs_.SpillLockGPR(IRREG_LO);
			PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
			if (d != lo)
				MR(d, lo);
		}
		break;
	case IROp::MfHi:
		if (regs_.IsGPRImm(IRREG_HI)) {
			regs_.SetGPRImm(inst.dest, regs_.GetGPRImm(IRREG_HI));
		} else {
			PpcReg hi = regs_.MapGPR(IRREG_HI);
			regs_.SpillLockGPR(IRREG_HI);
			PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
			if (d != hi)
				MR(d, hi);
		}
		break;
	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Div(IRInst inst) {
	switch (inst.op) {
	case IROp::Div:
	case IROp::DivU:
	{
		regs_.SpillLockGPR(inst.src1, inst.src2);
		PpcReg s1 = regs_.MapGPR(inst.src1);
		PpcReg s2 = regs_.MapGPR(inst.src2);
		PpcReg lo = regs_.MapGPR(IRREG_LO, MIPSMap::NOINIT);
		regs_.SpillLockGPR(IRREG_LO);
		PpcReg hi = regs_.MapGPR(IRREG_HI, MIPSMap::NOINIT);
		if (inst.op == IROp::Div) {
			CMPWI(s2, 0);
			FixupBranch notZero = BC(CondNE());
			// s2 == 0: LO = (s1 < 0) ? 1 : -1, HI = s1
			CMPWI(s1, 0);
			LI(lo, -1);
			FixupBranch nonNeg = BC(CondGE());
			LI(lo, 1);
			SetJumpTarget(nonNeg);
			MR(hi, s1);
			FixupBranch doneZero = B();

			SetJumpTarget(notZero);
			// s2 == -1 && s1 == 0x80000000: LO = 0x80000000, HI = 0
			CMPWI(s2, -1);
			FixupBranch normalDiv = BC(CondNE());
			LIS(SCRATCH1, (s16)0x8000);
			CMPW(s1, SCRATCH1);
			FixupBranch normalDiv2 = BC(CondNE());
			MR(lo, SCRATCH1);
			LI(hi, 0);
			FixupBranch doneOverflow = B();

			SetJumpTarget(normalDiv);
			SetJumpTarget(normalDiv2);
			DIVW(lo, s1, s2);
			MULLW(SCRATCH1, lo, s2);
			SUB(hi, s1, SCRATCH1);

			SetJumpTarget(doneZero);
			SetJumpTarget(doneOverflow);
		} else {
			CMPWI(s2, 0);
			FixupBranch notZero = BC(CondNE());
			// s2 == 0: LO = (s1 <= 0xFFFF) ? 0xFFFF : 0xFFFFFFFF, HI = s1
			CMPLWI(s1, 0xFFFF);
			LI(lo, -1);
			FixupBranch gtFFFF = BC(CondGT());
			MOVI2R(lo, 0xFFFF);
			SetJumpTarget(gtFFFF);
			MR(hi, s1);
			FixupBranch doneZero = B();

			SetJumpTarget(notZero);
			DIVWU(lo, s1, s2);
			MULLW(SCRATCH1, lo, s2);
			SUB(hi, s1, SCRATCH1);

			SetJumpTarget(doneZero);
		}
		break;
	}
	default:
		CompIR_Generic(inst);
		break;
	}
}

PpcReg PpcJitBackend::GuestAddress(PpcReg addrReg, s32 offset, PpcReg temp) {
	// Same as the interpreter: (reg + offset) & MEMVIEW32_MASK, as an index off MEMBASEREG.
	if (offset != 0) {
		ADDI32(temp, addrReg, offset);
		CLRLWI(temp, temp, 4);
	} else {
		CLRLWI(temp, addrReg, 4);
	}
	return temp;
}

void PpcJitBackend::CompIR_Load(IRInst inst) {
	switch (inst.op) {
	case IROp::Load8:
	case IROp::Load8Ext:
	case IROp::Load16:
	case IROp::Load16Ext:
	case IROp::Load32:
		break;
	default:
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
	PpcReg d = regs_.MapGPR(inst.dest, MIPSMap::NOINIT);
	// PSP memory is little-endian, so the 16/32-bit accesses are byte-reversed.
	switch (inst.op) {
	case IROp::Load8:
		LBZX(d, MEMBASEREG, addr);
		break;
	case IROp::Load8Ext:
		LBZX(d, MEMBASEREG, addr);
		EXTSB(d, d);
		break;
	case IROp::Load16:
		LHBRX(d, MEMBASEREG, addr);
		break;
	case IROp::Load16Ext:
		LHBRX(d, MEMBASEREG, addr);
		EXTSH(d, d);
		break;
	case IROp::Load32:
		LWBRX(d, MEMBASEREG, addr);
		break;
	default:
		break;
	}
}

void PpcJitBackend::CompIR_Store(IRInst inst) {
	switch (inst.op) {
	case IROp::Store8:
	case IROp::Store16:
	case IROp::Store32:
		break;
	default:
		CompIR_Generic(inst);
		return;
	}

	PpcReg addr = SCRATCH1;
	if (regs_.IsGPRImm(inst.src1)) {
		u32 ea = (regs_.GetGPRImm(inst.src1) + inst.constant) & Memory::MEMVIEW32_MASK;
		MOVI2R(addr, ea);
	} else {
		PpcReg base = regs_.MapGPR(inst.src1);
		regs_.SpillLockGPR(inst.src1);
		addr = GuestAddress(base, (s32)inst.constant, SCRATCH1);
	}
	PpcReg val;
	if (regs_.IsGPRImm(inst.src3)) {
		MOVI2R(SCRATCH2, regs_.GetGPRImm(inst.src3));
		val = SCRATCH2;
	} else {
		val = regs_.MapGPR(inst.src3);
	}
	switch (inst.op) {
	case IROp::Store8:
		STBX(val, MEMBASEREG, addr);
		break;
	case IROp::Store16:
		STHBRX(val, MEMBASEREG, addr);
		break;
	case IROp::Store32:
		STWBRX(val, MEMBASEREG, addr);
		break;
	default:
		break;
	}
}

void PpcJitBackend::CompIR_Exit(IRInst inst) {
	switch (inst.op) {
	case IROp::ExitToConst:
		regs_.FlushAll();
		WriteConstExit(inst.constant);
		break;

	case IROp::ExitToReg:
		if (regs_.IsGPRImm(inst.src1)) {
			u32 pc = regs_.GetGPRImm(inst.src1);
			regs_.FlushAll();
			MOVI2R(SCRATCH1, pc);
		} else {
			PpcReg r = regs_.MapGPR(inst.src1);
			MR(SCRATCH1, r);
			regs_.FlushAll();
		}
		STW(SCRATCH1, CTXREG, (s16)offsetof(MIPSState, pc));
		CMPWI(DOWNCOUNTREG, 0);
		BC(CondLT(), outerLoop_);
		RLWINM(SCRATCH1, SCRATCH1, 0, 4, 29);
		MOVI2R(SCRATCH2, (u32)(uintptr_t)mips_->space->blockShadow);
		LWZX(SCRATCH1, SCRATCH2, SCRATCH1);
		CMPWI(SCRATCH1, 0);
		BC(CondEQ(), hooks_.blockShadowHook);
		ADD(SCRATCH1, JITBASEREG, SCRATCH1);
		MTCTR(SCRATCH1);
		BCTR();
		break;

	case IROp::ExitToPC:
		regs_.FlushAll();
		QuickJ(dispatcherCheckCoreState_);
		break;

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_ExitIf(IRInst inst) {
	FixupBranch skip;
	switch (inst.op) {
	case IROp::ExitToConstIfEq:
	case IROp::ExitToConstIfNeq:
	{
		if (regs_.IsGPRImm(inst.src1) && regs_.GetGPRImm(inst.src1) == 0) {
			PpcReg s2 = regs_.MapGPR(inst.src2);
			CMPWI(s2, 0);
		} else if (regs_.IsGPRImm(inst.src2) && regs_.GetGPRImm(inst.src2) == 0) {
			PpcReg s1 = regs_.MapGPR(inst.src1);
			CMPWI(s1, 0);
		} else {
			regs_.SpillLockGPR(inst.src1, inst.src2);
			PpcReg s1 = regs_.MapGPR(inst.src1);
			PpcReg s2 = regs_.MapGPR(inst.src2);
			CMPW(s1, s2);
		}
		skip = BC(inst.op == IROp::ExitToConstIfEq ? CondNE() : CondEQ());
		break;
	}

	case IROp::ExitToConstIfGtZ:
	{
		PpcReg s1 = regs_.MapGPR(inst.src1);
		CMPWI(s1, 0);
		skip = BC(CondLE());
		break;
	}
	case IROp::ExitToConstIfGeZ:
	{
		PpcReg s1 = regs_.MapGPR(inst.src1);
		CMPWI(s1, 0);
		skip = BC(CondLT());
		break;
	}
	case IROp::ExitToConstIfLtZ:
	{
		PpcReg s1 = regs_.MapGPR(inst.src1);
		CMPWI(s1, 0);
		skip = BC(CondGE());
		break;
	}
	case IROp::ExitToConstIfLeZ:
	{
		PpcReg s1 = regs_.MapGPR(inst.src1);
		CMPWI(s1, 0);
		skip = BC(CondGT());
		break;
	}

	case IROp::ExitToConstIfFpTrue:
	case IROp::ExitToConstIfFpFalse:
	{
		PpcReg fpcond = regs_.MapGPR(IRREG_FPCOND);
		CMPLWI(fpcond, 0);
		skip = BC(inst.op == IROp::ExitToConstIfFpTrue ? CondEQ() : CondNE());
		break;
	}

	default:
		CompIR_Generic(inst);
		return;
	}

	regs_.FlushAllOnSidePath();
	WriteConstExit(inst.constant);
	SetJumpTarget(skip);
}

}  // namespace MIPSComp

#endif  // PPSSPP_ARCH(POWERPC)
