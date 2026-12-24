"""Reusable raw ARM64 machine-code runtime routines (zero libc, zero printf, zero libm).

All OS interaction uses direct XNU kernel traps (`svc #0x80`):
  - SYS_exit (1), SYS_read (3), SYS_write (4), SYS_open (5), SYS_close (6),
    SYS_munmap (73), SYS_mmap (197)
"""

from __future__ import annotations

from silicon.arm64 import FP, LR, SP, Arm64Asm

# macOS arm64 XNU BSD syscall numbers (passed in X16 before `svc #0x80`)
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_LSEEK = 199

# mmap & open flags on macOS arm64
PROT_READ = 1
PROT_WRITE = 2
MAP_PRIVATE = 0x0002
MAP_ANON = 0x1000
O_WRONLY_CREAT_TRUNC = 0x601
FILE_MODE_644 = 0o644
SEEK_END = 2


def emit_exit(asm: Arm64Asm, code: int = 0) -> None:
    asm.movz(0, code)
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)


def emit_write_literal(asm: Arm64Asm, label: str, text: bytes) -> None:
    """Emit raw SYS_write(1, text, len(text)) using rodata literal."""
    asm.add_rodata(label, text, align=4)
    asm.movz(0, 1)
    asm.adr(1, label)
    asm.mov_imm64(2, len(text))
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)


def emit_mmap_anon(asm: Arm64Asm, size_reg: int, dst_reg: int, err_code: int = 6) -> None:
    """Allocate anonymous RW virtual memory directly from XNU via SYS_mmap (no malloc!).

    Clobbers x0-x5, x16. On XNU syscall error (carry flag set), exits with `err_code`
    so errno is never interpreted as a valid pointer. Result pointer placed in dst_reg.
    """
    asm.movz(0, 0)  # addr = NULL
    if size_reg != 1:
        asm.mov(1, size_reg)  # len
    asm.movz(2, PROT_READ | PROT_WRITE)  # prot = PROT_READ | PROT_WRITE
    asm.movz(3, MAP_PRIVATE | MAP_ANON)  # flags = MAP_PRIVATE | MAP_ANON
    asm.movn(4, 0)  # fd = -1
    asm.movz(5, 0)  # offset = 0
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_lbl = f"_mmap_anon_ok_{asm.pc_offset}"
    asm.b_cond("cc", ok_lbl)
    emit_exit(asm, err_code)
    asm.label(ok_lbl)
    if dst_reg != 0:
        asm.mov(dst_reg, 0)


def emit_open_and_mmap_ro(asm: Arm64Asm, path_ptr_reg: int, map_len: int, dst_ptr_reg: int) -> None:
    """Open file O_RDONLY and map `map_len` bytes read-only via raw XNU open + mmap.

    Clobbers x0-x5, x16, x17. On failure exits with code 2.
    """
    if path_ptr_reg != 0:
        asm.mov(0, path_ptr_reg)
    asm.movz(1, 0)  # O_RDONLY
    asm.movz(2, 0)  # mode = 0
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    # macOS carry flag indicates syscall error
    ok_lbl = f"_open_ok_{asm.pc_offset}"
    asm.b_cond("cc", ok_lbl)
    emit_exit(asm, 2)
    asm.label(ok_lbl)
    asm.mov(17, 0)  # save fd in x17

    asm.movz(0, 0)  # addr = NULL
    asm.mov_imm64(1, map_len)  # len
    asm.movz(2, PROT_READ)  # prot = PROT_READ
    asm.movz(3, MAP_PRIVATE)  # flags = MAP_PRIVATE
    asm.mov(4, 17)  # fd
    asm.movz(5, 0)  # offset = 0
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    mmap_ok = f"_mmap_ok_{asm.pc_offset}"
    asm.b_cond("cc", mmap_ok)
    emit_exit(asm, 3)
    asm.label(mmap_ok)
    if dst_ptr_reg != 0:
        asm.mov(dst_ptr_reg, 0)
    # Close fd (mapping stays valid)
    asm.mov(0, 17)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)


def emit_print_u64_subroutine(asm: Arm64Asm, fn_label: str = "_print_u64") -> None:
    """Emit standalone raw ARM64 subroutine printing unsigned X0 in decimal to stdout."""
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.mov(11, 0)
    asm.add_imm(14, SP, 31)
    asm.movz(15, 10)
    loop = f"{fn_label}_loop"
    asm.label(loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, loop)
    asm.add_imm(2, SP, 31)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_newline(asm: Arm64Asm, lbl: str | None = None) -> None:
    name = lbl or f"_nl_{asm.pc_offset}"
    emit_write_literal(asm, name, b"\n")


def emit_open_lseek_mmap_ro_subroutine(asm: Arm64Asm, fn_label: str = "_open_mmap_ro") -> None:
    """Open file O_RDONLY, measure size via SYS_lseek(SEEK_END), validate >= min_size, and mmap RO.

    Input:  x0 = path_ptr, x1 = min_size
    Output: x0 = mmap_ptr, x1 = file_size
    Preserves x19-x28, FP, LR. Exits with code 2 on open/lseek/size/mmap failure.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov(9, 1)  # x9 = min_size

    # fd = open(path, O_RDONLY, 0)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 2)
    asm.label(ok_open)
    asm.mov(10, 0)  # x10 = fd

    # file_size = lseek(fd, 0, SEEK_END)
    asm.mov(0, 10)
    asm.movz(1, 0)
    asm.movz(2, SEEK_END)
    asm.movz(16, SYS_LSEEK)
    asm.svc(0x80)
    ok_lseek = f"{fn_label}_lseek_ok"
    asm.b_cond("cc", ok_lseek)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_lseek)
    asm.mov(11, 0)  # x11 = file_size

    # Verify file_size >= min_size (and > 0)
    ok_size = f"{fn_label}_size_ok"
    asm.cmp(11, 9)
    asm.b_cond("hs", ok_size)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_size)

    # ptr = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0)
    asm.movz(0, 0)
    asm.mov(1, 11)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 10)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_mmap = f"{fn_label}_mmap_ok"
    asm.b_cond("cc", ok_mmap)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_mmap)
    asm.mov(12, 0)  # x12 = mmap_ptr

    # close(fd)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    asm.mov(0, 12)
    asm.mov(1, 11)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_write_file_subroutine(asm: Arm64Asm, fn_label: str = "_write_file") -> None:
    """Create/truncate file and write full buffer in a partial-write-safe loop.

    Input:  x0 = path_ptr, x1 = buf_ptr, x2 = total_len
    Preserves x19-x28, FP, LR. Exits with code 4 on open error, 5 on write error.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov(9, 1)  # x9 = cur_ptr
    asm.mov(10, 2)  # x10 = rem

    # fd = open(path, O_WRONLY|O_CREAT|O_TRUNC, 0o644)
    asm.movz(1, O_WRONLY_CREAT_TRUNC)
    asm.movz(2, FILE_MODE_644)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 4)
    asm.label(ok_open)
    asm.mov(11, 0)  # x11 = fd

    loop_lbl = f"{fn_label}_loop"
    done_lbl = f"{fn_label}_done"
    asm.label(loop_lbl)
    asm.cbz(10, done_lbl)
    asm.mov(0, 11)
    asm.mov(1, 9)
    asm.mov(2, 10)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    ok_w = f"{fn_label}_w_ok"
    asm.b_cond("cc", ok_w)
    emit_exit(asm, 5)
    asm.label(ok_w)
    asm.cbnz(0, f"{fn_label}_w_nonzero")
    emit_exit(asm, 5)
    asm.label(f"{fn_label}_w_nonzero")
    asm.add(9, 9, 0)
    asm.sub(10, 10, 0)
    asm.b(loop_lbl)

    asm.label(done_lbl)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()
