// tests/kernels/iq_multi_parity.cpp - the IQ kernels that decode each weight part once for every
// column / entry, against the older kernels that decode it again per column.  Synthetic blocks, no model.
//
//     build/iq_multi_parity            the checks (a ctest; needs the GPU)
//     build/iq_multi_parity --bench    the checks, then old/new timings of both paths
//
// (1) iq_mmvq, every format it takes, ncols 1..8 and 11 (the > 8 split): the new output must be BITWISE equal to
//     the old one (iq_set_old_kernels), and within float rounding of a double reference built from the GPU's own
//     dequantizer (validated against gguf-py by iq_parity) and the dequantized q8_1 activations - a gross-error
//     guard, not the contract.
// (2) native_expert_grouped, every gate/up format with the down formats: groups of 0..11 entries (more than a pass
//     of GRP_NC), unused grid rows (cap_groups > groups), scattered destinations; bitwise, new vs old, the rows it
//     must not write included.  The UD file's down formats (MXFP4, IQ3_S) at its real 5120 x 2304 also run
//     against a double reference of the whole expert: dequantized weights, the kernel's own q8_1-rounded
//     activations, SwiGLU and its q8_1 rounding redone on the host.
// (3) iq_mmvq's IQ3_S columns on the tensor-core kernel (MMVQ_MMA, turned on here where the device has it)
//     against the old kernel, bitwise; with MMVQ_MMA=1 in the environment (1) takes it as well.
//
// NVFP4 blocks come in three scale profiles (narrow; pack-like block values with 2e-5..2e-4 tails; pack-like with scale
// bytes 0x7F, 0xFF, bit 7 set, 0 and subnormals), all of which every path must decode alike.
//
// MXFP4 blocks take E8M0 scale bytes in the packs' range (118..123), and the double reference dequantizes its
// down weights with basalt::dequantize_mxfp4.  Its GPU dequantizer is also checked bitwise against that host port
// at the E8M0 exponent edges.
//
// Random bytes are valid codes for every format here (all grid indices are in range); only the fp16 block scales
// are set, small enough that the grouped path's SwiGLU output keeps a finite fp16 q8_1 scale.
int iq_multi_parity_main(int argc, char** argv);

int main(int argc, char** argv) {
    return iq_multi_parity_main(argc, argv);
}
