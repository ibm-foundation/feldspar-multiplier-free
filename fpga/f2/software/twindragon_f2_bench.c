// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

/* =============================================================================
 * AWS EC2 F2 Real-Hardware Host Driver & Benchmark for `cl_twindragon`
 *
 * Uses the official AWS FPGA SDK (`fpga_pci_attach`, `fpga_pci_poke`,
 * `fpga_pci_peek`) on AppPF BAR0 (OCL AXI4-Lite CSRs) and Linux XDMA
 * (`/dev/xdma0_h2c_0`, `/dev/xdma0_c2h_0`) on AppPF BAR4 (512-bit AXI4 PCIS)
 * to load Rust-exported `HTwistBlockedMatrix` weights, broadcast activations
 * via BAR4 + 0x1000_0000 (bit 28), run live VU47P H-Twist matvecs, verify
 * bit-exact int64 outputs, and measure hardware cycle + wall-clock throughput.
 * ============================================================================= */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <fpga_mgmt.h>
#include <fpga_pci.h>

#define F2_CH_STRIDE      (1ULL << 19) /* 512 KiB / channel (LINE_ADDR_W=13) */
#define F2_BCAST_APERTURE (1ULL << 28) /* 0x1000_0000 broadcast aperture     */

#define CSR_CFG_ROWS       0x014
#define CSR_CFG_CHUNKS     0x018
#define CSR_CFG_K_BITS     0x01C
#define CSR_ADDR_NIBS_LO   0x020
#define CSR_ADDR_NIBS_HI   0x024
#define CSR_ADDR_TWISTS_LO 0x028
#define CSR_ADDR_TWISTS_HI 0x02C
#define CSR_ADDR_ACT_LO    0x030
#define CSR_ADDR_ACT_HI    0x034
#define CSR_ADDR_OUT_LO    0x038
#define CSR_ADDR_OUT_HI    0x03C
#define CSR_CFG_FLAGS      0x058
#define CSR_ADDR_RHT_LO    0x05C
#define CSR_ADDR_RHT_HI    0x060
#define CSR_DVSEC_HDR1     0x100

#define MC_CSR_DEVICE_ID     0x800
#define MC_CSR_INFO          0x804
#define MC_CSR_GLOBAL_CTRL   0x808
#define MC_CSR_GLOBAL_STATUS 0x80C
#define MC_CSR_BCAST_MASK    0x810
#define MC_CSR_PERF_CYCLES   0x814
#define MC_CSR_PERF_HDM_RD   0x818
#define MC_CSR_PERF_HDM_WR   0x81C
#define MC_CSR_PERF_CXL_RD   0x820
#define MC_CSR_PERF_CXL_WR   0x824

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int xdma_write_padded(int fd, uint64_t addr, const void *buf, size_t nbytes) {
    size_t aligned = (nbytes + 63ULL) & ~63ULL;
    void *tmp = NULL;
    if (posix_memalign(&tmp, 4096, aligned) != 0) return -1;
    memset(tmp, 0, aligned);
    memcpy(tmp, buf, nbytes);
    ssize_t rc = pwrite(fd, tmp, aligned, (off_t)addr);
    free(tmp);
    return (rc == (ssize_t)aligned) ? 0 : -1;
}

static int xdma_read_padded(int fd, uint64_t addr, void *buf, size_t nbytes) {
    size_t aligned = (nbytes + 63ULL) & ~63ULL;
    void *tmp = NULL;
    if (posix_memalign(&tmp, 4096, aligned) != 0) return -1;
    ssize_t rc = pread(fd, tmp, aligned, (off_t)addr);
    if (rc == (ssize_t)aligned) memcpy(buf, tmp, nbytes);
    free(tmp);
    return (rc == (ssize_t)aligned) ? 0 : -1;
}

static int run_vector(pci_bar_handle_t bar0, int fd_h2c, int fd_c2h,
                      const char *path, int iters) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "ERROR: cannot open %s\n", path); return -1; }

    uint32_t hdr[6];
    if (fread(hdr, sizeof(uint32_t), 6, fp) != 6) { fclose(fp); return -1; }
    uint32_t num_ch = hdr[0], rows = hdr[1], chunks = hdr[2];
    uint32_t k_bits = hdr[3], rht_en = hdr[4], rht_sign_len = hdr[5];
    uint32_t cols   = chunks * 4;

    int16_t *x_raw = (int16_t *)malloc(cols * sizeof(int16_t));
    if (fread(x_raw, sizeof(int16_t), cols, fp) != cols) { fclose(fp); return -1; }

    uint8_t *rht_signs = NULL;
    if (rht_sign_len > 0) {
        rht_signs = (uint8_t *)malloc(rht_sign_len);
        if (fread(rht_signs, 1, rht_sign_len, fp) != rht_sign_len) { fclose(fp); return -1; }
    }

    const uint64_t LOCAL_NIBS   = 0x00000;
    const uint64_t LOCAL_TWISTS = 0x40000;
    const uint64_t LOCAL_ACT    = 0x60000;
    const uint64_t LOCAL_RHT    = 0x68000;
    const uint64_t LOCAL_OUT    = 0x70000;

    uint32_t ch_rows[4] = {0};
    int64_t *exp_ch[4]  = {0};

    /* 1. Pre-load resident weights into each channel's VU47P URAM HDM */
    for (uint32_t c = 0; c < num_ch; ++c) {
        uint32_t ch_hdr[3];
        if (fread(ch_hdr, sizeof(uint32_t), 3, fp) != 3) { fclose(fp); return -1; }
        ch_rows[c] = ch_hdr[0];
        uint32_t nib_bytes = ch_hdr[1], tw_words = ch_hdr[2];

        uint8_t  *nibs = (uint8_t *)malloc(nib_bytes);
        uint32_t *tws  = (uint32_t *)malloc(tw_words * sizeof(uint32_t));
        exp_ch[c]      = (int64_t *)malloc(ch_rows[c] * sizeof(int64_t));

        if (fread(nibs, 1, nib_bytes, fp) != nib_bytes ||
            fread(tws, sizeof(uint32_t), tw_words, fp) != tw_words ||
            fread(exp_ch[c], sizeof(int64_t), ch_rows[c], fp) != ch_rows[c]) {
            fclose(fp);
            return -1;
        }

        uint64_t base = (uint64_t)c * F2_CH_STRIDE;
        if (xdma_write_padded(fd_h2c, base + LOCAL_NIBS, nibs, nib_bytes) != 0 ||
            xdma_write_padded(fd_h2c, base + LOCAL_TWISTS, tws, tw_words * 4ULL) != 0) {
            fprintf(stderr, "ERROR: XDMA weight load failed on ch %u\n", c);
            return -1;
        }
        free(nibs);
        free(tws);
    }
    fclose(fp);

    if (rht_en && rht_signs) {
        if (xdma_write_padded(fd_h2c, F2_BCAST_APERTURE + LOCAL_RHT, rht_signs, rht_sign_len) != 0) {
            fprintf(stderr, "ERROR: XDMA RHT broadcast failed\n");
            return -1;
        }
    }

    /* 2. Configure per-channel CSRs over AppPF BAR0 */
    for (uint32_t c = 0; c < num_ch; ++c) {
        uint64_t b = (uint64_t)c * 0x200ULL;
        fpga_pci_poke(bar0, b + CSR_CFG_ROWS,       ch_rows[c]);
        fpga_pci_poke(bar0, b + CSR_CFG_CHUNKS,     chunks);
        fpga_pci_poke(bar0, b + CSR_CFG_K_BITS,     k_bits);
        fpga_pci_poke(bar0, b + CSR_ADDR_NIBS_LO,   (uint32_t)LOCAL_NIBS);
        fpga_pci_poke(bar0, b + CSR_ADDR_NIBS_HI,   0);
        fpga_pci_poke(bar0, b + CSR_ADDR_TWISTS_LO, (uint32_t)LOCAL_TWISTS);
        fpga_pci_poke(bar0, b + CSR_ADDR_TWISTS_HI, 0);
        fpga_pci_poke(bar0, b + CSR_ADDR_ACT_LO,    (uint32_t)LOCAL_ACT);
        fpga_pci_poke(bar0, b + CSR_ADDR_ACT_HI,    0);
        fpga_pci_poke(bar0, b + CSR_ADDR_OUT_LO,    (uint32_t)LOCAL_OUT);
        fpga_pci_poke(bar0, b + CSR_ADDR_OUT_HI,    0);
        fpga_pci_poke(bar0, b + CSR_ADDR_RHT_LO,    (uint32_t)LOCAL_RHT);
        fpga_pci_poke(bar0, b + CSR_ADDR_RHT_HI,    0);
        fpga_pci_poke(bar0, b + CSR_CFG_FLAGS,      rht_en ? 1U : 0U);
    }
    fpga_pci_poke(bar0, MC_CSR_BCAST_MASK, (1U << num_ch) - 1U);

    /* 3. Timed benchmark loop (broadcast x -> trigger -> poll -> read y) */
    uint32_t last_cyc = 0, hdm_rd = 0, hdm_wr = 0, cxl_rd = 0, cxl_wr = 0;
    int errors = 0;
    double t0 = now_sec();
    for (int it = 0; it < iters; ++it) {
        fpga_pci_poke(bar0, MC_CSR_GLOBAL_CTRL, 0x06U); /* CLR_DONE + CLR_PERF */
        xdma_write_padded(fd_h2c, F2_BCAST_APERTURE + LOCAL_ACT, x_raw, cols * sizeof(int16_t));
        fpga_pci_poke(bar0, MC_CSR_GLOBAL_CTRL, 0x01U); /* BROADCAST START */

        uint32_t st = 0;
        do {
            fpga_pci_peek(bar0, MC_CSR_GLOBAL_STATUS, &st);
        } while (!((st & (1U << 16)) && !(st & (1U << 17))));

        if (it == iters - 1) {
            fpga_pci_peek(bar0, MC_CSR_PERF_CYCLES, &last_cyc);
            fpga_pci_peek(bar0, MC_CSR_PERF_HDM_RD, &hdm_rd);
            fpga_pci_peek(bar0, MC_CSR_PERF_HDM_WR, &hdm_wr);
        }

        for (uint32_t c = 0; c < num_ch; ++c) {
            uint32_t padded = ((ch_rows[c] + 31U) / 32U) * 32U;
            int64_t *got = (int64_t *)malloc(padded * sizeof(int64_t));
            xdma_read_padded(fd_c2h, (uint64_t)c * F2_CH_STRIDE + LOCAL_OUT, got, padded * sizeof(int64_t));
            if (it == iters - 1) {
                for (uint32_t r = 0; r < ch_rows[c]; ++r) {
                    if (got[r] != exp_ch[c][r]) errors++;
                }
            }
            free(got);
        }
        if (it == iters - 1) {
            fpga_pci_peek(bar0, MC_CSR_PERF_CXL_RD, &cxl_rd);
            fpga_pci_peek(bar0, MC_CSR_PERF_CXL_WR, &cxl_wr);
        }
    }
    double wall_us = (now_sec() - t0) * 1e6 / (double)iters;
    double hw_gws  = ((double)rows * (double)cols * 0.25) / (double)(last_cyc ? last_cyc : 1);
    double amp     = (double)(hdm_rd + hdm_wr) / (double)((cxl_rd + cxl_wr) ? (cxl_rd + cxl_wr) : 1);

    printf("  [VU47P %s] %-26s H%u %ux%u rht=%u | hw_cyc=%-6u hw=%.2f GW/s | wall=%.1f us | amp=%.1fx | errs=%d\n",
           errors == 0 ? "PASS" : "FAIL", path, k_bits, rows, cols, rht_en,
           last_cyc, hw_gws, wall_us, amp, errors);

    for (uint32_t c = 0; c < num_ch; ++c) free(exp_ch[c]);
    free(x_raw);
    free(rht_signs);
    return errors == 0 ? 0 : -1;
}

int main(int argc, char **argv) {
    int slot_id = 0;
    int iters = 100;
    const char *vec_dir = (argc > 1) ? argv[1] : "./vectors";
    if (argc > 2) iters = atoi(argv[2]);

    if (fpga_mgmt_init() != 0 || fpga_pci_init() != 0) {
        fprintf(stderr, "ERROR: fpga_mgmt_init / fpga_pci_init failed\n");
        return 1;
    }

    pci_bar_handle_t bar0 = PCI_BAR_HANDLE_INIT;
    if (fpga_pci_attach(slot_id, FPGA_APP_PF, APP_PF_BAR0, 0, &bar0) != 0) {
        fprintf(stderr, "ERROR: fpga_pci_attach BAR0 failed\n");
        return 1;
    }

    uint32_t mc_id = 0, mc_info = 0, dvsec = 0;
    fpga_pci_peek(bar0, MC_CSR_DEVICE_ID, &mc_id);
    fpga_pci_peek(bar0, MC_CSR_INFO, &mc_info);
    fpga_pci_peek(bar0, CSR_DVSEC_HDR1, &dvsec);
    printf("==========================================================================\n");
    printf(" Twindragon v0.2 on Live AWS EC2 F2 (AMD Virtex UltraScale+ VU47P HBM)\n");
    printf(" MC_ID=0x%08X  INFO=0x%08X (%uch x %uPE)  CXL_DVSEC=0x%08X\n",
           mc_id, mc_info, mc_info >> 16, mc_info & 0xFFFF, dvsec);
    printf("==========================================================================\n");

    int fd_h2c = open("/dev/xdma0_h2c_0", O_WRONLY);
    int fd_c2h = open("/dev/xdma0_c2h_0", O_RDONLY);
    if (fd_h2c < 0 || fd_c2h < 0) {
        perror("ERROR: opening /dev/xdma0_{h2c,c2h}_0 (is xdma driver loaded?)");
        return 1;
    }

    const char *cases[] = {
        "mc_h2_140x64.bin",
        "mc_h3_180x108.bin",
        "mc_h4_rht_256x256.bin",
        "mc_h4_llm_512x512.bin",
        "mc_h4_rht_512x512.bin",
    };
    int rc = 0;
    char full[512];
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        snprintf(full, sizeof(full), "%s/%s", vec_dir, cases[i]);
        if (run_vector(bar0, fd_h2c, fd_c2h, full, iters) != 0) rc = 1;
    }

    close(fd_h2c);
    close(fd_c2h);
    fpga_pci_detach(bar0);
    return rc;
}
