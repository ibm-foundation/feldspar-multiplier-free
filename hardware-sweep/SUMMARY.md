# Twindragon Multi-Hardware AWS Sweep Summary (`us-east-2`)

## 1. Server CPU Sweep (x86_64 AVX-512 & Arm64 Graviton3/4)

### `qwen3-0.6b` (Twindragon `h4-dot` vs `llama.cpp` `Q4_K_M`, `pp128` | `tg` tok/s)

| Instance | Architecture | Twindragon (`pp` \| `tg`) | `llama.cpp` (`pp` \| `tg`) |
|---|---|---:|---:|
| `c7a.4xlarge` | AMD EPYC Genoa (AVX-512, 16 vCPU) | **515.9** \| **156.7** (16T) | 1581.8 \| 131.2 (16T) |
| `c7g.4xlarge` | AWS Graviton3 (Armv8.4 NEON+sdot, 16 vCPU) | **1534.9** \| **258.7** (16T) | 894.3 \| 240.9 (16T) |
| `c7i.4xlarge` | Intel Sapphire Rapids (AVX-512, 16 vCPU) | **723.6** \| **173.3** (16T) | 1681.7 \| 135.8 (16T) |
| `c8a.4xlarge` | AMD EPYC Turin Zen 5 (AVX-512, 16 vCPU) | **2533.5** \| **239.3** (16T) | 2560.2 \| 204.8 (16T) |
| `c8g.4xlarge` | AWS Graviton4 (Armv9 DDR5, 16 vCPU) | **1813.1** \| **318.3** (16T) | 956.8 \| 264.9 (16T) |
| `c8i.4xlarge` | Intel Granite Rapids (AVX-512, 16 vCPU) | **3282.3** \| **183.4** (16T) | 1977.3 \| 147.8 (16T) |

### `olmoe` (Twindragon `moe-h34` vs `llama.cpp` `q4_k_m`, `pp128` | `tg` tok/s)

| Instance | Architecture | Twindragon (`pp` \| `tg`) | `llama.cpp` (`pp` \| `tg`) |
|---|---|---:|---:|
| `c7a.4xlarge` | AMD EPYC Genoa (AVX-512, 16 vCPU) | **337.4** \| **98.6** (16T) | 310.0 \| 81.6 (8T) |
| `c7g.4xlarge` | AWS Graviton3 (Armv8.4 NEON+sdot, 16 vCPU) | **370.0** \| **147.0** (16T) | 380.8 \| 167.1 (16T) |
| `c7i.4xlarge` | Intel Sapphire Rapids (AVX-512, 16 vCPU) | **414.0** \| **95.5** (16T) | 324.0 \| 85.7 (16T) |
| `c8a.4xlarge` | AMD EPYC Turin Zen 5 (AVX-512, 16 vCPU) | **846.8** \| **131.0** (16T) | 817.9 \| 119.7 (16T) |
| `c8g.4xlarge` | AWS Graviton4 (Armv9 DDR5, 16 vCPU) | **599.0** \| **181.3** (16T) | 378.2 \| 189.0 (16T) |
| `c8i.4xlarge` | Intel Granite Rapids (AVX-512, 16 vCPU) | **655.5** \| **103.7** (16T) | 362.6 \| 91.8 (16T) |

### `qwen3-30b-a3b` (Twindragon `moe-h34` vs `llama.cpp` `Q4_K_M`, `pp128` | `tg` tok/s)

| Instance | Architecture | Twindragon (`pp` \| `tg`) | `llama.cpp` (`pp` \| `tg`) |
|---|---|---:|---:|
| `c7a.4xlarge` | AMD EPYC Genoa (AVX-512, 16 vCPU) | **169.8** \| **34.8** (16T) | 186.4 \| 30.1 (16T) |
| `c7g.4xlarge` | AWS Graviton3 (Armv8.4 NEON+sdot, 16 vCPU) | **177.4** \| **53.1** (16T) | 125.9 \| 57.6 (16T) |
| `c7i.4xlarge` | Intel Sapphire Rapids (AVX-512, 16 vCPU) | **200.9** \| **33.5** (16T) | 111.1 \| 27.9 (16T) |
| `c8a.4xlarge` | AMD EPYC Turin Zen 5 (AVX-512, 16 vCPU) | **358.1** \| **45.6** (16T) | 172.8 \| 41.7 (8T) |
| `c8g.4xlarge` | AWS Graviton4 (Armv9 DDR5, 16 vCPU) | **227.2** \| **65.5** (16T) | 131.7 \| 64.6 (16T) |
| `c8i.4xlarge` | Intel Granite Rapids (AVX-512, 16 vCPU) | **314.4** \| **38.0** (16T) | 136.8 \| 32.7 (16T) |

### `qwen3-235b-a22b` (Twindragon `moe-h34` vs `llama.cpp` `Q3_K_M`, `pp128` | `tg` tok/s)

| Instance | Architecture | Twindragon (`pp` \| `tg`) | `llama.cpp` (`pp` \| `tg`) |
|---|---|---:|---:|
| `r8g.4xlarge` | AWS Graviton4 128 GiB (16 vCPU, 235B-A22B) | **31.9** \| **9.0** (16T) | 6.8 \| 7.4 (16T) |

