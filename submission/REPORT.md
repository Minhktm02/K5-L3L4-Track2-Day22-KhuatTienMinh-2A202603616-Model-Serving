# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Khuất Tiến Minh (MSSV: 2A202603616 · `hv2a202603616`) · Máy: Intel Core i7-4910MQ (4 nhân / 8 luồng, 2.90 GHz), RAM 16 GB, chạy CPU (GPU rời Quadro K2100M 2 GB đời cũ không hỗ trợ CUDA hiện đại) · Engine + phiên bản: `llama.cpp` b13070 (`1.1.1-dev`, commit `b40e0def7`, `llama-server` / `llama-bench` / `llama-perplexity` / `llama-quantize`)
Model: `Qwen3-0.6B` (chọn tier `smoke` nhỏ hơn đề `Qwen3-8B` vì máy chỉ chạy CPU và cần tự tính base logits từ bản `BF16` để đo KLD cửa 1) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama-server` (`llama.cpp b13070` bản CPU x86_64) với **`Qwen3-0.6B-Q8_0`**, **`-np 1`**, bố cục prompt **A** (khối system + 18 tool cố định đặt ở đầu, giờ và câu hỏi đặt ở cuối). Dưới SLO đặt cho máy CPU (TTFT p95 ≤ 18 s, ITL ≤ 250 ms), `-np 1` đạt knee **0.05** req/s với ITL p50 ổn định **128 ms** và goodput **0.047** req/s (goodput tối đa 0.064 req/s tại 0.08 req/s), trong khi `-np 4` tuy có TTFT knee 0.20 req/s nhưng ITL vọt lên 400–438 ms làm goodput dưới SLO rơi gần về 0. Bản `Qwen3-0.6B-Q8_0` **qua** toàn bộ gate (KLD 0.0013, top-1 97.60 %, VN 22/30), còn `Qwen3-0.6B-Q4_K_M` tuy decode nhanh hơn 46 % (37.7 vs 25.8 t/s) nhưng **trượt** cả cửa 1 lẫn cửa 3 nên không chọn để triển khai.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.05 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 18 s · ITL ≤ 250 ms | |

## 1 · KV calculator

Công thức cho kiến trúc attention chuẩn (GQA, không có sliding window, không hybrid hay MLA):

$$\text{bytes/token} = 2 \times \text{layers} \times \text{kv\_heads} \times \text{head\_dim} \times \text{bytes\_per\_element}$$

Kết quả tính từ 5 file `config.json` trong `data/configs/` (KV `f16`, 2 byte/phần tử):

| Config | Layers | KV heads | Head dim | B/token (`f16`) | MiB @ `-c 4096` | MiB @ 32k |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-0.6B.json` | 28 | 8 | 128 | 114.688 | 448.0 | 3584.0 |
| `Qwen3-1.7B.json` | 28 | 8 | 128 | 114.688 | 448.0 | 3584.0 |
| `Qwen3-4B.json` | 36 | 8 | 128 | 147.456 | 576.0 | 4608.0 |
| `Qwen3-8B.json` | 36 | 8 | 128 | 147.456 | 576.0 | 4608.0 |
| `Qwen3-14B.json` | 40 | 8 | 128 | 163.840 | 640.0 | 5120.0 |

Đối chiếu trực tiếp với `llama-server -v` trên `Qwen3-0.6B-Q4_K_M.gguf` ở `-c 4096` (`cells = 4096`):
- `f16`: tính **448.00 MiB** · server báo **448.00 MiB** · lệch **0.00 %**.
- `q8_0` (`-ctk q8_0 -ctv q8_0 -fa on`): tính **238.00 MiB** · server báo **238.00 MiB** · lệch **0.00 %**.
- `q4_0` (`-ctk q4_0 -ctv q4_0 -fa on`): tính **126.00 MiB** · server báo **126.00 MiB** · lệch **0.00 %**.

Độ lệch bằng 0 % vì toàn bộ 28 layer của `Qwen3-0.6B` đều là full GQA attention, không có layer tuyến tính hay sliding window.

## 2 · Thứ tự prompt

Dự đoán trước khi đo: bố cục **B** (đặt đồng hồ lên đầu prompt) sẽ phá vỡ prefix cache khiến TTFT chậm hơn **A** khoảng 8–10 lần, còn `--cache-reuse 256` kỳ vọng sẽ tận dụng lại phần khối system + tool phía sau để kéo TTFT của B về gần A.

Kết quả đo 20 lượt trên `Qwen3-0.6B-Q4_K_M.gguf`, `-np 1`, `-c 8192`, `n_predict = 8`:

| Biến thể | TTFT trung vị (ms) | TTFT trung bình (ms) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|---:|
| `A·reuse 0` | **3353** | 3434 | 42.5 | 2990 |
| `B·reuse 0` | **30837** | 30944 | 3018.5 | 14 |
| `B·reuse 256` | **30570** | 30657 | 3018.5 | 14 |

Kết quả thực tế:
- **B chậm hơn A khoảng 9.2 lần** (30837 ms vs 3353 ms). Nhìn `cache_n` và `prompt_n` giải thích trực tiếp nguyên nhân: ở **A**, 2990 token cố định được lấy từ KV cache và server chỉ prefill lại ~42.5 token mới; ở **B**, chuỗi thời gian thay đổi ở ngay đầu prompt khiến prefix chỉ khớp 14 token và phải tính lại toàn bộ 3018.5 token mỗi lượt.
- **Dự đoán sai ở nửa sau**: `--cache-reuse 256` **không** cứu được B (`TTFT` vẫn 30570 ms, `cache_n` vẫn 14). Lý do là cơ chế `--cache-reuse` trong `llama-server` chỉ bỏ qua token thừa nằm trong cache chứ không bỏ qua token mới bị đổi ở đầu prompt, nên chỉ một timestamp đổi ở đầu đã chặn toàn bộ phần khớp phía sau.
- Kiểm chứng bổ sung bằng `--trim-demo` (cắt bỏ ghi chú ca trước ở đầu thay vì thay đổi token): với `reuse 0`, request sau mất **29801 ms** (`prompt_n = 3000`, `cache_n = 3`); với `reuse 256`, TTFT giảm mạnh xuống **424 ms** (`prompt_n = 1`, `cache_n = 3002`, nhanh hơn ~70 lần). Điều này khẳng định `--cache-reuse` chỉ hữu ích khi cắt lịch sử, còn để tránh mất cache ở mọi lượt thì bắt buộc giữ phần cố định ở đầu prompt (bố cục A).

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng gate (đã ghi trong `submission/gate.json` lúc `2026-12-08T15:58:29`, trước khi chạy đo lúc `16:38:56`):
- `max_mean_kld ≤ 0.05`
- `min_same_top_pct ≥ 90 %`
- `max_vi_drop_pts ≤ 5` điểm % so với bản tham chiếu (`Qwen3-0.6B-BF16.gguf`)
- Lý do: giữ phân phối gần bản gốc 16-bit và không để độ chính xác 30 tác vụ vận hành tiếng Việt tụt quá 5 điểm % so với bản tham chiếu.

Kết quả đo (`llama-bench -p 512 -n 128 -r 3`, KLD 8 chunk × 512 token so với base logits `Qwen3-0.6B-BF16.kld`, và 30 task tiếng Việt LogiX):

| Bản | GiB | `tg128` (t/s) | `pp512` (t/s) | mean KLD | top-1 % | PPL ratio | VN /30 | Điểm VN % | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-0.6B-Q4_K_M` | 0.37 | 37.7 ± 0.5 | 161.1 ± 4.7 | 0.0592 | 85.39 | 1.0456 | 17/30 | 56.7 | **TRƯỢT** |
| `Qwen3-0.6B-Q8_0` | 0.60 | 25.8 ± 0.4 | 87.3 ± 0.8 | 0.0013 | 97.60 | 1.0008 | 22/30 | 73.3 | **QUA** |
| `Qwen3-0.6B-BF16` | 1.12 | 14.1 ± 0.1 | 109.0 ± 1.5 | 0.0000 | 100.00 | 1.0000 | 22/30 | 73.3 | **QUA** |

Nhận xét:
- **Pha tăng tốc**: Quant tăng tốc rất rõ ở pha **decode (`tg128`)** vì decode bị giới hạn bởi băng thông bộ nhớ RAM (14.1 → 25.8 → 37.7 t/s: Q8_0 nhanh hơn BF16 1.83×, Q4_K_M nhanh hơn BF16 2.67×). Ở pha **prefill (`pp512`)**, tốc độ không tăng đơn điệu theo độ nén (`BF16` 109.0 t/s > `Q8_0` 87.3 t/s, trong khi `Q4_K_M` đạt 161.1 t/s nhờ kernel AVX2 CPU tối ưu cho Q4_K).
- **Kết quả gate**: `Qwen3-0.6B-Q4_K_M` trượt đồng thời cả cửa 1 (`mean KLD` 0.0592 > 0.05; `top-1` 85.39 % < 90 %) lẫn cửa 3 (tụt 16.7 điểm %, mất 5/30 câu tiếng Việt). `Qwen3-0.6B-Q8_0` giữ nguyên điểm tiếng Việt 22/30 (tụt 0 điểm %) với KLD chỉ 0.0013 và top-1 97.60 %, qua gate trọn vẹn với dung lượng giảm gần một nửa so với BF16 (0.60 vs 1.12 GiB).

![Quant ladder](../results/quant.svg)

## 4 · Knee

Cấu hình đo: tải **open-loop Poisson** (`seed = 22`, `burstiness = 1.0`, dùng chung một chuỗi thời điểm đến cho mọi mức), model **`Qwen3-0.6B-Q8_0.gguf`**, prefix chung 3k token đã warm-up vào cache mọi slot (`cache_n = 2986`), `n_predict = 32` với `ignore_eos = True`, `-c = 4096 × -np`, 10 request mỗi mức rate trên 5 mức (`0.05, 0.08, 0.11, 0.15, 0.20` req/s). SLO đặt trước lượt sweep phù hợp CPU 4 nhân không GPU: **TTFT p95 ≤ 18 s**, **ITL ≤ 250 ms** (vì 1 request chạy một mình đã có TTFT 3.51–3.85 s, e2e 7.41–7.94 s, ITL ~128 ms; khi thử SLO mặc định 2 s thì ngay mức đầu tiên đã vỡ SLO và dừng sớm).

| `-np` | Rate (req/s) | p95 TTFT (s) | ITL p50 (ms) | Achieved (req/s) | Goodput (req/s) | Ổn định |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.05 | **16.28** | 128 | 0.05 | 0.047 | Có |
| 1 | 0.08 | 18.66 | 129 | 0.07 | 0.064 | Có |
| 1 | 0.11 | 23.50 | 129 | 0.08 | 0.059 | Có |
| 1 | 0.15 | 29.92 | 131 | 0.10 | 0.050 | Không (hàng chờ dài ra) |
| 1 | 0.20 | 35.34 | 129 | 0.11 | 0.045 | Không (hàng chờ dài ra) |
| 2 | 0.05 | 18.05 | 358 | 0.05 | 0.009 | Có |
| 2 | 0.08 | 16.77 | 245 | 0.08 | 0.038 | Có |
| 2 | 0.11 | 17.31 | 248 | 0.10 | 0.049 | Có |
| 2 | 0.15 | 15.50 | 261 | 0.12 | 0.036 | Có |
| 2 | 0.20 | 9.51 | 240 | 0.16 | 0.111 | Có |
| 4 | 0.05 | 10.85 | 400 | 0.05 | 0.005 | Có |
| 4 | 0.08 | 6.09 | 404 | 0.07 | 0.022 | Có |
| 4 | 0.11 | 9.47 | 407 | 0.10 | 0.010 | Có |
| 4 | 0.15 | 9.92 | 409 | 0.13 | 0.000 | Có |
| 4 | 0.20 | **7.50** | 438 | 0.16 | 0.000 | Có |

Tổng hợp knee (đọc theo TTFT p95 ≤ 18 s và ổn định hàng chờ):
- `-np 1`: knee **0.05 req/s** (ITL p50 **128–131 ms**, luôn đạt cả SLO TTFT lẫn ITL tại knee; goodput max 0.064 req/s).
- `-np 2`: không đạt knee (`None`) vì ngay mức `0.05 req/s` bị lố nhẹ 18.05 s do nhiễu mẫu nhỏ và cạnh tranh CPU, dù các mức cao hơn có p95 TTFT 9.51–17.31 s và goodput max 0.111 req/s; ITL p50 tăng lên **240–358 ms** (sát hoặc vượt ngưỡng 250 ms).
- `-np 4`: TTFT knee **0.20 req/s** (p95 TTFT chỉ 6.09–10.85 s nhờ có 4 slot nhận request ngay không phải xếp hàng), nhưng cái giá phải trả rất đắt: **ITL p50 vọt lên 400–438 ms** (chậm gấp > 3 lần so với `-np 1`, vượt xa SLO 250 ms), làm **goodput** (tính các request thỏa đồng thời cả TTFT và ITL) sụp xuống **0.000–0.022 req/s**.

Vì vậy trên CPU 4 nhân băng thông bộ nhớ hẹp này, tăng `-np` chỉ che giấu hàng chờ vào độ trễ giữa các token (ITL) chứ không cải thiện trải nghiệm đạt SLO; **`-np 1`** là lựa chọn hợp lý nhất.

![Knee](../results/sweep.svg)

## Giới hạn

1. **Cỡ model nhỏ hơn đề**: Đo trên `Qwen3-0.6B` thay vì `Qwen3-8B` do máy chỉ chạy CPU (không có GPU rời hỗ trợ CUDA hiện đại) và không có sẵn file `Qwen3-8B-base.kld`; với `Qwen3-8B`, thời gian mỗi request và mức chịu tải sẽ thấp hơn nhiều, và thứ tự các `-np` trên phần cứng có GPU sẽ khác.
2. **SLO nới rộng cho CPU**: SLO 18 s / 250 ms được điều chỉnh phù hợp năng lực CPU Intel i7-4910MQ (1 request đơn lẻ đã mất ~3.5–4.0 s TTFT); không áp dụng trực tiếp cho môi trường production có GPU (nơi SLO mặc định 2 s / 100 ms khả thi).
3. **Kích thước mẫu nhỏ ở Task 4**: Mỗi mức rate chạy `n = 10` request để kịp thời gian chạy trên CPU, khiến p95 (giá trị lớn nhất/nhì trong 10 mẫu) có dao động lớn (như mức 0.05 req/s của `-np 2` vọt lên 18.05 s).
4. **Độ lớn tập kiểm tra và số lần lặp**: `llama-bench` lặp 3 lần; KLD đo trên 8 chunk × 512 token văn bản LogiX synthetic; cửa 3 mới gồm 30 câu tiếng Việt (chênh ±1 câu là 3.3 điểm %); cửa 2 (needle-in-a-haystack ở context dài) chưa đo trong phạm vi buổi lab.
5. **Nhiễu nền hệ thống**: Đo trên laptop Windows chạy cùng các tiến trình nền và có khả năng điều tiết xung CPU khi tải dài, ảnh hưởng nhỏ đến độ lệch chuẩn giữa các lượt chạy.
