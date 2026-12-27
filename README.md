# cotgeom-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) **hình học quỹ
đạo chain-of-thought: tín hiệu đúng/sai nằm ở thứ tự các bước suy luận, hay
chỉ ở độ dài và tập hợp các bước?** — lấy cảm hứng từ paper *Predicting
Chain-of-Thought Correctness from Trajectory Geometry* (Arjun Balaji,
arXiv:2612.40886, nộp 24/12/2026, https://arxiv.org/abs/2612.40886).

> **Phạm vi trung thực:** lab này chỉ đọc abstract của paper. Nó **không**
> tái lập 2.800 trace, 5 mô hình, FOLIO/GSM8K/PrOntoQA hay các số 0,754
> balanced accuracy, 0,589 chỉ-độ-dài, 0,711 embedding, mất 0,081 khi xáo
> trộn thứ tự, verifier 88,8% so majority 83,5% của tác giả. Lab tự hình
> thức hoá câu hỏi ở quy mô nhỏ nhất giải được exact, nơi tín hiệu thứ tự
> được **cô lập hoàn toàn** khỏi độ dài và phân phối biên.

## Mô hình

- Một trace là đường đi `n` bước đơn vị trên lưới nguyên (bảng chữ cái
  {Đông, Bắc, Tây, Nam} — không gian ngữ nghĩa đã lượng tử hoá, mỗi bước
  một câu). Bước đầu đều trên 4 hướng.
- Lớp **đúng**: lặp lại bước trước với xác suất 1/2, quay ngược 1/8, rẽ
  3/16 mỗi phía (quán tính). Lớp **sai**: lặp 1/8, quay ngược 1/2, rẽ
  3/16 mỗi phía (vòng lặp/đảo chiều).
- Hai lớp có **phân phối biên giống hệt nhau**: cùng độ dài, cùng phân phối
  bước tại mọi vị trí (đều), cùng kỳ vọng điểm cuối (0,0), cùng kỳ vọng
  túi-bước. Khác biệt duy nhất là thứ tự nối tiếp các bước.
- Mọi số đều exact: liệt kê toàn bộ 4^n trace với trọng số `Fraction`,
  balanced accuracy Bayes tối ưu cho từng đặc trưng (hoà thì tung đồng xu),
  không lấy mẫu.

## Phát hiện chính (exact, n = 6 trừ khi ghi khác)

- **Thứ tự là tín hiệu, độ dài thì không:** độ dài, bước đầu, năng lượng
  chuyển bước (bước đơn vị) và số lần rẽ đều cho BA đúng 0,5000. Điểm thứ
  tự `score = #lặp − #quay-ngược` (11 giá trị) đạt BA 0,8717 — bằng hệt
  toàn bộ chuỗi 4.096 trace và bộ đếm chuyển bước: score là thống kê đủ.
- **Túi không thứ tự giữ được một phần, và túi-điểm giữ nhiều hơn
  túi-bước:** túi các điểm đã thăm (đa tập embedding câu) BA 0,8588 với
  2.508 giá trị phân biệt; túi-bước và điểm cuối cùng 0,7565; centroid
  0,7563 dù có 484 giá trị; drift theo trục 0,6597. Đặc trưng hình học rẻ
  (revisits + drift² + collision, 39 giá trị) đạt 0,8232; riêng revisits
  0,8179; cyclomatic của đồ thị discourse 0,5005 — gần như vô ích.
- **Xáo trộn thứ tự giết phần lớn tín hiệu nhưng không giết hết:** áp
  classifier gốc lên trace đã xáo trộn BA 0,8717 → 0,6431; huấn luyện lại
  trên trace xáo trộn chỉ 0,6536, vẫn dưới trần không-thứ-tự 0,7565 (trace
  xáo trộn là hàm nhiễu của túi-bước). Phần còn lại rò qua túi: E[score]
  lớp đúng 1,875 → 0,8809 sau xáo trộn, lớp sai −1,875 → −0,4795, vì quán
  tính làm túi-bước tập trung hơn.
- **Capacity không thay thứ tự:** 4.096 giá trị chuỗi đầy đủ và 11 giá trị
  score cho cùng BA; 2.508 giá trị túi-điểm thua 11 giá trị score. Thêm
  capacity trên tóm tắt không-thứ-tự bị chặn bởi trần túi 0,7565/0,8588.
- **Tín hiệu lớn theo độ dài trace và khoảng quán tính:** score BA theo
  n = 2/4/6/8 là 0,6875/0,8076/0,8717/0,9114, trong khi túi-bước bão hoà
  quanh 0,75 (0,7329 → 0,7565 → 0,7531). Khoảng repeat−reverse 0 → 5/8 đưa
  score BA 0,5000 → 0,9963.
- **Verifier xếp lại thắng majority, và majority chết vì đáp án sai trùng
  nhau:** prevalence 1/2, k = 5 trace: verifier 0,9298 bất kể tỉ lệ đáp án
  sai chung ρ; majority 0,8438 (ρ=0) → 0,7246 (ρ=1/2) → đúng 0,5000
  (ρ=1, mọi trace sai cùng một đáp án). k=3: 0,8355 so 0,5938; k=7:
  0,9632 so 0,7794 ở ρ=1/2.
- **Ngoài phân phối, dấu của khoảng quán tính là tất cả:** classifier huấn
  luyện ở gap +3/8 áp lên gap +1/8 còn 0,6373, gap 0 đúng 0,5000, gap đảo
  dấu −3/8 sụp xuống 0,1283 = 1 − 0,8717 — tệ hơn đoán mò đúng bằng phần
  đã học được. Huấn luyện lại tại chỗ khôi phục 0,8717.
- **Danh tính mô hình thổi phồng BA gộp:** hai mô hình khác phong cách và
  base rate: identity đơn độc BA 0,7500, score gộp 0,9024 nhưng trung bình
  trong-từng-mô-hình chỉ 0,8787; thêm identity vào score chỉ 0,9031. BA gộp
  cao hơn vì pool đúng chủ yếu từ mô hình "mượt", pool sai từ mô hình
  "đảo chiều" — confound, không phải hình học tốt hơn.
- **Độ dài chỉ giúp khi nó thật sự khác nhau theo lớp:** trace đúng ngắn
  hơn (phân phối n lệch): độ dài đơn độc 0,6667, score 0,8733, cả hai
  0,8861. Trong mô hình gốc độ dài bị cô lập nên đúng 0,5000.
- **Hiệu chuẩn và ngưỡng theo prevalence:** Brier tại prevalence 1/2:
  score 0,0879 < túi-điểm 0,1002 < geom rẻ 0,1213 < túi-bước 0,1700 < độ
  dài 0,2500. Quy tắc dấu score giữ accuracy 0,8717 mọi prevalence — tại
  prevalence 0,1 nó thua cả "luôn đoán sai" (0,9000), trong khi ngưỡng
  Bayes đạt 0,9438. Kiêng đoán theo |score|: phủ 63,17% cho BA điều kiện
  0,9693; phủ 14,89% cho 0,9967.
- **Năng lượng chuyển bước cần tín hiệu độ lớn bước:** bước đơn vị thì
  energy đúng 0,5000; khi trace sai nhảy xa hơn (P(bước dài) 1/2 so 1/4)
  energy đơn độc 0,7434 và score+energy 0,9083.

## Chạy

```bash
python3 -m unittest discover -s tests   # 20 test
python3 -m benchmarks.run               # 10 bảng exact
```

Chỉ dùng thư viện chuẩn Python 3.10+.

## English summary

Exact rational-arithmetic lab isolating *order* as the carrier of
chain-of-thought correctness signal. Traces are walks on the integer
lattice; correct traces persist (repeat 1/2, reverse 1/8), incorrect
traces loop (repeat 1/8, reverse 1/2), with identical length and identical
per-position step marginals. The order score (#repeats − #reversals, 11
values) reaches Bayes balanced accuracy 0.8717 at n=6 — equal to the full
4,096-trace sequence — while length, energy and turn count are exactly
0.5000, bag-of-steps/endpoint 0.7565, bag-of-visited-points 0.8588.
Shuffling step order drops the applied classifier to 0.6431 and retraining
on shuffled traces caps at 0.6536, below the order-free ceiling. A geometry
verifier reranks 5 traces to 0.9298 vs majority vote 0.7246 (0.5000 when
all wrong answers agree); reversing the persistence gap out of distribution
flips the classifier to 0.1283. Inspired by arXiv:2612.40886 (abstract
only; the paper's models, datasets and numbers are not reproduced).

## Giấy phép

MIT — xem `LICENSE`.
