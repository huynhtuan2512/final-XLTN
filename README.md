# Nhận dạng tiếng nói tiếng Việt bằng MFCC và GMM-HMM

Đây là bản nâng cấp từ project HMM gốc. Project giữ nguyên ba lớp và dữ liệu WAV có sẵn: `cothe`, `khong`, `nhung`. Mô hình GaussianHMM cũ được thay bằng một baseline GaussianHMM được huấn luyện lại; mô hình đề xuất là GMMHMM. Không bổ sung mẫu âm thanh hoặc nhãn nhân tạo.

## Mục tiêu

- Trích xuất MFCC và delta/delta-delta từ WAV bằng pipeline có thể cấu hình.
- Huấn luyện một mô hình trái-sang-phải cho mỗi từ.
- So sánh GaussianHMM và GMMHMM trên cùng phép chia train/test.
- Sinh classification report, confusion matrix, log-likelihood plot và thời gian chạy.
- Hỗ trợ nhận dạng WAV và ghi âm microphone nếu cài được PyAudio.

## Lý thuyết MFCC

Với tín hiệu rời rạc \(x[n]\), pre-emphasis làm nổi bật thành phần tần số cao:

\[
y[n] = x[n] - \alpha x[n-1].
\]

Tín hiệu được chia thành frame dài \(L\), dịch mỗi lần \(H\) mẫu. Frame \(m\) nhân cửa sổ Hamming:

\[
w[n] = 0.54 - 0.46\cos\left(\frac{2\pi n}{L-1}\right), \quad
x_m[n] = y[mH+n]w[n].
\]

FFT tạo phổ công suất \(P_m[k] = |X_m[k]|^2/N\). Các bộ lọc tam giác cách đều theo thang Mel chuyển phổ thành năng lượng Mel \(E_m[r]\). Sau log và DCT-II:

\[
c_m[q] = \sum_r \log(E_m[r])\cos\left(\frac{\pi q(r+1/2)}{R}\right).
\]

Pipeline mặc định dùng 13 MFCC, frame 25 ms, shift 10 ms và nối 13 MFCC + 13 delta + 13 delta-delta thành vector 39 chiều mỗi frame. Có thể thay `n_mfcc`, frame length, frame shift hoặc tắt delta khi gọi `extract_file_features`. Tần số lấy mẫu chuẩn là 22.050 Hz; âm thanh nhiều kênh được trộn mono và resample bằng polyphase. Mã nguồn trình bày tường minh các bước tại `src/feature_extraction.py`.

## Gaussian và Gaussian Mixture Model

Một Gaussian đa biến có mật độ:

\[
\mathcal{N}(\mathbf{x}\mid\boldsymbol{\mu},\boldsymbol{\Sigma}) =
\frac{\exp[-\frac12(\mathbf{x}-\boldsymbol{\mu})^\top
\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})]}
{(2\pi)^{D/2}|\boldsymbol{\Sigma}|^{1/2}}.
\]

Trong đó \(\boldsymbol{\mu}\) là vector trung bình và \(\boldsymbol{\Sigma}\) là ma trận hiệp phương sai. GMM biểu diễn phân phối bằng tổng có trọng số:

\[
p(\mathbf{x}) = \sum_{k=1}^{K}\pi_k
\mathcal{N}(\mathbf{x}\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k),
\qquad \sum_k\pi_k=1.
\]

\(\pi_k\) là mixture weight, \(\boldsymbol{\mu}_k\) là tâm cụm và \(\boldsymbol{\Sigma}_k\) mô tả độ phân tán/tương quan. Log-likelihood của tập quan sát độc lập là \(\sum_i\log p(\mathbf{x}_i)\).

## EM cho GMM

Trong `src/gmm_model.py`, `GaussianMixtureEM` triển khai EM trực tiếp (độc lập với huấn luyện HMM). E-step tính responsibility:

\[
\gamma_{ik} =
\frac{\pi_k\mathcal{N}(\mathbf{x}_i\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)}
{\sum_j\pi_j\mathcal{N}(\mathbf{x}_i\mid\boldsymbol{\mu}_j,\boldsymbol{\Sigma}_j)}.
\]

Với \(N_k=\sum_i\gamma_{ik}\), M-step cập nhật:

\[
\pi_k=\frac{N_k}{N},\quad
\boldsymbol{\mu}_k=\frac{\sum_i\gamma_{ik}\mathbf{x}_i}{N_k},\quad
\boldsymbol{\Sigma}_k=\frac{\sum_i\gamma_{ik}(\mathbf{x}_i-\boldsymbol{\mu}_k)
(\mathbf{x}_i-\boldsymbol{\mu}_k)^\top}{N_k}.
\]

Covariance được regularize bằng `reg_covar`; component quá ít dữ liệu được khởi tạo lại tại quan sát có likelihood thấp. Dừng khi cải thiện log-likelihood nhỏ hơn tolerance hoặc đạt `max_iter`. Lớp này dùng để minh họa EM GMM. GMMHMM bên dưới không sử dụng lớp đó: thuật toán huấn luyện HMM của `hmmlearn` thực hiện Baum-Welch/EM nội bộ.

## HMM và ba thuật toán

HMM \(\lambda=(\boldsymbol{\pi},A,B)\) gồm xác suất trạng thái đầu \(\boldsymbol{\pi}\), ma trận chuyển trạng thái \(A\), và emission \(B\).

- **Forward** dùng quy hoạch động để tính tổng xác suất của mọi chuỗi trạng thái ẩn, tức \(P(O\mid\lambda)\).
- **Viterbi** tìm một chuỗi trạng thái ẩn có xác suất lớn nhất; đây là tối ưu đường đi, không phải tổng xác suất.
- **Baum-Welch** là EM cho HMM: forward-backward lấy kỳ vọng trạng thái/chuyển trạng thái, rồi cập nhật tham số nhằm tăng likelihood. Đây là quy trình huấn luyện, không phải thuật toán dự đoán giống Viterbi.

## Nguyên lý GMM-HMM

GaussianHMM có một Gaussian emission cho mỗi trạng thái. GMMHMM cho mỗi trạng thái một hỗn hợp:

\[
b_j(\mathbf{O}_t)=\sum_{k=1}^{K}c_{jk}
\mathcal{N}(\mathbf{O}_t\mid\boldsymbol{\mu}_{jk},\boldsymbol{\Sigma}_{jk}).
\]

Ở đây \(j\) là trạng thái, \(k\) là component, \(c_{jk}\) là trọng số (tổng theo \(k\) bằng 1), còn \(\boldsymbol{\mu}_{jk}\), \(\boldsymbol{\Sigma}_{jk}\) là tham số Gaussian. `src/hmm_model.py` tạo cả hai kiểu mô hình; `src/training.py` huấn luyện mô hình riêng theo từng từ bằng `hmmlearn`. Khi phân loại, project tính log-likelihood chuỗi của từng mô hình lớp rồi chọn lớp có điểm cao nhất. `n_states`, `n_mixtures`, `covariance_type` và số vòng lặp có thể điều chỉnh.

## Cấu trúc project

```text
datasets/                  WAV gốc theo thư mục nhãn
models_train/               Các pickle GaussianHMM cũ, được giữ nguyên
models/gaussian_hmm/        GaussianHMM baseline huấn luyện mới
models/gmm_hmm/             GMMHMM huấn luyện mới
results/confusion_matrix/   Ma trận dạng CSV và PNG
results/reports/            Classification report, metrics và bảng so sánh
results/plots/              Đồ thị log-likelihood
src/preprocessing.py        Đọc WAV, kiểm tra, mono và resample
src/feature_extraction.py   MFCC, delta, delta-delta
src/gmm_model.py             GMM EM triển khai tường minh
src/hmm_model.py             Tạo và lưu GaussianHMM/GMMHMM
src/training.py              Chia dữ liệu, huấn luyện và đánh giá
src/evaluation.py            Metrics, confusion matrix, báo cáo
src/prediction.py             Nhận dạng WAV/microphone
main.py                      CLI dạng menu
```

## Cài đặt

Đã xác nhận project chạy trên Python 3.11.9. Tạo virtual environment để không ảnh hưởng Python hệ thống:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Các phiên bản chính được khóa để tương thích Python 3.11: NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.5.2, hmmlearn 0.3.3, SoundFile 0.12.1 và Matplotlib 3.9.2. Không cần librosa, pandas, seaborn hoặc pydub trong pipeline mới. PyAudio là tùy chọn riêng:

```powershell
python -m pip install -r requirements-microphone.txt
```

Nếu cài PyAudio thất bại trên Windows, các chức năng train, đánh giá và dự đoán file vẫn dùng được; cần cài wheel tương thích Python/Windows hoặc dùng thiết bị/môi trường hỗ trợ PyAudio.

## Chạy chương trình

Từ thư mục project:

```powershell
python main.py
```

Menu cung cấp train GaussianHMM, train GMMHMM, dự đoán WAV, microphone, đánh giá mô hình đã lưu và so sánh hai mô hình. Script cũ vẫn có thể gọi trực tiếp:

```powershell
python hmm_train.py --kind gaussian_hmm --states 5
python hmm_train.py --kind gmm_hmm --states 5 --mixtures 2 --covariance-type diag
python hmm_predict.py --kind gmm_hmm --file "datasets\cothe\cothe (1).wav"
python hmm_predict.py --kind gmm_hmm --microphone
```

Mô hình GMMHMM dùng Baum-Welch của `hmmlearn` để cập nhật xác suất đầu, chuyển trạng thái, trọng số hỗn hợp, trung bình và covariance. Không có tuyên bố rằng E/M của GMMHMM được tự viết trong `src/gmm_model.py`; phần EM tự viết đó chỉ là GMM standalone.

## Chia dữ liệu và thực nghiệm

Mỗi loại mô hình dùng split phân tầng theo nhãn, seed 42, 75% train / 25% test. Hai lần chạy dùng cùng danh sách tệp train/test và cùng tiền xử lý MFCC. Validation set không tạo riêng do dataset nhỏ; khi đánh giá mô hình đã lưu, split được tạo lại tất định. Không phát hiện metadata speaker/subject trong dữ liệu nên split hiện tại theo bản ghi, không thể khẳng định khả năng tổng quát hóa sang người nói chưa thấy. Các WAV của người nói trùng nhau (nếu có) có thể xuất hiện ở cả hai tập.

Kết quả thực nghiệm **chỉ được điền sau khi chạy trên máy đang huấn luyện**; README không gán sẵn accuracy. Chạy cả hai mô hình rồi chọn menu so sánh để ghi:

- `results/reports/gaussian_hmm.txt` và `gmm_hmm.txt`: precision/recall/F1 theo lớp.
- `results/reports/*.json`: accuracy, macro-precision/recall/F1 và thời gian dự đoán.
- `results/reports/model_comparison.csv`: bảng so sánh.
- `results/confusion_matrix/*.csv` và `*.png`: confusion matrix.
- `results/plots/*_log_likelihood.png`: likelihood qua các vòng lặp EM/Baum-Welch.

Thời gian huấn luyện được ghi riêng khi chạy train mỗi loại mô hình. So sánh có ý nghĩa khi huấn luyện hai loại trên cùng máy với cùng cấu hình MFCC, split, số trạng thái và covariance; chọn số mixture/state bằng dữ liệu validation hoặc cross-validation nếu cần tuning.

## Hạn chế và hướng phát triển

- Dữ liệu ít và mất cân bằng; thiếu thông tin người nói, nên đánh giá hiện tại không đo tổng quát hóa theo speaker.
- Chỉ có ba từ được gán nhãn trong dữ liệu hiện tại; không tự mở rộng từ vựng.
- Một bộ MFCC toàn cục và left-to-right HMM có thể chưa đủ tốt cho biến thiên phát âm/ngữ cảnh.
- Có thể bổ sung speaker IDs thực, chia group theo người nói, validation/cross-validation, cân bằng dữ liệu có kiểm soát và thử nghiệm nhiều cấu hình.
