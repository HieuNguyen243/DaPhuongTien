from dataclasses import dataclass

FEATURE_VERSION = "mfcc_psf_v1"
SAMPLE_RATE = 16000


@dataclass(frozen=True)
class MFCCConfig:
    """Cấu hình MFCC cố định dùng chung cho cả gallery và query."""

    sample_rate: int = SAMPLE_RATE
    win_len: float = 0.025       # 25 ms = 400 mẫu ở 16 kHz
    win_step: float = 0.020      # 20 ms = 320 mẫu ở 16 kHz
    num_cep: int = 14            # Tính c0..c13 rồi bỏ c0 -> giữ 13 hệ số c1..c13
    n_filt: int = 26             # Số bộ lọc tam giác Mel
    n_fft: int = 512             # Kích thước FFT
    low_freq: int = 0            # Tần số thấp nhất (Hz)
    high_freq: int = 8000        # Tần số cao nhất (Hz, Nyquist ở 16 kHz)
    pre_emph: float = 0.0        # Tắt pre-emphasis để bám sát tài liệu
    cep_lifter: int = 0          # Tắt liftering để giữ nguyên đầu ra DCT-II
    append_energy: bool = False  # Không ghi đè c0 bằng log năng lượng khung
    drop_c0: bool = True         # Bỏ c0 để giảm ảnh hưởng biên độ tổng


DEFAULT_CONFIG = MFCCConfig()
