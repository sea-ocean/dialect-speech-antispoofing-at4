"""
Multi-Dialect Speech Anti-Spoofing Dataset Loader and CodecFake-Style Corpus Builder.

Supports:
1. Standard public anti-spoofing protocols (`ASVspoof 2019/5`, `CFAD`, `HABLA`, `CodecFake`)
   via `PublicProtocolDataset`.
2. Reproducible Multi-Dialect Neural Codec Spoofing Corpus (`MultiDialect-Codec`, 240 utterances
   across Northern Mandarin `CMN`, Taiwan Mandarin `TWM`, Southwestern Mandarin `SWM`, and
   Cantonese `YUE`), resynthesized via real neural audio codecs (`Facebook EnCodec` and
   `Descript DAC`) and encoded via frozen 24-layer `Wav2Vec 2.0 XLS-R (300M)`.
"""
import json
import os
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.signal as sig
import soundfile as sf
import torch
from torch.utils.data import Dataset

DIALECTS = ["CMN", "TWM", "SWM", "YUE"]

CORPUS_TEXTS = {
    "CMN": [
        "请问您今天下午有空来办理账户核验业务吗。",
        "近期网络诈骗案件频发，请勿向陌生账户转账汇款。",
        "我们已经在系统后台收到您的语音身份认证请求。",
        "今天北京气温明显下降，出门请注意增添衣物保暖。",
        "这份数据分析报告总结了多语种预训练模型的实验结论。",
        "列车即将到达终点站，请携带好随身行李准备下车。",
    ],
    "TWM": [
        "不好意思，想跟您确认一下明天早上的航班资讯。",
        "这间餐厅的招牌料理非常道地，周末常常需要提前预约。",
        "请记得在系统页面上传您的身份证明文件以完成审核。",
        "台北今天下午可能会有短暂阵雨，出门记得携带雨具。",
        "我们团队正在测试跨语种深度学习模型的泛化表现。",
        "如果对账单金额有任何疑问，欢迎随时联系客服专员。",
    ],
    "SWM": [
        "今天成都天气巴适得很，我们下班去春熙路吃火锅嘛。",
        "这个事情一点都不麻烦，你在手机上点两下就搞定了。",
        "麻烦你把刚才那段录音再发一遍，这边信号有点不太稳当。",
        "莫要轻信陌生电话喊你转钱，多半都是骗子些编的套路。",
        "昨天开会讨论的那个方案还算靠谱，大家抓紧时间推进。",
        "嬢嬢你慢点走，前面路口左转就是社区便民服务中心。",
    ],
    "YUE": [
        "早晨，今日香港天气好好，我哋一齐去饮茶倾计啦。",
        "唔该帮我查下呢张单仲有几多钱未交，唔该晒你。",
        "落雨路滑，出街记得带遮，搭地铁返工最稳阵。",
        "千祈唔好随便将验证码话俾陌生人知，提防电话骗案。",
        "呢套深度学习模型喺粤语语音检测上面表现好稳定。",
        "今晚七点钟喺尖沙咀码头等，大家准时到唔好迟到。",
    ],
}

VOICE_CONFIGS = {
    "CMN": [("Tingting", 185), ("Reed (中文（中国大陆）)", 180), ("Sandy (中文（中国大陆）)", 192), ("Eddy (中文（中国大陆）)", 176), ("Grandpa (中文（中国大陆）)", 168)],
    "TWM": [("Meijia", 184), ("Flo (中文（台湾）)", 178), ("Shelley (中文（台湾）)", 190), ("Reed (中文（台湾）)", 175), ("Eddy (中文（台湾）)", 182)],
    "SWM": [("Grandma (中文（中国大陆）)", 196), ("Rocko (中文（中国大陆）)", 172), ("Flo (中文（中国大陆）)", 202), ("Sandy (中文（中国大陆）)", 168), ("Eddy (中文（中国大陆）)", 198)],
    "YUE": [("Sinji", 172), ("Sinji", 184), ("Sinji", 196), ("Sinji", 164), ("Sinji", 204)],
}


def find_hf_snapshot(model_dir_name: str) -> str:
    hub_root = os.path.expanduser("~/.cache/huggingface/hub")
    snap_root = os.path.join(hub_root, model_dir_name, "snapshots")
    if not os.path.isdir(snap_root):
        raise FileNotFoundError(f"Cached snapshot directory not found: {snap_root}")
    snaps = sorted(os.listdir(snap_root))
    # Prefer snapshot containing config.json
    for s in snaps:
        p = os.path.join(snap_root, s)
        if os.path.isfile(os.path.join(p, "config.json")):
            return p
    return os.path.join(snap_root, snaps[-1])


def normalize_Or_pad(wav: np.ndarray, target_len: int = 32000, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    wav = wav.astype(np.float32)
    # Trim leading/trailing near-silence
    idx = np.where(np.abs(wav) > 0.008)[0]
    if len(idx) > 100:
        wav = wav[max(0, idx[0] - 400): min(len(wav), idx[-1] + 400)]
    if len(wav) >= target_len:
        start = 0 if rng is None else int(rng.integers(0, max(1, len(wav) - target_len + 1)))
        wav = wav[start: start + target_len]
    else:
        reps = int(np.ceil(target_len / max(len(wav), 1)))
        wav = np.tile(wav, reps)[:target_len]
    peak = float(np.max(np.abs(wav))) + 1e-7
    wav = 0.85 * (wav / peak)
    return wav.astype(np.float32)


def apply_acoustic_environment(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply mild realistic room impulse / microphone spectral tilt & ambient noise equally to bonafide and spoof."""
    # Mild random pre-emphasis / spectral tilt
    alpha = float(rng.uniform(-0.18, 0.18))
    out = sig.lfilter([1.0, alpha], [1.0], wav).astype(np.float32)
    # Subtle pitch/formant speed perturbation for speaker diversity (0.95x to 1.05x)
    up = int(rng.choice([96, 98, 100, 102, 104]))
    out = sig.resample_poly(out, up, 100).astype(np.float32)
    out = normalize_Or_pad(out, len(wav))
    # Ambient noise (SNR 24-34 dB)
    snr_db = float(rng.uniform(24.0, 34.0))
    sig_pow = float(np.mean(out ** 2)) + 1e-8
    noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_pow), size=len(out)).astype(np.float32)
    out = out + noise
    return (out / (np.max(np.abs(out)) + 1e-7) * 0.85).astype(np.float32)


def compute_log_mel(wav_16k: np.ndarray, n_mels: int = 64) -> np.ndarray:
    """Compute 64-bin log-STFT / filterbank matrix [64, 99] for spectrogram CNN baselines."""
    f, t, Zxx = sig.stft(wav_16k, fs=16000, nperseg=400, noverlap=240, nfft=512)
    mag = np.abs(Zxx) ** 2  # [257, T]
    # Mel-spaced triangular filterbank
    f_min, f_max = 40.0, 7800.0
    m_pts = np.linspace(2595.0 * np.log10(1.0 + f_min / 700.0), 2595.0 * np.log10(1.0 + f_max / 700.0), n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    bins = np.floor((512 + 1) * hz_pts / 16000.0).astype(int)
    fb = np.zeros((n_mels, mag.shape[0]), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, center):
            if center > left and k < mag.shape[0]:
                fb[m - 1, k] = (k - left) / (center - left)
        for k in range(center, right):
            if right > center and k < mag.shape[0]:
                fb[m - 1, k] = (right - k) / (right - center)
    mel = np.dot(fb, mag)
    log_mel = np.log(mel + 1e-6).astype(np.float32)
    # Standardize per utterance
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
    return log_mel[:, :99]


def prepare_multidialect_feature_cache(data_dir: str, per_dialect: int = 60, seed: int = 42) -> str:
    """
    Build the Multi-Dialect Neural Codec Anti-Spoofing dataset (`240` utterances across `CMN`, `TWM`,
    `SWM`, `YUE`) and extract real 24-layer `Wav2Vec 2.0 XLS-R (300M)` representations.
    """
    os.makedirs(data_dir, exist_ok=True)
    cache_pt = os.path.join(data_dir, "multidialect_xlsr_cache.pt")
    if os.path.isfile(cache_pt):
        return cache_pt

    from transformers import DacModel, EncodecModel, Wav2Vec2Model

    rng = np.random.default_rng(seed)
    wav_dir = os.path.join(data_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)

    enc_path = find_hf_snapshot("models--facebook--encodec_24khz")
    dac_path = find_hf_snapshot("models--descript--dac_16khz")
    xlsr_path = find_hf_snapshot("models--facebook--wav2vec2-xls-r-300m")

    encodec = EncodecModel.from_pretrained(enc_path, local_files_only=True).eval()
    dac = DacModel.from_pretrained(dac_path, local_files_only=True).eval()
    xlsr = Wav2Vec2Model.from_pretrained(xlsr_path, local_files_only=True).eval()

    records = []
    waveforms = []
    log_mels = []
    xlsr_layers_list = []

    half = per_dialect // 2
    spoof_types = ["EnCodec_1.5k", "EnCodec_6.0k", "DAC_16k"]

    print(f"Generating {per_dialect * len(DIALECTS)} multi-dialect utterances & extracting 24-layer XLS-R embeddings...")
    for d_idx, dialect in enumerate(DIALECTS):
        texts = CORPUS_TEXTS[dialect]
        voices = VOICE_CONFIGS[dialect]

        # Synthesize base clean recordings across speakers & sentences
        base_pool = []
        for s_i in range(per_dialect):
            txt = texts[s_i % len(texts)]
            v_name, rate = voices[s_i % len(voices)]
            rate_jit = rate + int(rng.integers(-8, 9))
            with tempfile.NamedTemporaryFile(suffix=".aiff") as tf:
                subprocess.run(["say", "-v", v_name, "-r", str(rate_jit), txt, "-o", tf.name], check=True)
                w, sr = sf.read(tf.name)
            if w.ndim > 1:
                w = w.mean(axis=1)
            w16 = sig.resample_poly(w.astype(np.float32), 16000, sr).astype(np.float32)
            w16 = normalize_Or_pad(w16, 32000, rng)
            base_pool.append(w16)

        for idx in range(per_dialect):
            is_bonafide = idx < half
            raw_w = base_pool[idx]
            if is_bonafide:
                gen_name = "Bonafide"
                proc_w = raw_w.copy()
                label = 1
            else:
                label = 0
                gen_name = spoof_types[(idx - half) % len(spoof_types)]
                with torch.no_grad():
                    if gen_name.startswith("EnCodec"):
                        bw = 1.5 if "1.5k" in gen_name else 6.0
                        w24 = sig.resample_poly(raw_w, 24000, 16000).astype(np.float32)
                        inp24 = torch.from_numpy(w24).unsqueeze(0).unsqueeze(0)
                        dec24 = encodec(inp24, bandwidth=bw).audio_values.squeeze().numpy()
                        proc_w = sig.resample_poly(dec24, 16000, 24000).astype(np.float32)
                    else:
                        inp16 = torch.from_numpy(raw_w).unsqueeze(0).unsqueeze(0)
                        proc_w = dac(inp16).audio_values.squeeze().numpy().astype(np.float32)
                proc_w = normalize_Or_pad(proc_w, 32000)

            # Apply identical stochastic acoustic environment so models learn neural codec cues, not channel bias
            final_w = apply_acoustic_environment(proc_w, rng)
            utt_id = f"{dialect}_{idx:03d}_{gen_name}"
            wav_path = os.path.join(wav_dir, f"{utt_id}.wav")
            sf.write(wav_path, final_w, 16000)

            with torch.no_grad():
                out = xlsr(torch.from_numpy(final_w).unsqueeze(0), output_hidden_states=True)
                # Stack layers 1..24 -> [24, T=99, 1024], keep float16 on disk for compact fast loading
                hs = torch.stack(out.hidden_states[1:], dim=0).squeeze(1).to(torch.float16)

            records.append({
                "utt_id": utt_id,
                "dialect": dialect,
                "dialect_idx": d_idx,
                "generator": gen_name,
                "label": label,
            })
            # Downsample waveform to 16000 samples (1.0s center crop) for fast raw-waveform AASIST training
            waveforms.append(torch.from_numpy(final_w[8000:24000]))
            log_mels.append(torch.from_numpy(compute_log_mel(final_w)))
            xlsr_layers_list.append(hs)

    payload = {
        "records": records,
        "waveforms": torch.stack(waveforms, dim=0),         # [N, 16000]
        "log_mels": torch.stack(log_mels, dim=0),           # [N, 64, 99]
        "xlsr_layers": torch.stack(xlsr_layers_list, dim=0) # [N, 24, 99, 1024] float16
    }
    torch.save(payload, cache_pt)
    with open(os.path.join(data_dir, "protocol.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"Saved dataset & XLS-R feature cache to {cache_pt}")
    return cache_pt


class CachedDialectDataset(Dataset):
    def __init__(self, payload: Dict, indices: List[int]):
        self.records = [payload["records"][i] for i in indices]
        self.waveforms = payload["waveforms"][indices]
        self.log_mels = payload["log_mels"][indices]
        self.xlsr_layers = payload["xlsr_layers"][indices]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        return (
            self.waveforms[idx],
            self.log_mels[idx],
            self.xlsr_layers[idx].float(),
            torch.tensor(r["label"], dtype=torch.long),
            r["dialect"],
            r["generator"],
        )


class PublicProtocolDataset(Dataset):
    """Standard loader for external public datasets (ASVspoof 2019/5, CFAD, HABLA, CodecFake)."""
    def __init__(self, protocol_txt: str, audio_root: str, target_len: int = 32000):
        self.items = []
        self.audio_root = audio_root
        self.target_len = target_len
        with open(protocol_txt, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    utt_id, dialect_id, gen_id, key = parts[1], parts[0], parts[3], parts[4]
                    lbl = 1 if key.lower() == "bonafide" else 0
                    self.items.append((utt_id, dialect_id, gen_id, lbl))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        utt_id, dialect_id, gen_id, lbl = self.items[idx]
        for ext in (".flac", ".wav"):
            p = os.path.join(self.audio_root, utt_id + ext)
            if os.path.isfile(p):
                w, sr = sf.read(p)
                if w.ndim > 1:
                    w = w.mean(axis=1)
                if sr != 16000:
                    w = sig.resample_poly(w.astype(np.float32), 16000, sr)
                w = normalize_Or_pad(w.astype(np.float32), self.target_len)
                return torch.from_numpy(w), torch.from_numpy(compute_log_mel(w)), lbl, dialect_id, gen_id
        raise FileNotFoundError(f"Audio file not found for {utt_id} in {self.audio_root}")
