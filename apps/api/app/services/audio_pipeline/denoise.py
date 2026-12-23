from pathlib import Path
import wave


class AudioDenoiser:
    """Step 1: Local audio denoising using DeepFilterNet (GPU) or RNNoise (CPU fallback)."""

    def __init__(self, prefer_gpu_deepfilternet: bool = True) -> None:
        self.prefer_gpu_deepfilternet = prefer_gpu_deepfilternet

    def _has_cuda_gpu(self) -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except ImportError:
            return False

    def denoise(self, input_wav_path: Path, output_wav_path: Path) -> Path:
        """Denoise a 16kHz WAV file locally and write the result to output_wav_path."""
        output_wav_path.parent.mkdir(parents=True, exist_ok=True)

        if self.prefer_gpu_deepfilternet and self._has_cuda_gpu():
            return self._denoise_with_deepfilternet(input_wav_path, output_wav_path)
        return self._denoise_with_rnnoise(input_wav_path, output_wav_path)

    def _denoise_with_deepfilternet(
        self, input_wav_path: Path, output_wav_path: Path
    ) -> Path:
        try:
            from df.enhance import enhance, init_df, load_audio, save_audio
        except ImportError as exc:
            raise RuntimeError(
                "DeepFilterNet ('deepfilternet') is not installed. "
                "Install it or disable GPU DeepFilterNet to use RNNoise fallback."
            ) from exc

        model, df_state, _ = init_df()
        audio, _ = load_audio(str(input_wav_path), sr=df_state.sr())
        enhanced = enhance(model, df_state, audio)
        save_audio(str(output_wav_path), enhanced, df_state.sr())
        return output_wav_path

    def _denoise_with_rnnoise(
        self, input_wav_path: Path, output_wav_path: Path
    ) -> Path:
        try:
            from pyrnnoise import RNNoise
        except ImportError as exc:
            raise RuntimeError(
                "RNNoise ('pyrnnoise') is not installed for CPU fallback denoising."
            ) from exc

        with wave.open(str(input_wav_path), "rb") as wf:
            sample_rate = wf.getframerate()

        denoiser = RNNoise(sample_rate=sample_rate)
        for _speech_prob in denoiser.process_wav(
            str(input_wav_path), str(output_wav_path)
        ):
            pass
        return output_wav_path
