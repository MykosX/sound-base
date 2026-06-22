import numpy as np
import wave
import string

def to_sound(A, F, D, R=65536, transform="1.0", phase_offset=0.0):
    """
    Convert A, F, D, R into audio samples using the specified transform.
    Returns: waveform, final_phase
    """
    duration_s = D / 1000.0
    t = np.linspace(0, duration_s, int(R * duration_s), endpoint=False)
    
    if transform == "1.0":
        waveform = A * np.sin(2 * np.pi * F * t + phase_offset)
        final_phase = (2 * np.pi * F * duration_s + phase_offset) % (2 * np.pi)
    elif transform == "2.0":
        envelope = np.sin(np.pi * t / duration_s)
        waveform = (A * envelope) * np.sin(2 * np.pi * F * t + phase_offset)
        final_phase = (2 * np.pi * F * duration_s + phase_offset) % (2 * np.pi)
    elif transform == "3.0":
        F_t = F + (F * 0.5) * (t / duration_s)
        phase = 2 * np.pi * np.cumsum(F_t) / R + phase_offset
        waveform = A * np.sin(phase)
        final_phase = phase[-1] % (2 * np.pi)
    elif transform == "4.0":
        envelope = np.sin(np.pi * t / duration_s)
        F_t = F + (F * 0.5) * (t / duration_s) + (F * 0.02) * np.sin(2 * np.pi * 5 * t)
        phase = 2 * np.pi * np.cumsum(F_t) / R + phase_offset
        waveform = (A * envelope) * np.sin(phase)
        final_phase = phase[-1] % (2 * np.pi)
    elif transform == "5.0":
        envelope = np.sin(np.pi * t / duration_s)
        F_t = F + (F * 0.3) * (t / duration_s) + (F * 0.02) * np.sin(2 * np.pi * 5 * t)
        waveform = np.zeros_like(t)
        for n in range(1, 4):
            phase = 2 * np.pi * np.cumsum(n * F_t) / R + phase_offset
            waveform += (A * envelope / n) * np.sin(phase)
        noise = (A * 0.02) * np.random.randn(len(t))
        waveform += noise
        final_phase = phase[-1] % (2 * np.pi)
    else:
        raise ValueError(f"Unknown transform version: {transform}")
    
    # Normalize: ensure no clipping beyond signed int16 range
    max_val = np.max(np.abs(waveform))
    if max_val > (R / 2 - 1):
        waveform = waveform * ((R / 2 - 1) / max_val)
    
    return waveform.astype(np.int16), final_phase

def save_wav(filename, samples, sample_rate):
    with wave.open(filename, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())

def compute_tone_frequencies(num_tones, low_f, high_f):
    if num_tones < 2:
        return [low_f]
    return [low_f * (high_f / low_f) ** (i / (num_tones - 1)) for i in range(num_tones)]

def generate_afdr_tones(num_tones=10, A=16384, D=300, R=65536, custom_tones=None, low_f=85, high_f=8000):
    freqs = compute_tone_frequencies(num_tones, low_f, high_f)
    tones = []
    for i, f in enumerate(freqs):
        tone = {
            'A': A,
            'F': int(round(f)),
            'D': D,
            'R': R
        }
        if custom_tones and i < len(custom_tones):
            tone.update({k: custom_tones[i][k] for k in ['A', 'F', 'D', 'R'] if k in custom_tones[i]})
        tones.append(tone)
    return tones

def generate_and_save_tones(filename="tones.wav", num_tones=10, A=16384, D=300, R=65536, custom_tones=None, low_f=85, high_f=8000, transform="1.0"):
    tones = generate_afdr_tones(num_tones, A, D, R, custom_tones, low_f, high_f)
    samples_list = []
    phase_offset = 0.0
    for tone in tones:
        samples, phase_offset = to_sound(
            tone['A'], tone['F'], tone['D'], tone['R'], transform, phase_offset
        )
        samples_list.append(samples)
    all_samples = np.concatenate(samples_list)
    save_wav(filename, all_samples, R)
    return tones

def generate_phrase_song(phrase, A=16384, D=300, R=65536, gap_ms=100, low_f=200, high_f=2000, filename="phrase_song.wav", transform="1.0"):
    letters = string.ascii_uppercase
    tones_for_letters = generate_afdr_tones(len(letters), A, D, R, low_f=low_f, high_f=high_f)
    letter_tone_map = {
        letter: tones_for_letters[i]
        for i, letter in enumerate(letters)
    }
    gap_samples = np.zeros(int(R * gap_ms / 1000.0), dtype=np.int16)
    samples_list = []
    phase_offset = 0.0
    for letter in phrase.upper():
        if letter == ' ':
            samples_list.append(gap_samples)
        elif letter in letter_tone_map:
            tone_def = letter_tone_map[letter]
            samples, phase_offset = to_sound(
                tone_def['A'], tone_def['F'], tone_def['D'], tone_def['R'], transform, phase_offset
            )
            samples_list.append(samples)
            samples_list.append(gap_samples)
    all_samples = np.concatenate(samples_list)
    save_wav(filename, all_samples, R)
    return {k: v['F'] for k, v in letter_tone_map.items()}

def analyze_wav(filename, chunk_ms=10, output_file="afd_output.txt"):
    with wave.open(filename, 'rb') as wf:
        n_channels, sample_width, framerate, n_frames = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        raw_data = wf.readframes(n_frames)
        audio = np.frombuffer(raw_data, dtype=np.int16)
        if n_channels == 2:
            audio = audio[::2]
        samples_per_chunk = int(framerate * chunk_ms / 1000.0)
        with open(output_file, 'w') as f_out:
            for start in range(0, len(audio), samples_per_chunk):
                chunk = audio[start:start+samples_per_chunk]
                if len(chunk) == 0:
                    break
                A = int(np.max(np.abs(chunk)))
                fft_result = np.fft.fft(chunk, n=2048)
                freqs = np.fft.fftfreq(len(fft_result), 1/framerate)
                magnitude = np.abs(fft_result)
                peak_idx = np.argmax(magnitude[:len(magnitude)//2])
                F = int(abs(freqs[peak_idx]))
                D = chunk_ms
                f_out.write(f"{A} {F} {D}\n")
    print(f"AFD data written to {output_file}")

def afd_to_wav(afd_file, output_wav="afd_song.wav", R=65536, transform="1.0"):
    samples_list = []
    phase_offset = 0.0
    with open(afd_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            A, F, D = map(int, parts)
            samples, phase_offset = to_sound(A, F, D, R, transform, phase_offset)
            samples_list.append(samples)
    all_samples = np.concatenate(samples_list)
    save_wav(output_wav, all_samples, R)
    print(f"Generated WAV: {output_wav}")
