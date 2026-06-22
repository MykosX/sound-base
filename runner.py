
from sounds import generate_phrase_song, generate_and_save_tones, analyze_wav, afd_to_wav

def generate_voice_phrase_set(
    phrase="HELLO WORLD",
    transforms=None,
    base_A=16384,
    base_D=300,
    base_R=65536,
    voice_presets=None,
    output_prefix="phrase"
):
    """
    Generate phrase songs for male, female, child across transform types.

    :param phrase: The phrase to turn into audio
    :param transforms: List of transforms (default all ["1.0", ..., "5.0"])
    :param base_A: Default amplitude
    :param base_D: Default duration per letter (ms)
    :param base_R: Default sample rate
    :param voice_presets: Optional custom voice frequency presets
    :param output_prefix: Prefix for generated files
    """
    if transforms is None:
        transforms = ["1.0", "2.0", "3.0", "4.0", "5.0"]
    
    if voice_presets is None:
        voice_presets = {
            'male':   {'low_f': 85,  'high_f': 180},
            'female': {'low_f': 165, 'high_f': 255},
            'child':  {'low_f': 250, 'high_f': 400}
        }
    
    for voice, freqs in voice_presets.items():
        for tform in transforms:
            filename = f"{output_prefix}_{voice}_{tform.replace('.', '_')}.wav"
            generate_phrase_song(
                phrase=phrase,
                A=freqs.get('A', base_A),
                D=freqs.get('D', base_D),
                R=freqs.get('R', base_R),
                low_f=freqs['low_f'],
                high_f=freqs['high_f'],
                filename=filename,
                transform=tform
            )
            print(f"Generated {filename}")

def afd_to_audio(afd_file, output_name):
    for i in range(1, 6):
        afd_to_wav(
            afd_file=afd_file,
            output_wav=f"{output_name}_{i}.wav",
            R=65536,
            transform=f"{i}.0"
        )

# Generates tones for "Hello from the other side" with 100ms gaps between letters
#generate_voice_phrase_set(phrase="Hello from the other side", output_prefix="songs/phrase")

#freq_map = generate_phrase_song(phrase="If you want to make stereo WAV files, your audio data should have two channels:", gap_ms=300, filename="songs/other_song_2.wav")

# Call the function with your WAV file
analyze_wav(filename="test/english-speech.wav", chunk_ms=1, output_file="check/afd_output.txt")

afd_to_audio("check/afd_output.txt", "songs/reconstructed_song")
