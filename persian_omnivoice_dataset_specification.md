# Persian OmniVoice Fine-Tuning Dataset Specification

**Dataset name:** Persian OmniVoice Multi-Speaker TTS Corpus\
**Version:** 1.0\
**Purpose:** Prepare a high-quality, multi-speaker Iranian Persian
speech corpus for fine-tuning the `k2-fsa/OmniVoice` text-to-speech
model.

------------------------------------------------------------------------

## 1. Project objective

Build a legally usable, accurately transcribed Persian speech dataset
that enables OmniVoice to synthesize natural Iranian Persian using
multiple distinct speaker identities, including male and female voices.

The initial dataset should support:

-   Natural standard Iranian Persian speech.
-   Multiple fixed speaker identities selected at inference time.
-   Male and female speaker coverage.
-   Consistent speaker identity across generated utterances.
-   A foundation for later voice-cloning experiments, subject to the
    base model's capabilities and the fine-tuning method.

This is a **multi-speaker TTS dataset**, not an ASR dataset. Audio and
transcript alignment, speaker consistency, and recording quality are
more important than maximizing raw hours.

## 2. Target dataset size

The recommended first serious dataset is **100 hours of accepted, usable
speech**.

  ------------------------------------------------------------------------
  Stage                       Accepted speech target Purpose
  --------------------- ---------------------------- ---------------------
  Pipeline proof of                     20--30 hours Validate
  concept                                            preprocessing and
                                                     fine-tuning

  Initial target                       80--120 hours Meaningful Persian
                                                     adaptation

  Expansion target                    200--400 hours Broader speaker and
                                                     linguistic coverage
  ------------------------------------------------------------------------

These are planning targets, not guaranteed minimum requirements or
performance guarantees. Begin with a 20--30-hour pilot and evaluate it
before investing in larger-scale collection.

### 2.1 Raw collection budget

To obtain 100 accepted hours, initially collect approximately 150--200
hours of raw recordings. The amount required will depend on rejection
rates for music, noise, overlap, transcript errors, and licensing.

Always report both: - `raw_audio_hours`: total downloaded/collected
audio duration. - `accepted_speech_hours`: duration of segments that
pass all dataset acceptance checks.

Only accepted speech hours count toward the target.

## 3. Speaker composition

For the initial 100-hour corpus, target 20 speakers with approximately
balanced gender representation.

  Group         Target speakers   Accepted speech per speaker             Total
  ----------- ----------------- ----------------------------- -----------------
  Male                       10                     \~5 hours        \~50 hours
  Female                     10                     \~5 hours        \~50 hours
  **Total**              **20**         **\~5 hours average**   **\~100 hours**

Guidelines:

-   Use a stable speaker ID for every person across all videos.
-   Do not assume that one YouTube channel corresponds to one speaker.
-   A channel may contain interviews, guests, voiceovers, and multiple
    presenters.
-   Verify speaker identity manually or with speaker-embedding
    assistance.
-   Avoid allowing one speaker to dominate the corpus.
-   Prefer clean, continuous speech by an identifiable speaker.
-   Record gender only when it is reliably known or appropriately
    self-described; otherwise use `unknown`. Do not infer identity
    attributes from uncertain evidence.
-   Keep speaker identity and voice characteristics separate from the
    text transcript.

Suggested IDs: `M01`--`M10`, `F01`--`F10`, or neutral IDs such as
`SPK001`--`SPK020`. Neutral IDs are preferable for the actual training
manifest.

### 3.1 Speaker metadata

Maintain a separate `speakers.json` or speaker table with fields such
as:

-   `speaker_id`
-   `display_name_or_alias` (if permitted)
-   `gender` (`male`, `female`, `unknown`, where appropriately
    established)
-   `accent_or_dialect` (e.g. `iranian_standard`, `tehrani_colloquial`,
    `other`, `unknown`)
-   `voice_description` (brief, non-sensitive acoustic description)
-   `source_video_ids`
-   `rights_status`
-   `identity_review_status`

Do not put personal contact details or unnecessary identifying
information in the dataset.

## 4. Audio requirements

### 4.1 Canonical training audio

Prepare canonical training segments with the following target
properties:

  Property                  Target
  ------------------------- ---------------------------------------------------
  Sample rate               24,000 Hz
  Channels                  Mono
  Container                 WAV or FLAC
  Encoding                  PCM, preferably 16-bit or higher source precision
  Content                   One foreground speaker
  Speech                    Clearly intelligible Persian
  Clipping                  None
  Music                     Exclude
  Overlapping speech        Exclude
  Severe reverberation      Exclude
  Severe background noise   Exclude

Keep the original downloaded audio unchanged in a separate raw-data
area. Resample and convert only derived copies. Do not repeatedly
resample an already resampled file.

OmniVoice's current preprocessing and training code must be treated as
authoritative for exact sample-rate, audio-token, and manifest
requirements. Verify the selected repository revision before preparing
the final training files.

### 4.2 Audio quality

Prefer recordings with:

-   Clear foreground speech.
-   Stable microphone level.
-   Low background noise.
-   Minimal room echo.
-   No clipping or distortion.
-   No background music or sound effects.
-   No competing speakers.

Do not apply aggressive denoising, dereverberation, compression, or
pitch correction by default. Such processing can introduce artifacts and
change speaker identity. Keep any enhanced version as a separate
derivative and compare it against the original.

### 4.3 Suggested quality measurements

Store measurable quality indicators where possible:

-   `snr_db`
-   `peak_dbfs`
-   `clipping_ratio`
-   `estimated_loudness_lufs`
-   `music_probability`
-   `overlap_probability`
-   `speech_probability`
-   `audio_quality_score`

Use these measurements as screening signals, not as unquestionable
truth. Thresholds should be calibrated on a manually reviewed sample of
the actual YouTube sources. A strict SNR cutoff can discard otherwise
useful natural speech or behave poorly on compressed recordings.

## 5. Segment duration and segmentation

Create utterance-level audio segments.

  Duration          Treatment
  ----------------- ---------------------------------------
  Under 1 second    Normally reject
  1--2 seconds      Keep only if complete and useful
  2--10 seconds     Preferred
  10--20 seconds    Accept
  20--30 seconds    Accept if coherent
  Over 30 seconds   Split at natural utterance boundaries

Target an average duration of approximately 6--10 seconds. Do not cut
words, phonemes, or sentence endings. Include small natural pauses where
appropriate, but avoid long leading and trailing silence.

A 100-hour corpus at this average duration will contain tens of
thousands of segments. The exact segment count depends on speaking rate
and segmentation policy.

## 6. Transcript requirements

### 6.1 Verbatim transcription

The transcript must represent what the speaker actually said, not a
rewritten or summarized version.

Preserve: - Colloquial words when spoken. - Spoken repetitions when
audible. - Fillers when clearly spoken and retained by the chosen
annotation policy. - English words and acronyms as spoken. - Numbers in
a consistent, documented text-normalization style. - Names and technical
terms accurately.

Do not silently convert colloquial Persian into formal written Persian.
For example, if the speaker says `می‌خوام`, do not replace it with
`می‌خواهم` unless that is what was spoken.

### 6.2 Persian writing conventions

Use consistent Persian Unicode text.

Recommended conventions:

-   Use Persian characters `ی` and `ک` rather than Arabic variants.
-   Use the Persian half-space (`‌`) consistently where appropriate.
-   Normalize Unicode text (NFC).
-   Remove accidental duplicate spaces.
-   Use consistent punctuation.
-   Do not add punctuation that changes the intended meaning.
-   Avoid unnecessary diacritics.
-   Preserve English terms in a consistent script policy.
-   Do not insert timestamps, speaker labels, or editorial notes into
    the spoken-text field.

### 6.3 Numbers, dates, and abbreviations

Create a documented normalization policy for: - Cardinal and ordinal
numbers. - Dates and times. - Currency and prices. - Phone numbers and
IDs. - Abbreviations and initialisms. - English technical vocabulary.

The transcript should correspond to the form intended to be spoken by
TTS. For example, decide whether a numeric string such as `۱۲۵۰۰۰`
should be stored as digits or as its spoken Persian words. Apply the
same policy consistently and evaluate the resulting pronunciation.

### 6.4 Transcript quality labels

Every segment should have a transcript status:

-   `human_verified`: checked against the audio by a human.
-   `asr_verified`: checked by an independent ASR process but not fully
    human verified.
-   `auto_generated`: automatically generated and not yet reviewed.
-   `rejected`: transcript is unusable or mismatched.

Only `human_verified` and sufficiently reliable `asr_verified` samples
should enter the strict training set. Keep the unreviewed data in a
separate staging area.

## 7. YouTube source collection

YouTube is the proposed discovery and collection source, but public
availability does not grant permission to download, retain,
redistribute, or use recordings and captions for model training.

Before collecting or using a video:

1.  Record its video ID, channel, URL, collection date, and source
    metadata.
2.  Determine whether the audio and captions may lawfully be used for
    the intended training purpose.
3.  Obtain creator permission or an appropriate license where required.
4.  Record the scope of permission, including model training, commercial
    use, redistribution, and retention.
5.  Exclude sources with unclear or incompatible rights from the
    training corpus.

Do not treat YouTube captions, Creative Commons labels, or public
accessibility as automatic proof that all intended uses are permitted.
Review applicable platform terms and relevant law.

### 7.1 Source diversity

Prefer sources with: - A clearly identifiable primary speaker. - Long
stretches of continuous speech. - Natural Persian conversation or
narration. - Good audio quality. - Minimal music and editing. - Reliable
captions or transcripts.

Avoid over-reliance on a single channel, production studio, microphone,
or recording environment.

## 8. Caption alignment and preprocessing pipeline

YouTube captions are candidate transcripts, not ground truth. They can
omit fillers, paraphrase speech, normalize colloquial words,
mistranscribe names, or be poorly timed.

Recommended processing sequence:

1.  **Source registration:** Save source metadata and rights status.
2.  **Audio extraction:** Preserve the original audio and its sample
    rate.
3.  **Caption retrieval:** Save caption text, language, source type
    (human or automatic), and timestamps.
4.  **Speech detection:** Use VAD to identify speech regions.
5.  **Speaker analysis:** Identify speaker turns and exclude overlapping
    speech.
6.  **Alignment:** Align caption text with the audio using a
    Persian-compatible forced aligner, after validating its performance.
7.  **ASR verification:** Compare with an independent Persian ASR system
    to identify suspicious transcript regions.
8.  **Text correction:** Human-review mismatches, names, numbers,
    English words, and colloquial forms.
9.  **Segmentation:** Produce utterance-level segments with accurate
    start and end times.
10. **Audio quality checks:** Detect clipping, music, noise, silence,
    and overlap.
11. **Deduplication:** Detect repeated or near-duplicate audio and text.
12. **Speaker review:** Confirm speaker identity and consistency.
13. **Rights review:** Ensure the source is approved for the intended
    use.
14. **Final export:** Write accepted audio, metadata, and the
    OmniVoice-compatible manifest.

Possible tools include FFmpeg for extraction and conversion, VAD tools
such as Silero VAD, speaker-embedding/diarization systems, a
Persian-capable ASR model, and a validated forced aligner. Tool
selection must be tested on representative Persian audio before
processing the entire collection.

## 9. Speaker diversity and speaking styles

The initial corpus should focus on standard Iranian Persian and natural
conversational speech.

Suggested speaking-style coverage:

  Style                         Suggested share
  --------------------------- -----------------
  Conversational                            40%
  Educational / explanatory                 20%
  Narration / storytelling                  15%
  Formal / professional                     15%
  News / presentation                       10%

These are starting targets, not mandatory quotas. Rebalance based on the
intended TTS application.

For a telephone voice assistant, prioritize conversational speech. Avoid
mixing substantially different languages or regional accents without
recording the dialect metadata and evaluating the effect.

## 10. Dataset split

Split by source video and, where possible, by recording session. Never
randomly distribute adjacent segments from the same recording across
training, validation, and test.

Suggested split:

  Split          Share   For 100 accepted hours
  ------------ ------- ------------------------
  Train            85%                 85 hours
  Validation       10%                 10 hours
  Test              5%                  5 hours

Create two distinct evaluation protocols:

1.  **Known-speaker evaluation:** Speakers occur in training, but test
    recordings and videos are held out.
2.  **Unseen-speaker evaluation:** Entire speakers are excluded from
    training, to evaluate generalization and reference-audio voice
    cloning where supported.

Keep test transcripts and audio out of training and model-selection
data.

## 11. Recommended internal metadata schema

Maintain a rich internal metadata record for every segment. This schema
is for corpus management; it is not necessarily the exact OmniVoice
training manifest.

Example:

``` json
{
  "sample_id": "fa_spk001_000001",
  "speaker_id": "SPK001",
  "text": "سلام، وقت شما بخیر. چطور می‌توانم کمکتان کنم؟",
  "audio_path": "audio/SPK001/fa_spk001_000001.wav",
  "duration_seconds": 5.8,
  "sample_rate": 24000,
  "channels": 1,
  "source_platform": "youtube",
  "source_video_id": "VIDEO_ID",
  "source_channel_id": "CHANNEL_ID",
  "source_url": "https://www.youtube.com/watch?v=VIDEO_ID",
  "start_time_seconds": 120.5,
  "end_time_seconds": 126.3,
  "language": "fa",
  "dialect": "iranian_standard",
  "speaking_style": "conversational",
  "transcript_source": "human_corrected_youtube_caption",
  "transcript_status": "human_verified",
  "snr_db": 32.5,
  "overlap_detected": false,
  "music_detected": false,
  "clipping_detected": false,
  "rights_status": "permission_granted",
  "review_status": "accepted"
}
```

Use actual source identifiers and rights records. Do not use placeholder
values in the final corpus.

## 12. OmniVoice training-manifest compatibility

Keep the internal corpus schema separate from the model's training
manifest.

The exact manifest fields, speaker-conditioning format, language
identifiers, audio preprocessing, and training configuration must be
verified against the specific OmniVoice repository revision and
fine-tuning recipe being used.

At minimum, prepare a clean mapping from each accepted sample to: -
Unique sample ID. - Audio file path. - Exact transcript. - Persian
language identifier, using the value expected by the selected code
version. - Speaker-conditioning instruction or metadata, if required by
the chosen multi-speaker recipe.

Do not assume that a custom field such as `speaker_id` is automatically
consumed by the model. Explicitly map speaker IDs into the conditioning
method documented by the selected training implementation.

Before large-scale training, run a small end-to-end test that loads the
manifest, reads audio, performs preprocessing, and generates samples for
at least one male and one female speaker.

## 13. Quality-control and acceptance rules

A segment is accepted only when all mandatory checks pass.

### Mandatory checks

-   [ ] Source rights are approved for the intended use.
-   [ ] Audio contains intelligible Persian speech.
-   [ ] Speaker identity is known or reliably assigned.
-   [ ] Segment contains one foreground speaker.
-   [ ] Transcript matches the spoken words.
-   [ ] Audio and transcript are correctly aligned.
-   [ ] Segment has valid duration and no truncated words.
-   [ ] No severe clipping, distortion, music, or noise.
-   [ ] Audio file is readable and passes format checks.
-   [ ] Segment is not a duplicate.
-   [ ] Metadata is complete and internally consistent.

### Rejection reasons

Use explicit rejection labels rather than silently deleting samples:

-   `transcript_mismatch`
-   `poor_alignment`
-   `multiple_speakers`
-   `speaker_uncertain`
-   `music_present`
-   `noise_too_high`
-   `clipping_or_distortion`
-   `too_short`
-   `too_long_unsegmented`
-   `incomplete_utterance`
-   `duplicate`
-   `non_persian_or_mixed_unusable`
-   `rights_not_cleared`
-   `corrupt_audio`

Keep rejected-sample metadata for auditing, but do not include rejected
audio in training.

## 14. Evaluation requirements

Evaluate the base model and each fine-tuned checkpoint using the same
fixed Persian evaluation set.

Recommended measurements:

  -----------------------------------------------------------------------
  Dimension                           Evaluation
  ----------------------------------- -----------------------------------
  Intelligibility                     Persian ASR transcription and human
                                      listening

  Pronunciation                       Human review of difficult Persian
                                      words

  Naturalness                         MOS-style human ratings

  Speaker similarity                  Speaker-embedding similarity plus
                                      listening

  Speaker consistency                 Same speaker across multiple
                                      generated texts

  Gender/voice presentation           Human listening, not just automatic
                                      classification

  Prosody                             Rhythm, pauses, emphasis, sentence
                                      intonation

  Numbers and dates                   Dedicated normalization test set

  Code-switching                      Persian sentences containing
                                      English terms

  Robustness                          Short, long, formal, and colloquial
                                      text
  -----------------------------------------------------------------------

Do not rely exclusively on ASR-based scores or speaker embeddings. Both
can be misleading for synthetic speech. Use human listening evaluations
with a consistent protocol.

## 15. Suggested collection milestones

  -------------------------------------------------------------------------
  Milestone             Raw collection      Accepted speech Action
  --------------- -------------------- -------------------- ---------------
  Pilot                   30--40 hours         20--25 hours Validate
                                                            pipeline and
                                                            train a pilot

  Dataset v1            150--200 hours          \~100 hours Train and
                                                            evaluate
                                                            initial model

  Dataset v2               As required       200--400 hours Expand weak
                                                            speakers and
                                                            linguistic
                                                            coverage
  -------------------------------------------------------------------------

After each milestone, review: - Accepted hours by speaker. - Male/female
distribution. - Average segment duration. - Transcript verification
rate. - Rejection rate by reason. - Accent and style distribution. -
Rights-cleared hours. - Model quality by speaker.

## 16. Final acceptance target for Dataset v1

The first production-oriented dataset release should aim for:

  Metric                                                                   Target
  --------------------------------- ---------------------------------------------
  Accepted speech                                                     \~100 hours
  Speakers                                                                   \~20
  Male speakers                                                              \~10
  Female speakers                                                            \~10
  Speech per speaker                                            \~5 hours average
  Train / validation / test                                        85% / 10% / 5%
  Preferred segment duration                                        2--10 seconds
  Maximum normal segment duration                                      30 seconds
  Audio sample rate                                                        24 kHz
  Channels                                                                   Mono
  Transcript quality                         Human-verified or rigorously checked
  Speaker identity                                            Stable and reviewed
  Rights status                       Cleared for intended model training and use

------------------------------------------------------------------------

## Important implementation notes

1.  These specifications are corpus-design recommendations, not official
    OmniVoice minimum requirements.
2.  Confirm all model-specific preprocessing and manifest requirements
    against the exact OmniVoice code and training recipe before final
    export.
3.  Start with a 20--30-hour pilot. Do not wait until 100 hours have
    been collected to discover a transcript, alignment, or
    speaker-conditioning problem.
4.  Keep raw source files, processed audio, captions, corrected
    transcripts, metadata, and training manifests in separate, versioned
    locations.
5.  Preserve source provenance and licensing records for every sample.
6.  Do not represent unreviewed YouTube captions as verified
    transcripts.

**Primary model reference:** https://github.com/k2-fsa/OmniVoice\
**Model checkpoint:** https://huggingface.co/k2-fsa/OmniVoice
